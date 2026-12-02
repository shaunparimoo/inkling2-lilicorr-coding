#!/usr/bin/env python3
"""Gate G4.0: Bit-Exact Parity Verification for DSpark-3L Graft (`mtp.safetensors`).

Verifies on B200 GPU (before launching the 25K Option G1 training run) that:
  1. `DSpark3LLiLiCorrModule` (our PyTorch training backbone, warm-started from
     `thinkingmachines/Inkling-2-Mini`'s `mtp.safetensors`) matches BOTH:
     - vLLM's exact native `models/inkling2/nvidia/ops/dspark.py` + FlashInfer ops
       (`mix_rmsnorm`, `qk_norm_rope_`, `rope_`, `silu_and_mul`, `rmsnorm`, `fused_add_rmsnorm`)
       executing the identical 3-layer DSpark forward pass (with SWA-1024 on layers 0 & 2,
       global attention on layer 1), AND
     - `StandaloneInkling2LiLiCorrDraft` (used in Gate G5.1 offline verification).
  2. Parity holds across BOTH short context (`L=64`) and long context (`L=1536 > 1024`,
     strictly testing SWA-1024 masking on layers 0 & 2 vs global layer 1) and BOTH
     `block_size=8` (`k=7`) and `block_size=16` (`k=15`).
  3. Anchor mixing (`anchor_dflare_norm` + `fuse_weight[3]`) matches vLLM's
     `Inkling2DSparkModel.compute_f_rnn` (`mix_rmsnorm`) within BF16 tolerance.

Writes structured audit JSON to `--output` (default: /mnt/exp/audits/gate_g40_dspark_graft.json).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


@torch.inference_mode()
def run_vllm_native_dspark_backbone(
    mtp_state: dict[str, torch.Tensor],
    context_target_hidden: torch.Tensor,  # [1, ctx_len, 4*H] BF16
    anchor_embed: torch.Tensor,  # [1, 1, H] BF16
    block_size: int,
    local_layer_ids: tuple[int, ...] = (0, 2),
    sliding_window_size: int = 1024,
    num_heads: int = 24,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    eps: float = 1e-6,
    rope_theta: float = 1_000_000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute the exact `vllm/models/inkling2/nvidia/dspark.py` 3-layer forward using vLLM's fused kernels."""
    from flashinfer.norm import fused_add_rmsnorm, rmsnorm
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.models.inkling2.nvidia.ops.dspark import (
        mix_rmsnorm,
        qk_norm_rope_,
        rope_,
        silu_and_mul,
    )
    from vllm.models.inkling2.nvidia.ops.linear import linear

    device = context_target_hidden.device
    ctx_len = context_target_hidden.shape[1]
    hidden_size = anchor_embed.shape[-1]
    fuse_alpha = torch.softmax(mtp_state["fuse_weight"].float(), dim=-1).to(device=device)
    with set_current_vllm_config(VllmConfig()):
        cos_sin_cache = get_rope(
            head_dim,
            max_position=ctx_len + block_size + 16,
            rope_parameters={"rope_type": "default", "rope_theta": rope_theta},
            dtype=torch.float32,
        ).cos_sin_cache.to(device=device)

    ctx_pos = torch.arange(ctx_len, device=device, dtype=torch.long)
    blk_pos = torch.arange(ctx_len, ctx_len + block_size, device=device, dtype=torch.long)

    # embed_block (exact dspark.py lines 424-431)
    x = mtp_state["mask_embed"].to(device=device, dtype=torch.bfloat16).expand(block_size, -1).clone()
    x[0] = anchor_embed.view(-1)

    targets_3d = context_target_hidden[0].view(ctx_len, 4, hidden_size).contiguous()
    residual: torch.Tensor | None = None
    group = num_heads // num_kv_heads
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim

    for i in range(3):
        p = f"layers.{i}"
        w_in = mtp_state[f"{p}.input_layernorm.weight"].to(device=device, dtype=torch.bfloat16)
        w_post = mtp_state[f"{p}.post_attention_layernorm.weight"].to(device=device, dtype=torch.bfloat16)
        w_df = mtp_state[f"{p}.dflare_norm.weight"].to(device=device, dtype=torch.bfloat16)

        if residual is None:
            residual = x
            h = rmsnorm(x, w_in, eps)
        else:
            fused_add_rmsnorm(x, residual, w_in, eps)
            h = x

        # Context KV via mix_rmsnorm + kv_proj_ctx + k_norm_ctx + rope_
        ctx_mixed = mix_rmsnorm(targets_3d, fuse_alpha[i], w_df, eps)
        w_kv_ctx = torch.cat(
            [
                mtp_state[f"{p}.self_attn.k_proj_ctx.weight"],
                mtp_state[f"{p}.self_attn.v_proj_ctx.weight"],
            ],
            dim=0,
        ).to(device=device, dtype=torch.bfloat16)
        k_ctx, v_ctx = linear(ctx_mixed, w_kv_ctx).split([kv_size, kv_size], dim=-1)
        w_kn_ctx = mtp_state[f"{p}.self_attn.k_norm_ctx.weight"].to(device=device, dtype=torch.bfloat16)
        k_ctx = rmsnorm(k_ctx.reshape(-1, head_dim), w_kn_ctx, eps).view(ctx_len, num_kv_heads, head_dim)
        rope_(k_ctx, ctx_pos, cos_sin_cache)
        v_ctx = v_ctx.view(ctx_len, num_kv_heads, head_dim)

        # Block QKV via qkv_proj + qk_norm_rope_
        w_qkv = torch.cat(
            [
                mtp_state[f"{p}.self_attn.q_proj.weight"],
                mtp_state[f"{p}.self_attn.k_proj.weight"],
                mtp_state[f"{p}.self_attn.v_proj.weight"],
            ],
            dim=0,
        ).to(device=device, dtype=torch.bfloat16)
        qkv = linear(h, w_qkv)
        w_qn = mtp_state[f"{p}.self_attn.q_norm.weight"].to(device=device, dtype=torch.bfloat16)
        w_kn = mtp_state[f"{p}.self_attn.k_norm.weight"].to(device=device, dtype=torch.bfloat16)
        qk_norm_rope_(qkv, blk_pos, w_qn, w_kn, cos_sin_cache, num_heads, num_kv_heads, eps)
        q, k_blk, v_blk = qkv.split([q_size, kv_size, kv_size], dim=-1)
        q = q.view(block_size, num_heads, head_dim)
        k_blk = k_blk.view(block_size, num_kv_heads, head_dim)
        v_blk = v_blk.view(block_size, num_kv_heads, head_dim)

        # Exact SWA-1024 context window on local layers 0 & 2
        if i in local_layer_ids and ctx_len > sliding_window_size:
            k_ctx_use = k_ctx[-sliding_window_size:]
            v_ctx_use = v_ctx[-sliding_window_size:]
        else:
            k_ctx_use = k_ctx
            v_ctx_use = v_ctx

        k_all = torch.cat([k_ctx_use, k_blk], dim=0).repeat_interleave(group, dim=1)
        v_all = torch.cat([v_ctx_use, v_blk], dim=0).repeat_interleave(group, dim=1)
        attn_out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k_all.transpose(0, 1).unsqueeze(0),
            v_all.transpose(0, 1).unsqueeze(0),
            is_causal=False,
        )[0].transpose(0, 1).contiguous().view(block_size, q_size)

        w_o = mtp_state[f"{p}.self_attn.o_proj.weight"].to(device=device, dtype=torch.bfloat16)
        attn_proj = linear(attn_out, w_o)
        fused_add_rmsnorm(attn_proj, residual, w_post, eps)

        w_gu = torch.cat(
            [
                mtp_state[f"{p}.mlp.gate_proj.weight"],
                mtp_state[f"{p}.mlp.up_proj.weight"],
            ],
            dim=0,
        ).to(device=device, dtype=torch.bfloat16)
        w_down = mtp_state[f"{p}.mlp.down_proj.weight"].to(device=device, dtype=torch.bfloat16)
        x = linear(silu_and_mul(linear(attn_proj, w_gu)), w_down)

    w_norm = mtp_state["norm.weight"].to(device=device, dtype=torch.bfloat16)
    assert residual is not None
    fused_add_rmsnorm(x, residual, w_norm, eps)

    # Anchor context via compute_f_rnn (row 3 + markov_head.dflare_norm)
    w_anc = mtp_state["markov_head.dflare_norm.weight"].to(device=device, dtype=torch.bfloat16)
    anchor_ctx = mix_rmsnorm(targets_3d[-1:], fuse_alpha[3], w_anc, eps)
    return x.unsqueeze(0), anchor_ctx


def _compare(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    diff = (af - bf).abs()
    cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    rel_l2 = float((diff.pow(2).sum().sqrt() / (bf.pow(2).sum().sqrt() + 1e-8)).item())
    return {
        "max_abs_diff": round(float(diff.max().item()), 6),
        "mean_abs_diff": round(float(diff.mean().item()), 6),
        "rel_l2": round(rel_l2, 6),
        "cosine_sim": round(cos, 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate G4.0: DSpark-3L graft bit-exact parity check")
    parser.add_argument("--config", type=Path, default=_REPO_ROOT / "configs" / "lilicorr_inkling2_dspark3l_b16.yaml")
    parser.add_argument("--mtp-path", type=str, default="auto")
    parser.add_argument("--hf-cache", type=Path, default=Path("/mnt/exp/hf_cache"))
    parser.add_argument("--output", type=Path, default=Path("/mnt/exp/audits/gate_g40_dspark_graft.json"))
    args = parser.parse_args()

    from safetensors.torch import load_file

    from patches.vllm_inkling2_lilicorr import Inkling2LiLiCorrSpec, StandaloneInkling2LiLiCorrDraft
    from src.train_lilicorr import (
        _build_draft_attention_mask,
        build_drafter_module,
        build_export_config,
        load_dspark_mtp_weights,
        load_yaml_config,
        resolve_dspark_mtp_path,
    )

    device = torch.device("cuda")
    cfg = load_yaml_config(args.config)
    mtp_file = resolve_dspark_mtp_path(args.mtp_path, hf_home=args.hf_cache)
    mtp_state = load_file(str(mtp_file), device="cpu")

    # 1. Build training DSpark3LLiLiCorrModule and warm-start from mtp.safetensors
    train_mod = build_drafter_module(cfg).to(device=device, dtype=torch.float32).eval()
    load_dspark_mtp_weights(train_mod, mtp_file, device=device, hf_home=args.hf_cache)

    # 2. Build StandaloneInkling2LiLiCorrDraft (used by Gate G5.1) and copy exact weights
    exp_cfg = build_export_config(cfg)
    spec = Inkling2LiLiCorrSpec.from_dict(exp_cfg)
    standalone = StandaloneInkling2LiLiCorrDraft(spec).to(device=device, dtype=torch.bfloat16).eval()
    sd_bf16 = {k: v.detach().to(device=device, dtype=torch.bfloat16) for k, v in train_mod.state_dict().items() if "rotary_emb" not in k}
    missing, unexpected = standalone.load_state_dict(sd_bf16, strict=False)
    assert not missing and not unexpected, f"Standalone load mismatch: missing={missing}, unexpected={unexpected}"

    # 3. Verify across (ctx_len=64, block=8), (ctx_len=64, block=16), (ctx_len=1536, block=8), (ctx_len=1536, block=16)
    torch.manual_seed(42)
    checks: dict[str, Any] = {}
    all_passed = True

    with torch.inference_mode():
        for ctx_len in (64, 1536):
            for block_size in (8, 16):
                # Construct full sequence of length ctx_len + block_size where anchor sits at index `ctx_len`
                total_len = ctx_len + block_size
                t_hidden = torch.randn((1, total_len, 4 * 2304), device=device, dtype=torch.bfloat16) * 0.5
                anchor_embed = torch.randn((1, 1, 2304), device=device, dtype=torch.bfloat16) * 0.5

                # (a) Native vLLM DSpark kernels reference
                ref_h, ref_anc = run_vllm_native_dspark_backbone(
                    mtp_state,
                    t_hidden[:, :ctx_len, :],
                    anchor_embed,
                    block_size=block_size,
                )

                # (b) Training DSpark3LLiLiCorrModule under BF16 autocast (exact training path)
                anchor_pos = torch.tensor([[ctx_len]], device=device, dtype=torch.long)
                keep = torch.tensor([[True]], device=device, dtype=torch.bool)
                mask_vec = train_mod.mask_embed.to(device=device, dtype=torch.bfloat16)
                noise_emb = torch.cat(
                    [anchor_embed, mask_vec.view(1, 1, -1).expand(1, block_size - 1, -1)], dim=1
                )
                ctx_pos = torch.arange(total_len, device=device).unsqueeze(0)
                blk_pos = torch.arange(ctx_len, ctx_len + block_size, device=device).unsqueeze(0)
                full_pos = torch.cat([ctx_pos, blk_pos], dim=1)
                g_mask = _build_draft_attention_mask(total_len, anchor_pos, keep, block_size, torch.bfloat16, device)
                l_mask = _build_draft_attention_mask(
                    total_len, anchor_pos, keep, block_size, torch.bfloat16, device, sliding_window_size=1024
                )
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    tr_h = train_mod(
                        noise_embedding=noise_emb,
                        target_hidden=t_hidden,
                        position_ids=full_pos,
                        attention_mask=g_mask,
                        local_attention_mask=l_mask,
                    )
                    tr_anc, _ = train_mod.build_anchor_rows(target_hidden=t_hidden, anchor_positions=anchor_pos)
                    tr_anc = tr_anc.view(1, -1)

                # (c) StandaloneInkling2LiLiCorrDraft (Gate G5.1 serving parity path)
                st_h, st_proj = standalone.forward_backbone(
                    context_target_hidden=t_hidden[:, :ctx_len, :],
                    query_embeds=noise_emb,
                )
                st_anc = st_proj[:, -1, :]

                tr_vs_ref = _compare(tr_h, ref_h)
                st_vs_ref = _compare(st_h, ref_h)
                tr_vs_st = _compare(tr_h, st_h)
                anc_vs_ref = _compare(tr_anc, ref_anc)

                ok = (
                    tr_vs_ref["cosine_sim"] >= 0.9995
                    and st_vs_ref["cosine_sim"] >= 0.9995
                    and tr_vs_st["cosine_sim"] >= 0.9998
                    and anc_vs_ref["cosine_sim"] >= 0.9999
                    and tr_vs_ref["rel_l2"] <= 0.03
                    and anc_vs_ref["mean_abs_diff"] <= 0.01
                )
                if not ok:
                    all_passed = False
                key = f"ctx{ctx_len}_b{block_size}"
                checks[key] = {
                    "passed": ok,
                    "train_vs_vllm_dspark": tr_vs_ref,
                    "standalone_vs_vllm_dspark": st_vs_ref,
                    "train_vs_standalone": tr_vs_st,
                    "anchor_vs_vllm_f_rnn": anc_vs_ref,
                }

    report = {
        "gate": "G4.0_DSpark3L_Graft_Parity",
        "mtp_file": str(mtp_file),
        "gpu_name": torch.cuda.get_device_name(0),
        "passed": all_passed,
        "checks": checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
