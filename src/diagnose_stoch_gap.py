#!/usr/bin/env python3
"""Exact analytical & Rao-Blackwellized Leviathan acceptance diagnostic for T=1.0 & T=0.0.

Measures exact target-vs-draft acceptance on real 32K/64K/128K/230K coding-agent
prompt + `<thinking>` trajectories using `VllmInkling2Teacher` + precomputed
per-layer KV caches for both Bundled DSpark (`mtp.safetensors`) and our exported
LiLiCorr checkpoint (`LC-v2 @ 400`).

Outputs a crisp JSON + stdout attribution table separating:
  1. K=8 truncation at p0 (full-vocab raw_logits[:, 0] vs top-8)
  2. logit_scale=8.0 entropy calibration at T=1.0 (beta_start, beta_pair, backbone_blend)
  3. K=8 vs K=16 vs full-201K ceiling at p1..p6
  4. Backbone weight gap (LC-v2 vs DSpark raw_logits on both T=0.0 and T=1.0)
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from patches.vllm_inkling2_lilicorr import (
    INKLING2_LOGIT_SOFT_CAP,
    INKLING2_UNPADDED_VOCAB_SIZE,
    StandaloneInkling2LiLiCorrDraft,
    _apply_rotary_pos_emb,
    _build_rope_cos_sin,
    apply_softcap_and_vocab_mask,
    rerank_draft_tokens,
)

LOGGER = logging.getLogger("diagnose_stoch_gap")


# ---------------------------------------------------------------------------
# Pure Math Helpers (Unit-Testable on CPU)
# ---------------------------------------------------------------------------


def exact_leviathan_alpha(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Exact single-slot Leviathan acceptance ``sum_x min(p(x), q(x))`` over dim=-1."""
    return torch.minimum(p, q).sum(dim=-1)


def exact_topk_probs_from_logits(
    node_logits: torch.Tensor,
    cand_ids: torch.Tensor,
    target_probs: torch.Tensor,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact ``sum_x min(p(x), q(x))`` and ``q(cand_ids)`` for a sparse top-K draft.

    Args:
        node_logits: ``[..., K]`` draft conditional logits on ``cand_ids``.
        cand_ids: ``[..., K]`` valid token IDs in ``[0, unpadded_vocab_size)``.
        target_probs: ``[..., V_unpad]`` target probability distribution.
        temperature: sampling temperature (> 0).

    Returns:
        ``(alpha, q_cand)`` where ``alpha`` has shape ``[...]`` and ``q_cand`` has shape ``[..., K]``.
    """
    q_cand = F.softmax(node_logits.float() / float(temperature), dim=-1)
    p_cand = torch.gather(target_probs, -1, cand_ids.long())
    alpha = torch.minimum(p_cand, q_cand).sum(dim=-1)
    return alpha, q_cand


def rao_blackwell_chain_acceptance(
    *,
    target_probs: torch.Tensor,  # [N, k, V_unpad]
    true_tokens: torch.Tensor,  # [N, k] in [0, V_unpad)
    cand_ids: torch.Tensor,  # [N, k, K]
    cand_log_probs: torch.Tensor,  # [N, k, K]
    log_start: torch.Tensor,  # [N, K]
    log_pair: torch.Tensor,  # [N, k - 1, K, K]
    p0_full_probs: torch.Tensor | None = None,  # [N, V_unpad] if full_vocab_p0
    start_scale: float = 1.0,
    pair_scale: float = 1.0,
    backbone_blend: float = 0.0,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Exact unbiased Rao-Blackwellized chain acceptance ``p_0..p_{k-1}`` & ``tau``.

    Along real target trajectories ``y_0..y_{k-1} ~ p``:
      - ``w_0 = 1``
      - ``alpha_s = sum_x min(p_s(x | y_{<s}), q_s(x | y_{<s}))``
      - ``E[accept 0..s] = mean(w_s * alpha_s)``
      - ``w_{s+1} = w_s * min(1, q_s(y_s | y_{<s}) / max(p_s(y_s | y_{<s}), 1e-12))``

    When ``p0_full_probs`` is provided, slot 0 uses full-vocab ``p0_full_probs``;
    if ``y_0`` lands outside ``cand_ids[:, 0, :]``, slot 1 falls back to
    ``cand_log_probs[:, 1, :]`` (matching our lossless serving kernel identically).
    """
    n_anchors, k_slots, k_cand = cand_ids.shape
    device = target_probs.device

    eff_start = log_start.float() * float(start_scale)
    eff_pair = log_pair.float() * float(pair_scale)
    if backbone_blend != 0.0:
        eff_start = eff_start + float(backbone_blend) * cand_log_probs[:, 0, :].float()
        if k_slots > 1:
            eff_pair = eff_pair + float(backbone_blend) * cand_log_probs[:, 1:, None, :].float()

    w = torch.ones((n_anchors,), dtype=torch.float32, device=device)
    per_pos: list[float] = []
    cond_alphas: list[float] = []
    p0_hit_rate = 1.0

    for s in range(k_slots):
        p_s = target_probs[:, s, :]  # [N, V_unpad]
        y_s = true_tokens[:, s].long()  # [N]
        p_y = torch.gather(p_s, -1, y_s.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)

        if s == 0 and p0_full_probs is not None:
            alpha_s = exact_leviathan_alpha(p_s, p0_full_probs)
            q_y = torch.gather(p0_full_probs, -1, y_s.unsqueeze(-1)).squeeze(-1)
            eq_mask = cand_ids[:, 0, :] == y_s.unsqueeze(-1)
            p0_hit_rate = float(eq_mask.any(dim=-1).float().mean().item())
        else:
            if s == 0:
                node_s = eff_start  # [N, K]
            else:
                prev_y = true_tokens[:, s - 1].long()
                prev_eq = cand_ids[:, s - 1, :] == prev_y.unsqueeze(-1)  # [N, K]
                prev_hit = prev_eq.any(dim=-1)  # [N]
                prev_k = prev_eq.to(dtype=torch.int64).argmax(dim=-1)  # [N]
                pair_node = torch.gather(
                    eff_pair[:, s - 1, :, :],
                    1,
                    prev_k.view(-1, 1, 1).expand(-1, 1, k_cand),
                ).squeeze(1)
                if s == 1 and p0_full_probs is not None:
                    fb_node = cand_log_probs[:, 1, :].float()
                    node_s = torch.where(prev_hit.unsqueeze(-1), pair_node, fb_node)
                else:
                    # For sparse top-K at s-1, w is already 0 whenever prev_hit is False
                    node_s = pair_node

            alpha_s, q_cand = exact_topk_probs_from_logits(
                node_s, cand_ids[:, s, :], p_s, temperature=temperature
            )
            eq_cur = cand_ids[:, s, :] == y_s.unsqueeze(-1)
            q_y = (q_cand * eq_cur.float()).sum(dim=-1)

        surv_s = float((w * alpha_s).mean().item())
        per_pos.append(surv_s)
        w_sum = float(w.sum().item())
        cond_alphas.append(float((w * alpha_s).sum().item() / w_sum) if w_sum > 1e-9 else 0.0)

        ratio = torch.clamp(q_y / p_y, max=1.0)
        w = w * ratio

    tau = 1.0 + sum(per_pos)
    return {
        "tau": round(tau, 5),
        "p0": round(per_pos[0], 5),
        "per_pos": [round(x, 5) for x in per_pos],
        "cond_alpha": [round(x, 5) for x in cond_alphas],
        "p0_hit_rate": round(p0_hit_rate, 5),
    }


# ---------------------------------------------------------------------------
# Fast Precomputed-KV Backbone Evaluation for 32K-230K Contexts
# ---------------------------------------------------------------------------


@torch.no_grad()
def precompute_dspark_ctx_kv(
    drafter: StandaloneInkling2LiLiCorrDraft,
    ctx_taps_gpu: torch.Tensor,  # [1, L, 4*H] BF16
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Precompute per-layer ``(k_ctx, v_ctx)`` (with RoPE applied) and ``anchor_proj`` once."""
    seq_len = int(ctx_taps_gpu.shape[1])
    device = ctx_taps_gpu.device
    dtype = ctx_taps_gpu.dtype
    spec = drafter.spec

    positions = torch.arange(seq_len, device=device).unsqueeze(0)
    ctx_cos, ctx_sin = _build_rope_cos_sin(positions, spec.head_dim, spec.rope_theta, dtype)

    layer_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
    for i, layer in enumerate(drafter.layers):
        attn = layer.self_attn
        ctx_i = drafter.mix_taps(ctx_taps_gpu, i, layer.dflare_norm).to(dtype=dtype)
        # Chunk projection along L to keep peak temporary memory tiny at 230K
        k_chunks: list[torch.Tensor] = []
        v_chunks: list[torch.Tensor] = []
        chunk = 16384
        for start in range(0, seq_len, chunk):
            end = min(seq_len, start + chunk)
            c_slice = ctx_i[:, start:end, :]
            k_c = attn.k_norm_ctx(
                attn.k_proj_ctx(c_slice).view(1, end - start, attn.num_kv_heads, attn.head_dim)
            ).transpose(1, 2)
            v_c = attn.v_proj_ctx(c_slice).view(
                1, end - start, attn.num_kv_heads, attn.head_dim
            ).transpose(1, 2)
            k_c = _apply_rotary_pos_emb(
                k_c, ctx_cos[:, :, start:end, :], ctx_sin[:, :, start:end, :]
            )
            k_chunks.append(k_c)
            v_chunks.append(v_c)
        layer_kv.append((torch.cat(k_chunks, dim=2), torch.cat(v_chunks, dim=2)))
        del ctx_i

    anchor_proj = drafter.mix_taps(ctx_taps_gpu, -1, drafter.anchor_dflare_norm).to(dtype=dtype)
    return layer_kv, anchor_proj


@torch.no_grad()
def forward_dspark_at_anchor(
    drafter: StandaloneInkling2LiLiCorrDraft,
    layer_kv: list[tuple[torch.Tensor, torch.Tensor]],
    anchor_pos: int,
    bonus_token_id: int,
    shared_weights: Any,
    k_slots: int,
) -> torch.Tensor:
    """Run 3-layer DSpark backbone at ``anchor_pos`` using precomputed context KV.

    Context is ``[0, anchor_pos)`` (length ``anchor_pos``); query positions are
    ``[anchor_pos, anchor_pos + k_slots]`` with token 0 = ``bonus_token_id`` and
    tokens ``1..k_slots`` = ``mask_embed``. Returns ``draft_hidden [1, k_slots, H]``.
    """
    spec = drafter.spec
    device = layer_kv[0][0].device
    dtype = layer_kv[0][0].dtype
    q_len = k_slots + 1

    tok_t = torch.tensor([[bonus_token_id]], dtype=torch.long, device=device)
    bonus_emb = shared_weights.embed_input_ids(tok_t).to(dtype=dtype)  # [1, 1, H]
    mask_embs = drafter.mask_embed.to(device=device, dtype=dtype).view(1, 1, -1).expand(1, k_slots, -1)
    x = torch.cat([bonus_emb, mask_embs], dim=1)  # [1, k+1, H]

    q_pos = torch.arange(anchor_pos, anchor_pos + q_len, device=device).unsqueeze(0)
    q_cos, q_sin = _build_rope_cos_sin(q_pos, spec.head_dim, spec.rope_theta, dtype)

    for i, layer in enumerate(drafter.layers):
        attn = layer.self_attn
        k_full, v_full = layer_kv[i]
        ctx_start = 0
        if attn.is_local and attn.sliding_window_size > 0 and anchor_pos > attn.sliding_window_size:
            ctx_start = anchor_pos - attn.sliding_window_size
        k_ctx = k_full[:, :, ctx_start:anchor_pos, :]
        v_ctx = v_full[:, :, ctx_start:anchor_pos, :]

        h_in = layer.input_layernorm(x)
        q = attn.q_norm(
            attn.q_proj(h_in).view(1, q_len, attn.num_heads, attn.head_dim)
        ).transpose(1, 2)
        k_q = attn.k_norm(
            attn.k_proj(h_in).view(1, q_len, attn.num_kv_heads, attn.head_dim)
        ).transpose(1, 2)
        v_q = attn.v_proj(h_in).view(1, q_len, attn.num_kv_heads, attn.head_dim).transpose(1, 2)

        q = _apply_rotary_pos_emb(q, q_cos, q_sin)
        k_q = _apply_rotary_pos_emb(k_q, q_cos, q_sin)

        k_cat = torch.cat([k_ctx, k_q], dim=2)
        v_cat = torch.cat([v_ctx, v_q], dim=2)
        if attn.num_kv_groups > 1:
            k_cat = k_cat.repeat_interleave(attn.num_kv_groups, dim=1)
            v_cat = v_cat.repeat_interleave(attn.num_kv_groups, dim=1)

        out = F.scaled_dot_product_attention(q, k_cat, v_cat, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(1, q_len, attn.num_heads * attn.head_dim)
        x = x + attn.o_proj(out)
        x = x + layer.mlp(layer.post_attention_layernorm(x))

    # Positions 1..k_slots predict next k_slots tokens after bonus_token_id
    return drafter.norm(x)[:, 1:, :]


def load_dspark_backbone_as_standalone(
    lilicorr_cfg: dict[str, Any],
    mtp_path: str | Path,
    device: torch.device,
    dtype: torch.dtype,
    hf_home: Path | None = None,
) -> StandaloneInkling2LiLiCorrDraft:
    """Load Bundled DSpark's 3-layer backbone from ``mtp.safetensors`` into standalone module."""
    from safetensors.torch import load_file
    from src.train_lilicorr import resolve_dspark_mtp_path

    from patches.vllm_inkling2_lilicorr import Inkling2LiLiCorrSpec

    resolved = resolve_dspark_mtp_path(mtp_path, hf_home=hf_home)
    raw = load_file(str(resolved), device="cpu")
    mapped: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if k.startswith("markov_head."):
            if k == "markov_head.dflare_norm.weight":
                mapped["anchor_dflare_norm.weight"] = v
            continue
        mapped[k] = v
    cleaned = StandaloneInkling2LiLiCorrDraft.normalize_state_dict_keys(mapped)
    spec = Inkling2LiLiCorrSpec.from_dict(lilicorr_cfg)
    mod = StandaloneInkling2LiLiCorrDraft(spec)
    missing, _ = mod.load_state_dict(cleaned, strict=False)
    non_lili_missing = [m for m in missing if not m.startswith("lilicorr.")]
    if non_lili_missing:
        raise RuntimeError(f"Missing DSpark backbone keys from {resolved}: {non_lili_missing[:10]}")
    LOGGER.info("Loaded DSpark 3L backbone from %s (%d tensors)", resolved, len(cleaned))
    return mod.to(device=device, dtype=dtype).eval()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Exact T=1.0 & T=0.0 stochastic acceptance gap oracle")
    p.add_argument("--model-id", type=str, default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--lilicorr-dir", type=Path, required=True)
    p.add_argument("--dspark-mtp", type=str, default="auto")
    p.add_argument("--prompts-jsonl", type=Path, required=True)
    p.add_argument("--dspark-requests", type=Path, required=True)
    p.add_argument("--buckets", type=str, default="32k,64k,128k,230k")
    p.add_argument("--prompts-per-bucket", type=int, default=2)
    p.add_argument("--gen-tokens", type=int, default=384)
    p.add_argument("--anchors-per-prompt", type=int, default=64)
    p.add_argument("--k", type=int, default=7)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-model-len", type=int, default=245760)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    p.add_argument("--output-json", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)
    t0 = time.time()

    from transformers import AutoTokenizer
    from src.extract_hidden_states import VllmInkling2Teacher
    from src.generate_traces import _render_chat_prompt_ids
    from src.offline_verify import load_lilicorr_drafter_checkpoint

    buckets = [b.strip() for b in args.buckets.split(",") if b.strip()]
    device = torch.device("cuda")
    dtype = torch.bfloat16

    # 1. Load prompts & match real T=1.0 generated reasoning text from DSpark run
    prompts_by_id: dict[str, dict[str, Any]] = {}
    with open(args.prompts_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            prompts_by_id[r["task_id"]] = r

    gen_by_id: dict[str, str] = {}
    with open(args.dspark_requests, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if abs(float(r.get("temperature", 0.0)) - 1.0) < 1e-6:
                gen_by_id[r["task_id"]] = r.get("reasoning_text", "") or r.get("content_text", "")

    selected: list[dict[str, Any]] = []
    for b in buckets:
        cands = [p for p in prompts_by_id.values() if p["bucket"] == b and p["task_id"] in gen_by_id]
        cands.sort(key=lambda x: x["task_id"])
        selected.extend(cands[: args.prompts_per_bucket])
    LOGGER.info("Selected %d prompts across buckets %s: %s", len(selected), buckets, [x["task_id"] for x in selected])

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    tokenized_items: list[dict[str, Any]] = []
    for item in selected:
        p_ids = _render_chat_prompt_ids(tokenizer, item["messages"], reasoning_effort="high")
        g_ids = tokenizer.encode(gen_by_id[item["task_id"]], add_special_tokens=False)[: args.gen_tokens]
        max_p = args.max_model_len - len(g_ids) - 16
        if len(p_ids) > max_p:
            p_ids = p_ids[:max_p]
        tokenized_items.append(
            {
                "task_id": item["task_id"],
                "bucket": item["bucket"],
                "prompt_len": len(p_ids),
                "full_ids": p_ids + g_ids,
            }
        )

    # 2. Extract target hidden taps via vLLM NVFP4 teacher
    teacher = VllmInkling2Teacher(
        model_id=args.model_id,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=8192,
        max_num_seqs=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
    )
    shared = teacher.shared_weights
    assert shared is not None
    shared_cpu = shared.to("cpu")

    extracted: list[tuple[dict[str, Any], torch.Tensor]] = []
    for rec in tokenized_items:
        ts = time.time()
        taps_cpu = teacher.extract_sequence(rec["full_ids"], out_device="cpu", pad_bucket=256)
        LOGGER.info(
            "Extracted %s (%s): L=%d (prompt=%d, gen=%d) in %.1fs",
            rec["task_id"],
            rec["bucket"],
            taps_cpu.shape[0],
            rec["prompt_len"],
            len(rec["full_ids"]) - rec["prompt_len"],
            time.time() - ts,
        )
        extracted.append((rec, taps_cpu))

    # Free vLLM teacher VRAM before loading drafters & computing full-vocab target probs
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    shared_gpu = shared_cpu.to(device=device, dtype=dtype).eval()
    lilicorr_mod, lilicorr_cfg, _ = load_lilicorr_drafter_checkpoint(
        args.lilicorr_dir, device=device, dtype=dtype
    )
    dspark_mod = load_dspark_backbone_as_standalone(
        lilicorr_cfg=lilicorr_cfg,
        mtp_path=args.dspark_mtp,
        device=device,
        dtype=dtype,
    )

    k_slots = int(args.k)
    temp = float(args.temperature)
    unpad = INKLING2_UNPADDED_VOCAB_SIZE
    soft_cap = INKLING2_LOGIT_SOFT_CAP

    # Config grids to sweep on exact target distributions
    p0_scale_grid = [0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
    full_p0_scale_grid = [0.85, 0.95, 1.0, 1.05, 1.15]
    chain_configs: list[tuple[str, dict[str, Any]]] = [
        ("baseline_k8_b1.0", dict(full_p0=False, p0_scale=1.0, start_scale=1.0, pair_scale=1.0, blend=0.0)),
        ("k8_scale_1.25", dict(full_p0=False, p0_scale=1.0, start_scale=1.25, pair_scale=1.25, blend=0.0)),
        ("k8_scale_1.50", dict(full_p0=False, p0_scale=1.0, start_scale=1.50, pair_scale=1.50, blend=0.0)),
        ("k8_scale_2.00", dict(full_p0=False, p0_scale=1.0, start_scale=2.00, pair_scale=2.00, blend=0.0)),
        ("k8_scale_2.50", dict(full_p0=False, p0_scale=1.0, start_scale=2.50, pair_scale=2.50, blend=0.0)),
        ("k8_blend_0.25", dict(full_p0=False, p0_scale=1.0, start_scale=1.0, pair_scale=1.0, blend=0.25)),
        ("k8_blend_0.50", dict(full_p0=False, p0_scale=1.0, start_scale=1.0, pair_scale=1.0, blend=0.50)),
        ("k8_blend_1.00", dict(full_p0=False, p0_scale=1.0, start_scale=1.0, pair_scale=1.0, blend=1.00)),
        ("full_p0_b1.0", dict(full_p0=True, p0_scale=1.0, start_scale=1.0, pair_scale=1.0, blend=0.0)),
        ("full_p0_pair1.25", dict(full_p0=True, p0_scale=1.0, start_scale=1.0, pair_scale=1.25, blend=0.0)),
        ("full_p0_pair1.50", dict(full_p0=True, p0_scale=1.0, start_scale=1.0, pair_scale=1.50, blend=0.0)),
        ("full_p0_pair2.00", dict(full_p0=True, p0_scale=1.0, start_scale=1.0, pair_scale=2.00, blend=0.0)),
        ("full_p0_pair2.50", dict(full_p0=True, p0_scale=1.0, start_scale=1.0, pair_scale=2.50, blend=0.0)),
        ("full_p0_blend0.25", dict(full_p0=True, p0_scale=1.0, start_scale=1.0, pair_scale=1.0, blend=0.25)),
        ("full_p0_blend0.50", dict(full_p0=True, p0_scale=1.0, start_scale=1.0, pair_scale=1.0, blend=0.50)),
        ("full_p0_s1.05_pair1.5", dict(full_p0=True, p0_scale=1.05, start_scale=1.0, pair_scale=1.50, blend=0.0)),
    ]

    per_bucket_acc: dict[str, dict[str, list[float]]] = {b: {} for b in buckets}
    per_bucket_chain: dict[str, dict[str, list[dict[str, Any]]]] = {b: {} for b in buckets}

    def _add_metric(b: str, name: str, val: float) -> None:
        per_bucket_acc[b].setdefault(name, []).append(val)

    # 3. Evaluate each prompt with exact precomputed KV caches
    for rec, taps_cpu in extracted:
        b = rec["bucket"]
        full_ids = rec["full_ids"]
        p_len = rec["prompt_len"]
        seq_len = len(full_ids)
        # Anchor positions inside generated region with at least k_slots + 1 future tokens
        lo = p_len
        hi = seq_len - k_slots - 2
        if hi <= lo:
            continue
        stride = max(1, (hi - lo) // args.anchors_per_prompt)
        anchors = list(range(lo, hi, stride))[: args.anchors_per_prompt]

        taps_gpu = taps_cpu.to(device=device, dtype=dtype).unsqueeze(0)  # [1, L, 4*H]
        lc_kv, lc_anchor_proj = precompute_dspark_ctx_kv(lilicorr_mod, taps_gpu)
        ds_kv, _ = precompute_dspark_ctx_kv(dspark_mod, taps_gpu)

        # Collect anchor tensors for this prompt
        t_probs_list: list[torch.Tensor] = []
        true_toks_list: list[torch.Tensor] = []
        cand_ids_list: list[torch.Tensor] = []
        cand_lp_list: list[torch.Tensor] = []
        log_start_list: list[torch.Tensor] = []
        log_pair_list: list[torch.Tensor] = []
        lc_p0_raw_list: list[torch.Tensor] = []

        for pos in anchors:
            # Target hidden at positions [pos .. pos + k_slots - 1] predicts tokens [pos+1 .. pos+k_slots]
            tgt_h = taps_gpu[0, pos : pos + k_slots, -2304:]  # [k, H]
            tgt_logits = apply_softcap_and_vocab_mask(
                shared_gpu.project_logits(tgt_h), soft_cap=soft_cap, unpadded_vocab_size=unpad
            )[..., :unpad]
            tgt_probs = F.softmax(tgt_logits / temp, dim=-1)  # [k, V_unpad]
            tgt_argmax = tgt_logits.argmax(dim=-1)  # [k]
            true_y = torch.tensor(full_ids[pos + 1 : pos + 1 + k_slots], dtype=torch.long, device=device)

            bonus_id = int(full_ids[pos])
            # Context is [0..pos) -> length pos (wait: at pos, bonus_id is token at index `pos`,
            # so context_target_hidden for DSpark is indices [0..pos)!)
            lc_h = forward_dspark_at_anchor(lilicorr_mod, lc_kv, pos, bonus_id, shared_gpu, k_slots)
            ds_h = forward_dspark_at_anchor(dspark_mod, ds_kv, pos, bonus_id, shared_gpu, k_slots)

            lc_raw = shared_gpu.project_logits(lc_h)  # [1, k, V]
            ds_raw = shared_gpu.project_logits(ds_h)  # [1, k, V]

            lc_capped = apply_softcap_and_vocab_mask(lc_raw[0], soft_cap=soft_cap, unpadded_vocab_size=unpad)[..., :unpad]
            ds_capped = apply_softcap_and_vocab_mask(ds_raw[0], soft_cap=soft_cap, unpadded_vocab_size=unpad)[..., :unpad]

            reranked = rerank_draft_tokens(
                lilicorr_head=lilicorr_mod.lilicorr,
                draft_logits=lc_raw,
                pass_hidden=lc_h,
                anchor_hidden=lc_anchor_proj[:, pos - 1, :],
                embed_tokens=shared_gpu.embed_input_ids,
                soft_cap=soft_cap,
                unpadded_vocab_size=unpad,
                temperature=0.0,
                commit_path=True,
                return_capped_logits=False,
            )

            # --- Greedy T=0.0 diagnostics (p0 top-1 & top-8 oracle recall) ---
            _add_metric(b, "greedy_p0_dspark", float((ds_capped[0].argmax() == tgt_argmax[0]).item()))
            _add_metric(b, "greedy_p0_lcv2_backbone", float((lc_capped[0].argmax() == tgt_argmax[0]).item()))
            _add_metric(b, "greedy_p0_lcv2_head", float((reranked["draft_tokens"][0, 0] == tgt_argmax[0]).item()))
            top8_p0 = reranked["candidate_ids"][0, 0]
            _add_metric(b, "greedy_p0_lcv2_oracle_k8", float((top8_p0 == tgt_argmax[0]).any().item()))
            top16_p0 = torch.topk(lc_capped[0], k=16, dim=-1).indices
            _add_metric(b, "greedy_p0_lcv2_oracle_k16", float((top16_p0 == tgt_argmax[0]).any().item()))
            # Target entropy at p0
            p0_ent = float(-(tgt_probs[0] * torch.log(tgt_probs[0].clamp_min(1e-12))).sum().item())
            _add_metric(b, "target_p0_entropy", p0_ent)

            # --- Exact T=1.0 p0 analytical alpha = sum min(p0, q0) ---
            ds_p0_probs = F.softmax(ds_capped[0] / temp, dim=-1)
            lc_p0_probs = F.softmax(lc_capped[0] / temp, dim=-1)
            _add_metric(b, "stoch_p0_dspark_full", float(exact_leviathan_alpha(tgt_probs[0], ds_p0_probs).item()))
            _add_metric(b, "stoch_p0_lcv2_backbone_full", float(exact_leviathan_alpha(tgt_probs[0], lc_p0_probs).item()))

            # Backbone K=8 & K=16 ceiling at p0
            for k_c in (8, 16, 32):
                vals, ids = torch.topk(lc_capped[0], k=k_c, dim=-1)
                a_k, _ = exact_topk_probs_from_logits(vals, ids, tgt_probs[0], temperature=temp)
                _add_metric(b, f"stoch_p0_lcv2_backbone_k{k_c}", float(a_k.item()))
                # Also target probability mass inside LC-v2 top-K!
                _add_metric(b, f"target_mass_in_lcv2_k{k_c}", float(tgt_probs[0, ids].sum().item()))

            # Full-vocab p0 scale sweep
            for sc in full_p0_scale_grid:
                qp = F.softmax((lc_capped[0] * sc) / temp, dim=-1)
                _add_metric(b, f"stoch_p0_full_s{sc:.2f}", float(exact_leviathan_alpha(tgt_probs[0], qp).item()))

            # log_start K=8 scale sweep
            ls0 = reranked["log_start"][0]
            cids0 = reranked["candidate_ids"][0, 0]
            for sc in p0_scale_grid:
                a_s, _ = exact_topk_probs_from_logits(ls0 * sc, cids0, tgt_probs[0], temperature=temp)
                _add_metric(b, f"stoch_p0_logstart_s{sc:.2f}", float(a_s.item()))

            t_probs_list.append(tgt_probs)
            true_toks_list.append(true_y)
            cand_ids_list.append(reranked["candidate_ids"][0])
            cand_lp_list.append(reranked["candidate_log_probs"][0])
            log_start_list.append(reranked["log_start"][0])
            log_pair_list.append(reranked["log_pair"][0])
            lc_p0_raw_list.append(lc_capped[0])

        # Run Rao-Blackwellized chain acceptance across all chain_configs on this prompt's anchors
        T_probs = torch.stack(t_probs_list, dim=0)
        Y_toks = torch.stack(true_toks_list, dim=0)
        C_ids = torch.stack(cand_ids_list, dim=0)
        C_lp = torch.stack(cand_lp_list, dim=0)
        L_start = torch.stack(log_start_list, dim=0)
        L_pair = torch.stack(log_pair_list, dim=0)
        P0_cap = torch.stack(lc_p0_raw_list, dim=0)

        for cname, cfg in chain_configs:
            p0_fp = F.softmax((P0_cap * cfg["p0_scale"]) / temp, dim=-1) if cfg["full_p0"] else None
            res = rao_blackwell_chain_acceptance(
                target_probs=T_probs,
                true_tokens=Y_toks,
                cand_ids=C_ids,
                cand_log_probs=C_lp,
                log_start=L_start,
                log_pair=L_pair,
                p0_full_probs=p0_fp,
                start_scale=cfg["start_scale"],
                pair_scale=cfg["pair_scale"],
                backbone_blend=cfg["blend"],
                temperature=temp,
            )
            per_bucket_chain[b].setdefault(cname, []).append(res)

        del taps_gpu, lc_kv, ds_kv, lc_anchor_proj, T_probs, P0_cap
        torch.cuda.empty_cache()

    # 4. Aggregate across buckets & ALL
    summary: dict[str, Any] = {"buckets": {}, "overall": {}, "elapsed_s": round(time.time() - t0, 1)}
    all_metrics: dict[str, list[float]] = {}
    all_chains: dict[str, list[dict[str, Any]]] = {}

    for b in buckets:
        b_m = {k: round(sum(v) / len(v), 5) for k, v in per_bucket_acc[b].items() if v}
        for k, v in per_bucket_acc[b].items():
            all_metrics.setdefault(k, []).extend(v)
        b_c: dict[str, Any] = {}
        for cname, res_list in per_bucket_chain[b].items():
            all_chains.setdefault(cname, []).extend(res_list)
            b_c[cname] = {
                "tau": round(sum(r["tau"] for r in res_list) / len(res_list), 5),
                "p0": round(sum(r["p0"] for r in res_list) / len(res_list), 5),
                "per_pos": [
                    round(sum(r["per_pos"][j] for r in res_list) / len(res_list), 5)
                    for j in range(k_slots)
                ],
                "p0_hit_rate": round(sum(r["p0_hit_rate"] for r in res_list) / len(res_list), 5),
            }
        summary["buckets"][b] = {"metrics": b_m, "chains": b_c}

    summary["overall"]["metrics"] = {
        k: round(sum(v) / len(v), 5) for k, v in all_metrics.items() if v
    }
    summary["overall"]["chains"] = {}
    for cname, res_list in all_chains.items():
        summary["overall"]["chains"][cname] = {
            "tau": round(sum(r["tau"] for r in res_list) / len(res_list), 5),
            "p0": round(sum(r["p0"] for r in res_list) / len(res_list), 5),
            "per_pos": [
                round(sum(r["per_pos"][j] for r in res_list) / len(res_list), 5)
                for j in range(k_slots)
            ],
            "p0_hit_rate": round(sum(r["p0_hit_rate"] for r in res_list) / len(res_list), 5),
        }

    # Compute best config vs baseline gain
    base_tau = summary["overall"]["chains"]["baseline_k8_b1.0"]["tau"]
    best_name, best_tau = max(
        ((k, v["tau"]) for k, v in summary["overall"]["chains"].items()),
        key=lambda x: x[1],
    )
    summary["best_chain_config"] = {
        "name": best_name,
        "tau": best_tau,
        "baseline_tau": base_tau,
        "rel_gain_pct": round((best_tau / base_tau - 1.0) * 100.0, 3),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n================ EXACT T=1.0 & T=0.0 ATTRIBUTION SUMMARY ================")
    om = summary["overall"]["metrics"]
    print(f"Elapsed: {summary['elapsed_s']}s | Anchors: {len(all_metrics.get('stoch_p0_dspark_full', []))}")
    print("\n--- p0 Exact Analytical Acceptance (ALL buckets) ---")
    for k in [
        "stoch_p0_dspark_full",
        "stoch_p0_lcv2_backbone_full",
        "stoch_p0_full_s1.05",
        "stoch_p0_lcv2_backbone_k32",
        "stoch_p0_lcv2_backbone_k16",
        "stoch_p0_lcv2_backbone_k8",
        "stoch_p0_logstart_s1.00",
        "stoch_p0_logstart_s1.50",
        "stoch_p0_logstart_s2.00",
        "target_mass_in_lcv2_k8",
        "target_mass_in_lcv2_k16",
        "target_mass_in_lcv2_k32",
    ]:
        if k in om:
            print(f"  {k:32s}: {om[k]:.5f}")
    print("\n--- Greedy T=0.0 p0 Backbone vs Head (per bucket) ---")
    for b in buckets:
        bm = summary["buckets"][b]["metrics"]
        print(
            f"  {b:4s}: DSpark={bm.get('greedy_p0_dspark',0):.4f} | "
            f"LC-v2 bb={bm.get('greedy_p0_lcv2_backbone',0):.4f} | "
            f"LC-v2 head={bm.get('greedy_p0_lcv2_head',0):.4f} | "
            f"oracle_k8={bm.get('greedy_p0_lcv2_oracle_k8',0):.4f} | "
            f"stoch_p0 DSpark={bm.get('stoch_p0_dspark_full',0):.4f} vs LC-v2 full={bm.get('stoch_p0_lcv2_backbone_full',0):.4f} vs k8={bm.get('stoch_p0_logstart_s1.00',0):.4f}"
        )
    print("\n--- Exact Rao-Blackwell Chain tau (k=7, T=1.0, ALL buckets) ---")
    for cname, cv in sorted(summary["overall"]["chains"].items(), key=lambda x: -x[1]["tau"]):
        gain = (cv["tau"] / base_tau - 1.0) * 100.0
        print(f"  {cname:24s}: tau={cv['tau']:.4f} ({gain:+6.2f}%) | p0={cv['p0']:.4f} | pos={[round(x,3) for x in cv['per_pos']]}")
    print(f"\nBEST: {best_name} -> tau={best_tau:.4f} ({summary['best_chain_config']['rel_gain_pct']:+.2f}% vs baseline {base_tau:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
