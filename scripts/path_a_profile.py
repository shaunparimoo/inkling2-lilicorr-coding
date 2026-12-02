#!/usr/bin/env python3
"""Path A: Bundled DSpark Architecture Inspector + B200 3-Piece LiLiCorr Draft Step Profiler.

Runs on the B200 VM (with /mnt/exp mounted and /home/ubuntu/venv active):
  1. Inspects `thinkingmachines/Inkling-2-Mini` bundled DSpark (`mtp.safetensors` / config)
     and vLLM's native `dspark` speculator implementation (layers, param counts, dims,
     attention backend, causal vs bidirectional, sampling loop).
  2. Times the 3 pieces of our Gate-2 25K LiLiCorr draft step on B200 SM100 using
     `torch.cuda.Event` (both eager and CUDA-graphed where applicable) across context
     lengths L in {256, 1024, 4096, 8192}:
       - Piece 1a: 5-layer DFlash backbone (plus per-layer timing -> 3L vs 5L delta)
       - Piece 1b: lm_head [1, 7, 2304] -> [1, 7, 201024] + FP32 soft-cap-before-mask + top-k(8)
       - Piece 2:  2-layer LiLiCorr candidate-lattice correlator (score_lattice + compose)
       - Piece 3:  7x full-201K-vocab scatter + gumbel_sample loop (vs compact top-k=8 sampling)
Writes structured JSON to `--output` (default: /mnt/exp/audits/path_a_profile.json).
"""

from __future__ import annotations

import argparse
import glob
import inspect
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def inspect_bundled_dspark(hf_cache: Path) -> dict[str, Any]:
    """Inspect bundled DSpark config, safetensors weights, and vLLM speculator source."""
    out: dict[str, Any] = {}

    # 1. Locate cached Inkling-2-Mini snapshot
    snaps = sorted(glob.glob(str(hf_cache / "hub" / "models--thinkingmachines--Inkling-2-Mini" / "snapshots" / "*")))
    if not snaps:
        from huggingface_hub import snapshot_download

        snap_dir = Path(snapshot_download("thinkingmachines/Inkling-2-Mini", local_files_only=True))
    else:
        snap_dir = Path(snaps[-1])
    out["snapshot_dir"] = str(snap_dir)
    out["snapshot_files"] = sorted(p.name for p in snap_dir.iterdir())

    cfg_path = snap_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        out["target_config_keys"] = sorted(cfg.keys())
        for k in ("mtp_config", "dspark_config", "speculative_config", "eagle_config", "dflash_config", "draft_config"):
            if k in cfg:
                out[k] = cfg[k]
        # Also capture any sub-keys mentioning mtp / dspark / draft / spec
        out["spec_related_config"] = {
            k: v
            for k, v in cfg.items()
            if any(tok in k.lower() for tok in ("mtp", "dspark", "draft", "spec", "eagle", "dflash", "aux"))
        }

    # Check safetensors files for mtp / draft weights
    from safetensors import safe_open

    mtp_candidates = [p for p in snap_dir.glob("*.safetensors") if "mtp" in p.name.lower() or "draft" in p.name.lower()]
    if mtp_candidates:
        mtp_file = mtp_candidates[0]
        out["mtp_file"] = mtp_file.name
        out["mtp_size_mb"] = round(mtp_file.stat().st_size / 1e6, 2)
        tensors_info: dict[str, dict[str, Any]] = {}
        total_params = 0
        dtype_counts: dict[str, int] = {}
        with safe_open(str(mtp_file), framework="pt", device="cpu") as f:
            out["mtp_metadata"] = f.metadata() or {}
            for name in sorted(f.keys()):
                sl = f.get_slice(name)
                shape = list(sl.get_shape())
                dtype = str(sl.get_dtype())
                n = 1
                for d in shape:
                    n *= d
                total_params += n
                dtype_counts[dtype] = dtype_counts.get(dtype, 0) + n
                tensors_info[name] = {"shape": shape, "dtype": dtype, "numel": n}
        out["mtp_num_tensors"] = len(tensors_info)
        out["mtp_total_params"] = total_params
        out["mtp_params_by_dtype"] = dtype_counts
        out["mtp_tensors"] = tensors_info
    else:
        # Check model.safetensors.index.json for mtp keys
        idx_path = snap_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            mtp_keys = {k: v for k, v in idx.get("weight_map", {}).items() if "mtp" in k.lower() or "draft" in k.lower()}
            out["mtp_index_keys_count"] = len(mtp_keys)
            out["mtp_index_keys_sample"] = list(mtp_keys.items())[:30]

    # 2. Inspect vLLM's installed dspark speculator & model source
    try:
        import vllm

        vllm_root = Path(vllm.__file__).resolve().parent
        dspark_files = sorted(str(p.relative_to(vllm_root)) for p in vllm_root.rglob("*dspark*"))
        dflash_files = sorted(str(p.relative_to(vllm_root)) for p in vllm_root.rglob("*dflash*"))
        inkling_files = sorted(str(p.relative_to(vllm_root)) for p in vllm_root.rglob("*inkling*"))
        out["vllm_dspark_files"] = dspark_files
        out["vllm_dflash_files"] = dflash_files
        out["vllm_inkling_files"] = inkling_files

        # Read key snippets (config + speculator + model) so we see exact architecture & sampling loop
        snippets: dict[str, str] = {}
        for rel in dspark_files + [f for f in inkling_files if "mtp" in f.lower() or "draft" in f.lower() or "dspark" in f.lower()]:
            p = vllm_root / rel
            if p.is_file() and p.suffix == ".py":
                snippets[rel] = p.read_text(encoding="utf-8", errors="ignore")[:8000]
        # Also capture dflash speculator _generate_draft / _sample_logits for comparison
        for rel in dflash_files:
            p = vllm_root / rel
            if p.is_file() and p.name in ("speculator.py", "config.py"):
                snippets[rel] = p.read_text(encoding="utf-8", errors="ignore")[:8000]
        out["vllm_source_snippets"] = snippets
    except Exception as exc:
        out["vllm_inspect_error"] = repr(exc)

    return out


def _cuda_time_ms(fn, warmup: int = 20, iters: int = 100) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    times.sort()
    return {
        "mean_ms": round(statistics.fmean(times), 4),
        "p50_ms": round(times[len(times) // 2], 4),
        "p95_ms": round(times[int(len(times) * 0.95)], 4),
        "min_ms": round(times[0], 4),
    }


@torch.inference_mode()
def profile_lilicorr_draft_pieces(draft_dir: Path, iters: int = 100) -> dict[str, Any]:
    """Time the 3 pieces of the Gate-2 LiLiCorr draft step on B200 GPU."""
    from patches.vllm_inkling2_lilicorr import (
        INKLING2_HIDDEN_SIZE,
        INKLING2_LOGIT_SOFT_CAP,
        INKLING2_UNPADDED_VOCAB_SIZE,
        INKLING2_VOCAB_SIZE,
        Inkling2LiLiCorrSpec,
        StandaloneInkling2LiLiCorrDraft,
        _apply_rotary_pos_emb,
        _build_rope_cos_sin,
        apply_softcap_and_vocab_mask,
        scatter_lattice_conditional_logits,
    )
    from safetensors.torch import load_file

    device = torch.device("cuda")
    dtype = torch.bfloat16

    spec = Inkling2LiLiCorrSpec.from_dict(json.loads((draft_dir / "config.json").read_text(encoding="utf-8")))
    drafter = StandaloneInkling2LiLiCorrDraft(spec).to(device=device, dtype=dtype).eval()
    sd = load_file(str(draft_dir / "model.safetensors"), device=str(device))
    drafter.load_state_dict(sd, strict=False)
    lm_head_w = torch.randn((INKLING2_VOCAB_SIZE, INKLING2_HIDDEN_SIZE), device=device, dtype=dtype) * 0.02
    embed_w = torch.randn((INKLING2_VOCAB_SIZE, INKLING2_HIDDEN_SIZE), device=device, dtype=dtype) * 0.02

    def embed_fn(tok_ids: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.embedding(tok_ids, embed_w)

    bsz = 1
    block_size = 8
    n_spec = 7
    topk = 8
    hidden_dim = INKLING2_HIDDEN_SIZE

    results: dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(0),
        "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "draft_dir": str(draft_dir),
        "num_draft_layers": len(drafter.layers),
        "lilicorr_num_layers": drafter.spec.lilicorr_num_layers,
        "by_context_len": {},
    }

    # --- Piece 1b: lm_head + FP32 softcap + mask + log_softmax + topk(8) (independent of context len) ---
    sample_hidden = torch.randn((bsz, n_spec, hidden_dim), device=device, dtype=dtype)
    anchor_hidden = torch.randn((bsz, hidden_dim), device=device, dtype=dtype)

    t_lm_head = _cuda_time_ms(lambda: torch.nn.functional.linear(sample_hidden, lm_head_w), iters=iters)
    raw_logits = torch.nn.functional.linear(sample_hidden, lm_head_w)

    def _softcap_logsm_topk():
        sc = apply_softcap_and_vocab_mask(raw_logits, soft_cap=INKLING2_LOGIT_SOFT_CAP, unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE)
        vl = sc[..., :INKLING2_UNPADDED_VOCAB_SIZE]
        c_logits, c_ids = torch.topk(vl, k=topk, dim=-1)
        c_lp = c_logits - torch.logsumexp(vl, dim=-1, keepdim=True)
        return c_lp, c_ids

    t_softcap_topk = _cuda_time_ms(_softcap_logsm_topk, iters=iters)
    cand_lp, cand_ids = _softcap_logsm_topk()

    t_softcap_only = _cuda_time_ms(
        lambda: apply_softcap_and_vocab_mask(raw_logits, soft_cap=INKLING2_LOGIT_SOFT_CAP, unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE),
        iters=iters,
    )

    results["piece_1b_lm_head_and_topk"] = {
        "lm_head_linear_ms": t_lm_head,
        "softcap_only_ms": t_softcap_only,
        "softcap_logsoftmax_topk_ms": t_softcap_topk,
    }

    # --- Piece 2: 2-layer LiLiCorr candidate-lattice correlator ---
    anchor_4d = anchor_hidden[:, None, None, :]

    def _correlator():
        s_scores, p_scores = drafter.lilicorr(
            candidate_token_ids=cand_ids.unsqueeze(1),
            candidate_log_probs=cand_lp.unsqueeze(1),
            pass_hidden=sample_hidden.unsqueeze(1),
            embed_tokens=embed_fn,
            anchor_hidden=anchor_4d,
        )
        ls, lpr = drafter.lilicorr.compose_log_factors(start_scores=s_scores, pair_scores=p_scores)
        return ls.squeeze(1), lpr.squeeze(1)

    t_corr = _cuda_time_ms(_correlator, iters=iters)
    log_start, log_pair = _correlator()
    results["piece_2_lilicorr_correlator"] = {
        "score_and_compose_ms": t_corr,
    }

    # --- Piece 3: 7x 201K-vocab scatter + gumbel_sample loop ---
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    gs_params = inspect.signature(gumbel_sample).parameters
    logits_cache = torch.empty((16, n_spec, INKLING2_VOCAB_SIZE), device=device, dtype=torch.float32)
    row_mapping = torch.arange(16, device=device, dtype=torch.int32)
    idx_map = torch.zeros((bsz, n_spec), device=device, dtype=torch.int32)
    temp_t = torch.tensor([1.0], device=device, dtype=torch.float32)
    seeds_t = torch.tensor([42], device=device, dtype=torch.int64)
    sample_pos = torch.arange(10, 10 + n_spec, device=device, dtype=torch.int64).unsqueeze(0)
    step_cols = torch.arange(n_spec, device=device, dtype=torch.int32).unsqueeze(1).expand(n_spec, bsz).contiguous()
    draft_tokens_out = torch.zeros((bsz, n_spec), device=device, dtype=torch.int64)

    def _piece3_full_vocab_7x():
        node = log_start
        for s in range(n_spec):
            step_logits = scatter_lattice_conditional_logits(
                candidate_ids=cand_ids[:, s : s + 1, :],
                node_potentials=node.unsqueeze(1),
                vocab_size=INKLING2_VOCAB_SIZE,
                unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE,
            ).squeeze(1)
            gs_kw: dict[str, Any] = {
                "apply_temperature": True,
                "is_drafting": True,
                "logits_cache": logits_cache,
                "logits_cache_col": step_cols[s, :bsz],
                "use_fp64": False,
            }
            if "logits_cache_row_mapping" in gs_params:
                gs_kw["logits_cache_row_mapping"] = row_mapping
            sampled_tok = gumbel_sample(
                step_logits,
                idx_map[:, s],
                temp_t,
                seeds_t,
                sample_pos[:, s] - 1,
                **gs_kw,
            )
            draft_tokens_out[:, s] = sampled_tok
            prev_idx = (cand_ids[:, s, :] == sampled_tok.unsqueeze(-1)).long().argmax(dim=-1)
            if s + 1 < n_spec:
                node = torch.gather(
                    log_pair[:, s, :, :],
                    1,
                    prev_idx.view(-1, 1, 1).expand(-1, 1, topk),
                ).squeeze(1)

    def _piece3_scatter_only_7x():
        node = log_start
        for s in range(n_spec):
            _ = scatter_lattice_conditional_logits(
                candidate_ids=cand_ids[:, s : s + 1, :],
                node_potentials=node.unsqueeze(1),
                vocab_size=INKLING2_VOCAB_SIZE,
                unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE,
            ).squeeze(1)
            if s + 1 < n_spec:
                node = log_pair[:, s, 0, :]

    def _piece3_compact_topk8_7x():
        # Hypothetical fast sampling over K=8 candidates + single sparse scatter into pre-zeroed/neg-inf cache
        node = log_start
        for s in range(n_spec):
            # Greedy / compact top-8 sampling (no 201K full softmax!)
            prev_idx = node.argmax(dim=-1)
            draft_tokens_out[:, s] = torch.gather(cand_ids[:, s, :], 1, prev_idx.unsqueeze(-1)).squeeze(-1)
            if s + 1 < n_spec:
                node = torch.gather(
                    log_pair[:, s, :, :],
                    1,
                    prev_idx.view(-1, 1, 1).expand(-1, 1, topk),
                ).squeeze(1)

    # Also test CUDA-graphed Piece 1b + Piece 2 + Piece 3 (as happens inside vLLM FULL CUDA graph!)
    t_p3_full = _cuda_time_ms(_piece3_full_vocab_7x, iters=iters)
    t_p3_scatter = _cuda_time_ms(_piece3_scatter_only_7x, iters=iters)
    t_p3_compact = _cuda_time_ms(_piece3_compact_topk8_7x, iters=iters)

    # Capture Piece 1b + Piece 2 + Piece 3 inside a CUDA graph to measure true graph-replay time
    s_stream = torch.cuda.Stream()
    s_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_stream):
        for _ in range(5):
            _softcap_logsm_topk()
            _correlator()
            _piece3_full_vocab_7x()
    torch.cuda.current_stream().wait_stream(s_stream)

    g_p1b = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_p1b):
        _rl = torch.nn.functional.linear(sample_hidden, lm_head_w)
        _sc = apply_softcap_and_vocab_mask(_rl, soft_cap=INKLING2_LOGIT_SOFT_CAP, unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE)
        _vl = _sc[..., :INKLING2_UNPADDED_VOCAB_SIZE]
        _cl, _cid = torch.topk(_vl, k=topk, dim=-1)
        _clp = _cl - torch.logsumexp(_vl, dim=-1, keepdim=True)

    g_p2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_p2):
        _ss, _ps = drafter.lilicorr(
            candidate_token_ids=cand_ids.unsqueeze(1),
            candidate_log_probs=cand_lp.unsqueeze(1),
            pass_hidden=sample_hidden.unsqueeze(1),
            embed_tokens=embed_fn,
            anchor_hidden=anchor_4d,
        )
        _ls, _lpr = drafter.lilicorr.compose_log_factors(start_scores=_ss, pair_scores=_ps)

    g_p3 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_p3):
        _piece3_full_vocab_7x()

    results["piece_3_scatter_and_gumbel_7x"] = {
        "eager_full_201k_7x_ms": t_p3_full,
        "eager_scatter_only_7x_ms": t_p3_scatter,
        "eager_compact_topk8_only_ms": t_p3_compact,
    }
    results["cudagraph_replay_pieces_1b_2_3"] = {
        "piece_1b_lmhead_softcap_topk_cg_ms": _cuda_time_ms(g_p1b.replay, iters=iters),
        "piece_2_correlator_cg_ms": _cuda_time_ms(g_p2.replay, iters=iters),
        "piece_3_full_201k_7x_cg_ms": _cuda_time_ms(g_p3.replay, iters=iters),
    }

    # --- Piece 1a: Standalone 5-layer DFlash backbone across context lengths (SDPA / FA) ---
    for ctx_len in (256, 1024, 4096, 8192):
        noise_emb = torch.randn((bsz, block_size, hidden_dim), device=device, dtype=dtype)
        # Pre-projected context hidden [bsz, ctx_len, hidden_dim] (mirrors cached KV in serving;
        # note: in serving, only 1-8 new context tokens run fc/k_proj/v_proj per step, while
        # SDPA attends over full ctx_len cached KV!)
        ctx_proj = torch.randn((bsz, ctx_len, hidden_dim), device=device, dtype=dtype)
        pos_ids = torch.arange(ctx_len + block_size, device=device, dtype=torch.long).unsqueeze(0)

        # Measure full 5-layer standalone forward with cached K/V simulation vs full recompute
        # Precompute cached K/V per layer just like vLLM KV cache does!
        kv_cache = []
        ctx_pos = pos_ids[:, :ctx_len]
        qry_pos = pos_ids[:, ctx_len:]

        cos_k, sin_k = _build_rope_cos_sin(ctx_pos, drafter.spec.head_dim, drafter.spec.rope_theta, dtype)
        cos_q, sin_q = _build_rope_cos_sin(qry_pos, drafter.spec.head_dim, drafter.spec.rope_theta, dtype)
        for layer in drafter.layers:
            attn = layer.self_attn
            k_c = attn.k_norm(attn.k_proj(ctx_proj).view(bsz, ctx_len, attn.num_kv_heads, attn.head_dim)).transpose(1, 2)
            k_c = _apply_rotary_pos_emb(k_c, cos_k, sin_k)
            v_c = attn.v_proj(ctx_proj).view(bsz, ctx_len, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
            kv_cache.append((k_c, v_c))

        def _run_n_layers_cached(n_layers: int):
            h = noise_emb
            for li in range(n_layers):
                layer = drafter.layers[li]
                attn = layer.self_attn
                k_cached, v_cached = kv_cache[li]
                residual = h
                h_n = layer.input_layernorm(h)
                q = attn.q_norm(attn.q_proj(h_n).view(bsz, block_size, attn.num_heads, attn.head_dim)).transpose(1, 2)
                k_q = attn.k_norm(attn.k_proj(h_n).view(bsz, block_size, attn.num_kv_heads, attn.head_dim)).transpose(1, 2)
                v_q = attn.v_proj(h_n).view(bsz, block_size, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
                q = _apply_rotary_pos_emb(q, cos_q, sin_q)
                k_q = _apply_rotary_pos_emb(k_q, cos_q, sin_q)
                k_full = torch.cat([k_cached, k_q], dim=2)
                v_full = torch.cat([v_cached, v_q], dim=2)
                if attn.num_kv_heads != attn.num_heads:
                    rep = attn.num_heads // attn.num_kv_heads
                    k_full = k_full.repeat_interleave(rep, dim=1)
                    v_full = v_full.repeat_interleave(rep, dim=1)
                attn_out = torch.nn.functional.scaled_dot_product_attention(
                    q, k_full, v_full, is_causal=False
                )
                attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, block_size, -1)
                h = residual + attn.o_proj(attn_out)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            return drafter.norm(h)

        # Capture 5-layer and 3-layer cached backbone in CUDA graphs
        g_5l = torch.cuda.CUDAGraph()
        for _ in range(5):
            _run_n_layers_cached(5)
        torch.cuda.synchronize()
        with torch.cuda.graph(g_5l):
            _ = _run_n_layers_cached(5)

        g_3l = torch.cuda.CUDAGraph()
        for _ in range(5):
            _run_n_layers_cached(3)
        torch.cuda.synchronize()
        with torch.cuda.graph(g_3l):
            _ = _run_n_layers_cached(3)

        t5 = _cuda_time_ms(g_5l.replay, iters=iters)
        t3 = _cuda_time_ms(g_3l.replay, iters=iters)
        results["by_context_len"][str(ctx_len)] = {
            "backbone_5L_sdpa_cg_ms": t5,
            "backbone_3L_sdpa_cg_ms": t3,
            "delta_5L_minus_3L_ms": round(t5["p50_ms"] - t3["p50_ms"], 4),
        }

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Path A: DSpark inspector + B200 3-piece draft profiler")
    parser.add_argument("--hf-cache", type=Path, default=Path("/mnt/exp/hf_cache"))
    parser.add_argument("--draft-dir", type=Path, default=Path("/mnt/exp/checkpoints/final_lilicorr_export"))
    parser.add_argument("--output", type=Path, default=Path("/mnt/exp/audits/path_a_profile.json"))
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    report = {
        "dspark_inspection": inspect_bundled_dspark(args.hf_cache),
        "lilicorr_b200_profile": profile_lilicorr_draft_pieces(args.draft_dir, iters=args.iters),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Print compact human-readable summary
    dsp = report["dspark_inspection"]
    prof = report["lilicorr_b200_profile"]
    print("=== BUNDLED DSPARK INSPECTION ===")
    print("Snapshot:", dsp.get("snapshot_dir"))
    print("MTP file:", dsp.get("mtp_file"), "size_mb:", dsp.get("mtp_size_mb"), "total_params:", dsp.get("mtp_total_params"))
    print("MTP params by dtype:", dsp.get("mtp_params_by_dtype"))
    print("Spec config:", json.dumps(dsp.get("spec_related_config"), indent=2))
    print("vLLM dspark files:", dsp.get("vllm_dspark_files"))
    print("\n=== B200 3-PIECE DRAFT PROFILE (CUDAGRAPH REPLAY P50 ms) ===")
    cg = prof["cudagraph_replay_pieces_1b_2_3"]
    print(f"  Piece 1b (lm_head + FP32 softcap/log_softmax + topk8) [CG]: {cg['piece_1b_lmhead_softcap_topk_cg_ms']['p50_ms']:.3f} ms")
    print(f"  Piece 2  (2L LiLiCorr lattice correlator)             [CG]: {cg['piece_2_correlator_cg_ms']['p50_ms']:.3f} ms")
    print(f"  Piece 3  (7x 201K-vocab scatter + gumbel_sample)      [CG]: {cg['piece_3_full_201k_7x_cg_ms']['p50_ms']:.3f} ms")
    print(f"  (Piece 3 eager scatter-only 7x: {prof['piece_3_scatter_and_gumbel_7x']['eager_scatter_only_7x_ms']['p50_ms']:.3f} ms | compact topk8: {prof['piece_3_scatter_and_gumbel_7x']['eager_compact_topk8_only_ms']['p50_ms']:.3f} ms)")
    print("  Piece 1a (DFlash backbone SDPA CG, 5L vs 3L):")
    for ctx, vals in prof["by_context_len"].items():
        print(f"    ctx={int(ctx):5d}: 5L={vals['backbone_5L_sdpa_cg_ms']['p50_ms']:.3f} ms | 3L={vals['backbone_3L_sdpa_cg_ms']['p50_ms']:.3f} ms | delta={vals['delta_5L_minus_3L_ms']:+.3f} ms")
    print(f"\nSaved full report -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
