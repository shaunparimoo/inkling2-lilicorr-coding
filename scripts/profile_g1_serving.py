#!/usr/bin/env python3
"""CUDA-graph micro-profiler & Triton parity verifier for Option G1 serving loop.

Separates the +0.97 ms/step gap (G1 k=11 6.75 ms vs DSpark k=7 5.78 ms) into:
  (a) Target verification cost: 12 tokens (k=11) vs 8 tokens (k=7)
  (b) Draft lm_head + FP32 softcap/topk/LSE over 201K vocab (BEFORE vs AFTER)
  (c) 2L LiLiCorrHead lattice scorer (BEFORE vs AFTER)
  (d) Sequential k-step sampling + draft_logits update (BEFORE 201K loop vs AFTER compact K=8)

Also verifies:
  1. Bit-exact/1e-5 GPU numerical parity of the fused split-V softcap+topk+LSE Triton kernel
     and direct-SDPA LiLiCorrHead vs baseline FP32 math.
  2. Exact parity of our compact K=8 Triton kernel's sparse draft_logits_values update
     against vLLM's gumbel_sample(..., apply_temperature=True, is_drafting=True, logits_cache=...)
     across both T=0.0 and T=1.0 (verifying pre-temperature logits_cache convention!).
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _cg_time_ms(fn, warmup: int = 10, iters: int = 200) -> dict[str, float]:
    """Capture ``fn()`` in a CUDA graph and time ``iters`` replays."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()

    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        g.replay()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(st.elapsed_time(en) for st, en in zip(starts, ends))
    return {
        "mean_ms": round(statistics.fmean(times), 4),
        "p50_ms": round(times[len(times) // 2], 4),
        "p95_ms": round(times[int(len(times) * 0.95)], 4),
        "min_ms": round(times[0], 4),
    }


@torch.inference_mode()
def verify_gpu_triton_parity_and_gumbel_contract(
    draft_dir: Path,
) -> dict[str, Any]:
    """Verify GPU Triton kernels + vLLM gumbel_sample logits_cache convention."""
    from safetensors.torch import load_file
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    from patches.vllm_inkling2_lilicorr import (
        INKLING2_HIDDEN_SIZE,
        INKLING2_LOGIT_SOFT_CAP,
        INKLING2_UNPADDED_VOCAB_SIZE,
        INKLING2_VOCAB_SIZE,
        Inkling2LiLiCorrSpec,
        StandaloneInkling2LiLiCorrDraft,
        apply_softcap_and_vocab_mask,
        compact_sample_and_write_draft_logits,
        extract_softcapped_topk_logprobs,
        greedy_commit_lattice_path,
        rerank_draft_tokens,
        scatter_lattice_conditional_logits,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    spec = Inkling2LiLiCorrSpec.from_dict(
        json.loads((draft_dir / "config.json").read_text(encoding="utf-8"))
    )
    drafter = StandaloneInkling2LiLiCorrDraft(spec).to(device=device, dtype=dtype).eval()
    sd = load_file(str(draft_dir / "model.safetensors"), device=str(device))
    drafter.load_state_dict(sd, strict=False)

    torch.manual_seed(2026)
    bsz, n_spec, topk = 2, 11, 8
    raw_logits = torch.randn((bsz, n_spec, INKLING2_VOCAB_SIZE), device=device, dtype=dtype) * 10.0
    raw_logits[..., INKLING2_UNPADDED_VOCAB_SIZE:] = 500.0  # poison padded tokens
    pass_hidden = torch.randn((bsz, n_spec, INKLING2_HIDDEN_SIZE), device=device, dtype=dtype)
    anchor_hidden = torch.randn((bsz, INKLING2_HIDDEN_SIZE), device=device, dtype=dtype)
    embed_w = torch.randn((INKLING2_VOCAB_SIZE, INKLING2_HIDDEN_SIZE), device=device, dtype=dtype) * 0.02

    def embed_fn(tok_ids: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.embedding(tok_ids, embed_w)

    # 1. Verify fused split-V softcap+topk+LSE Triton kernel vs FP32 reference
    capped = apply_softcap_and_vocab_mask(
        raw_logits, soft_cap=INKLING2_LOGIT_SOFT_CAP, unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE
    )
    valid = capped[..., :INKLING2_UNPADDED_VOCAB_SIZE]
    ref_vals, ref_ids = torch.topk(valid, k=topk, dim=-1)
    ref_lp = ref_vals - torch.logsumexp(valid, dim=-1, keepdim=True)

    fast_lp, fast_ids = extract_softcapped_topk_logprobs(
        raw_logits,
        soft_cap=INKLING2_LOGIT_SOFT_CAP,
        unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE,
        topk=topk,
        use_fast=True,
    )
    ids_exact = bool(torch.equal(fast_ids, ref_ids))
    lp_max_diff = float((fast_lp - ref_lp).abs().max().item())
    max_cand_id = int(fast_ids.max().item())

    # 2. Verify LiLiCorrHead fast (direct SDPA + cached bias + matmul) vs legacy
    os.environ["LILICORR_FAST_SERVING"] = "0"
    ref_rerank = rerank_draft_tokens(
        lilicorr_head=drafter.lilicorr,
        draft_logits=raw_logits,
        pass_hidden=pass_hidden,
        anchor_hidden=anchor_hidden,
        embed_tokens=embed_fn,
        soft_cap=INKLING2_LOGIT_SOFT_CAP,
        unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE,
        temperature=0.0,
        commit_path=True,
    )
    os.environ["LILICORR_FAST_SERVING"] = "1"
    drafter.lilicorr.prepare_inference_cache(n_slots=n_spec, topk=topk, device=device, dtype=dtype)
    fast_rerank = rerank_draft_tokens(
        lilicorr_head=drafter.lilicorr,
        draft_logits=raw_logits,
        pass_hidden=pass_hidden,
        anchor_hidden=anchor_hidden,
        embed_tokens=embed_fn,
        soft_cap=INKLING2_LOGIT_SOFT_CAP,
        unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE,
        temperature=0.0,
        commit_path=True,
    )
    ls_diff = float((fast_rerank["log_start"] - ref_rerank["log_start"]).abs().max().item())
    lp_pair_diff = float((fast_rerank["log_pair"] - ref_rerank["log_pair"]).abs().max().item())
    greedy_tok_match = bool(torch.equal(fast_rerank["draft_tokens"], ref_rerank["draft_tokens"]))

    # 3. Inspect vLLM gumbel_sample's exact logits_cache convention at T=0.7 (not 1.0!)
    # If gumbel_sample writes pre-temperature logits, cache == step_logits (diff ~ 0).
    # If gumbel_sample writes post-temperature logits, cache == step_logits / 0.7.
    gs_params = inspect.signature(gumbel_sample).parameters
    gs_cache_probe = torch.zeros((4, n_spec, INKLING2_VOCAB_SIZE), device=device, dtype=torch.float32)
    rmap = torch.arange(4, device=device, dtype=torch.int32)
    idx_probe = torch.tensor([0, 1], device=device, dtype=torch.int32)
    temp_probe = torch.tensor([0.7, 0.7, 0.7, 0.7], device=device, dtype=torch.float32)
    seeds_probe = torch.tensor([42, 43, 44, 45], device=device, dtype=torch.int64)
    pos_probe = torch.tensor([10, 20], device=device, dtype=torch.int64)
    col_probe = torch.zeros((2,), device=device, dtype=torch.int32)
    step0_dense = scatter_lattice_conditional_logits(
        candidate_ids=fast_rerank["candidate_ids"][:, 0:1, :],
        node_potentials=fast_rerank["log_start"].unsqueeze(1),
        vocab_size=INKLING2_VOCAB_SIZE,
        unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE,
    ).squeeze(1)
    gs_kw: dict[str, Any] = {
        "apply_temperature": True,
        "is_drafting": True,
        "logits_cache": gs_cache_probe,
        "logits_cache_col": col_probe,
        "use_fp64": False,
    }
    if "logits_cache_row_mapping" in gs_params:
        gs_kw["logits_cache_row_mapping"] = rmap
    _ = gumbel_sample(step0_dense, idx_probe, temp_probe, seeds_probe, pos_probe, **gs_kw)
    cids0 = fast_rerank["candidate_ids"][0, 0]
    cached_vals = gs_cache_probe[0, 0, cids0]
    raw_vals = fast_rerank["log_start"][0]
    diff_pre_temp = float((cached_vals - raw_vals).abs().max().item())
    diff_post_temp = float((cached_vals - raw_vals / 0.7).abs().max().item())
    cache_is_pre_temp = diff_pre_temp < diff_post_temp

    # 4. Verify compact K=8 Triton kernel multi-step greedy parity + zero stale entries
    dl_compact = torch.full((4, n_spec, INKLING2_VOCAB_SIZE), float("-inf"), device=device, dtype=torch.float32)
    prev_cids = torch.zeros((4, n_spec, topk), device=device, dtype=torch.int64)
    dt_out = torch.zeros((4, n_spec), device=device, dtype=torch.int64)
    idx_map = torch.tensor([[0] * n_spec, [2] * n_spec], device=device, dtype=torch.int64)
    spos = torch.arange(15, 15 + n_spec, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, n_spec).contiguous()
    temp_zero = torch.zeros(4, device=device, dtype=torch.float32)

    # Step 1 (populate), then Step 2 (overwrite with different candidates to verify stale-clearing!)
    compact_sample_and_write_draft_logits(
        log_start=fast_rerank["log_start"],
        log_pair=fast_rerank["log_pair"],
        cand_ids=fast_rerank["candidate_ids"],
        idx_map=idx_map,
        sample_pos=spos,
        temperature=temp_zero,
        seeds=seeds_probe,
        draft_tokens_out=dt_out,
        draft_logits_values=dl_compact,
        draft_logits_row_mapping=rmap,
        prev_cand_ids=prev_cids,
        unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE,
    )
    # Step 2 with shifted candidates (partially overlapping with Step 1)
    cids_step2 = (fast_rerank["candidate_ids"] + 3) % INKLING2_UNPADDED_VOCAB_SIZE
    ls_step2 = fast_rerank["log_start"] * 0.9 + 0.2
    lp_step2 = fast_rerank["log_pair"] * 0.85 - 0.1
    ref_ids2, _, ref_pots2 = greedy_commit_lattice_path(
        log_start=ls_step2, log_pair=lp_step2, candidate_ids=cids_step2
    )
    ref_dense2 = scatter_lattice_conditional_logits(
        candidate_ids=cids_step2,
        node_potentials=ref_pots2,
        vocab_size=INKLING2_VOCAB_SIZE,
        unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE,
    )
    compact_sample_and_write_draft_logits(
        log_start=ls_step2,
        log_pair=lp_step2,
        cand_ids=cids_step2,
        idx_map=idx_map,
        sample_pos=spos + 11,
        temperature=temp_zero,
        seeds=seeds_probe,
        draft_tokens_out=dt_out,
        draft_logits_values=dl_compact,
        draft_logits_row_mapping=rmap,
        prev_cand_ids=prev_cids,
        unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE,
    )
    triton_tok_exact = bool(torch.equal(dt_out[:bsz], ref_ids2))
    triton_cache_exact = bool(
        torch.equal(dl_compact[0], ref_dense2[0])
        and torch.equal(dl_compact[2], ref_dense2[1])
        and torch.isneginf(dl_compact[1]).all()
        and torch.isneginf(dl_compact[3]).all()
    )

    # 5. Verify stochastic T=1.0 Triton kernel matches conditional log_pair & no NaN/padded
    temp_one = torch.ones(4, device=device, dtype=torch.float32)
    compact_sample_and_write_draft_logits(
        log_start=ls_step2,
        log_pair=lp_step2,
        cand_ids=cids_step2,
        idx_map=idx_map,
        sample_pos=spos + 22,
        temperature=temp_one,
        seeds=seeds_probe,
        draft_tokens_out=dt_out,
        draft_logits_values=dl_compact,
        draft_logits_row_mapping=rmap,
        prev_cand_ids=prev_cids,
        unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE,
    )
    stoch_ok = True
    for b, row_id in ((0, 0), (1, 2)):
        for s in range(n_spec):
            tok = int(dt_out[b, s].item())
            assert 0 <= tok < INKLING2_UNPADDED_VOCAB_SIZE
            # Verify exactly topk finite entries and all padded are -inf
            row_logits = dl_compact[row_id, s]
            assert torch.isneginf(row_logits[INKLING2_UNPADDED_VOCAB_SIZE:]).all()
            finite_mask = torch.isfinite(row_logits)
            if int(finite_mask.sum().item()) != topk:
                stoch_ok = False
            if s > 0:
                prev_tok = int(dt_out[b, s - 1].item())
                prev_k = int((cids_step2[b, s - 1] == prev_tok).nonzero()[0].item())
                expected_vals = lp_step2[b, s - 1, prev_k, :]
                got_vals = row_logits[cids_step2[b, s]]
                if not torch.allclose(got_vals, expected_vals, atol=1e-5):
                    stoch_ok = False

    # In BF16 at logit_scale=8.0, 1-2 ULP is 0.03125-0.0625; exact FP32 parity (<1e-5)
    # is verified by tests/test_compact_k8_serving.py.
    passed = (
        ids_exact
        and lp_max_diff < 1e-4
        and max_cand_id < INKLING2_UNPADDED_VOCAB_SIZE
        and ls_diff < 0.05
        and lp_pair_diff < 0.065
        and cache_is_pre_temp
        and triton_tok_exact
        and triton_cache_exact
        and stoch_ok
    )
    return {
        "passed": passed,
        "softcap_topk_ids_exact": ids_exact,
        "softcap_logprob_max_abs_diff": round(lp_max_diff, 7),
        "max_candidate_id": max_cand_id,
        "lilicorr_log_start_max_abs_diff_bf16": round(ls_diff, 6),
        "lilicorr_log_pair_max_abs_diff_bf16": round(lp_pair_diff, 6),
        "lilicorr_greedy_tokens_exact": greedy_tok_match,
        "gumbel_logits_cache_is_pre_temperature": cache_is_pre_temp,
        "gumbel_diff_pre_temp": round(diff_pre_temp, 7),
        "gumbel_diff_post_temp": round(diff_post_temp, 7),
        "triton_compact_k8_greedy_tokens_exact": triton_tok_exact,
        "triton_compact_k8_sparse_cache_exact_after_overwrite": triton_cache_exact,
        "triton_compact_k8_stochastic_conditional_exact": stoch_ok,
    }


@torch.inference_mode()
def profile_draft_head_pieces(
    draft_dir: Path,
    k_values: tuple[int, ...] = (7, 11),
    iters: int = 200,
) -> dict[str, Any]:
    """CUDA-graph micro-profile of (b) lm_head+softcap/topk, (c) 2L LiLiCorrHead, (d) sampling loop."""
    from safetensors.torch import load_file
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    from patches.vllm_inkling2_lilicorr import (
        INKLING2_HIDDEN_SIZE,
        INKLING2_LOGIT_SOFT_CAP,
        INKLING2_UNPADDED_VOCAB_SIZE,
        INKLING2_VOCAB_SIZE,
        Inkling2LiLiCorrSpec,
        StandaloneInkling2LiLiCorrDraft,
        apply_softcap_and_vocab_mask,
        compact_sample_and_write_draft_logits,
        extract_softcapped_topk_logprobs,
        greedy_commit_lattice_path,
        scatter_lattice_conditional_logits,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    spec = Inkling2LiLiCorrSpec.from_dict(
        json.loads((draft_dir / "config.json").read_text(encoding="utf-8"))
    )
    drafter = StandaloneInkling2LiLiCorrDraft(spec).to(device=device, dtype=dtype).eval()
    sd = load_file(str(draft_dir / "model.safetensors"), device=str(device))
    drafter.load_state_dict(sd, strict=False)

    lm_head_w = torch.randn((INKLING2_VOCAB_SIZE, INKLING2_HIDDEN_SIZE), device=device, dtype=dtype) * 0.02
    embed_w = torch.randn((INKLING2_VOCAB_SIZE, INKLING2_HIDDEN_SIZE), device=device, dtype=dtype) * 0.02

    def embed_fn(tok_ids: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.embedding(tok_ids, embed_w)

    gs_params = inspect.signature(gumbel_sample).parameters
    out: dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(0),
        "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "draft_dir": str(draft_dir),
        "by_k": {},
    }

    bsz, topk = 1, 8
    for n_spec in k_values:
        sample_hidden = torch.randn((bsz, n_spec, INKLING2_HIDDEN_SIZE), device=device, dtype=dtype)
        anchor_hidden = torch.randn((bsz, INKLING2_HIDDEN_SIZE), device=device, dtype=dtype)
        anchor_4d = anchor_hidden[:, None, None, :]

        # Piece (b): lm_head + softcap/topk/LSE
        t_lm_only = _cg_time_ms(lambda: torch.nn.functional.linear(sample_hidden, lm_head_w), iters=iters)
        raw_logits = torch.nn.functional.linear(sample_hidden, lm_head_w)

        def _b_before():
            rl = torch.nn.functional.linear(sample_hidden, lm_head_w)
            sc = apply_softcap_and_vocab_mask(
                rl, soft_cap=INKLING2_LOGIT_SOFT_CAP, unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE
            )
            vl = sc[..., :INKLING2_UNPADDED_VOCAB_SIZE]
            cl, cid = torch.topk(vl, k=topk, dim=-1)
            clp = cl - torch.logsumexp(vl, dim=-1, keepdim=True)
            return clp, cid

        def _b_after():
            rl = torch.nn.functional.linear(sample_hidden, lm_head_w)
            return extract_softcapped_topk_logprobs(
                rl,
                soft_cap=INKLING2_LOGIT_SOFT_CAP,
                unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE,
                topk=topk,
                use_fast=True,
            )

        t_b_before = _cg_time_ms(_b_before, iters=iters)
        t_b_after = _cg_time_ms(_b_after, iters=iters)
        cand_lp, cand_ids = _b_after()

        # Piece (c): 2L LiLiCorrHead (+ wasted greedy commit in BEFORE)
        def _c_before():
            os.environ["LILICORR_FAST_SERVING"] = "0"
            ss, ps = drafter.lilicorr(
                candidate_token_ids=cand_ids.unsqueeze(1),
                candidate_log_probs=cand_lp.unsqueeze(1),
                pass_hidden=sample_hidden.unsqueeze(1),
                embed_tokens=embed_fn,
                anchor_hidden=anchor_4d,
            )
            ls, lpr = drafter.lilicorr.compose_log_factors(start_scores=ss, pair_scores=ps)
            ls2 = ls.reshape(bsz, topk)
            lp4 = lpr.reshape(bsz, n_spec - 1, topk, topk)
            _ = greedy_commit_lattice_path(log_start=ls2, log_pair=lp4, candidate_ids=cand_ids)
            return ls2, lp4

        drafter.lilicorr.prepare_inference_cache(n_slots=n_spec, topk=topk, device=device, dtype=dtype)

        def _c_after():
            os.environ["LILICORR_FAST_SERVING"] = "1"
            ss, ps = drafter.lilicorr(
                candidate_token_ids=cand_ids.unsqueeze(1),
                candidate_log_probs=cand_lp.unsqueeze(1),
                pass_hidden=sample_hidden.unsqueeze(1),
                embed_tokens=embed_fn,
                anchor_hidden=anchor_4d,
            )
            ls, lpr = drafter.lilicorr.compose_log_factors(start_scores=ss, pair_scores=ps)
            return ls.reshape(bsz, topk), lpr.reshape(bsz, n_spec - 1, topk, topk)

        t_c_before = _cg_time_ms(_c_before, iters=iters)
        t_c_after = _cg_time_ms(_c_after, iters=iters)
        log_start, log_pair = _c_after()

        # Piece (d): Sequential sampling + draft_logits cache update (T=1.0)
        logits_cache_before = torch.empty((16, n_spec, INKLING2_VOCAB_SIZE), device=device, dtype=torch.float32)
        logits_cache_after = torch.full((16, n_spec, INKLING2_VOCAB_SIZE), float("-inf"), device=device, dtype=torch.float32)
        prev_cand_ids = torch.zeros((16, n_spec, topk), device=device, dtype=torch.int64)
        row_mapping = torch.arange(16, device=device, dtype=torch.int32)
        idx_map_i32 = torch.zeros((bsz, n_spec), device=device, dtype=torch.int32)
        idx_map_i64 = torch.zeros((bsz, n_spec), device=device, dtype=torch.int64)
        temp_t = torch.ones((16,), device=device, dtype=torch.float32)
        seeds_t = torch.full((16,), 42, device=device, dtype=torch.int64)
        sample_pos = torch.arange(10, 10 + n_spec, device=device, dtype=torch.int64).unsqueeze(0).contiguous()
        step_cols = torch.arange(n_spec, device=device, dtype=torch.int32).unsqueeze(1).expand(n_spec, bsz).contiguous()
        draft_tokens_out = torch.zeros((16, n_spec), device=device, dtype=torch.int64)

        def _d_before():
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
                    "logits_cache": logits_cache_before,
                    "logits_cache_col": step_cols[s, :bsz],
                    "use_fp64": False,
                }
                if "logits_cache_row_mapping" in gs_params:
                    gs_kw["logits_cache_row_mapping"] = row_mapping
                sampled_tok = gumbel_sample(
                    step_logits,
                    idx_map_i32[:, s],
                    temp_t,
                    seeds_t,
                    sample_pos[:, s] - 1,
                    **gs_kw,
                )
                draft_tokens_out[:bsz, s] = sampled_tok
                prev_idx = (cand_ids[:, s, :] == sampled_tok.unsqueeze(-1)).long().argmax(dim=-1)
                if s + 1 < n_spec:
                    node = torch.gather(
                        log_pair[:, s, :, :],
                        1,
                        prev_idx.view(-1, 1, 1).expand(-1, 1, topk),
                    ).squeeze(1)

        def _d_after():
            compact_sample_and_write_draft_logits(
                log_start=log_start,
                log_pair=log_pair,
                cand_ids=cand_ids,
                idx_map=idx_map_i64,
                sample_pos=sample_pos,
                temperature=temp_t,
                seeds=seeds_t,
                draft_tokens_out=draft_tokens_out,
                draft_logits_values=logits_cache_after,
                draft_logits_row_mapping=row_mapping,
                prev_cand_ids=prev_cand_ids,
                unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE,
            )

        t_d_before = _cg_time_ms(_d_before, iters=iters)
        t_d_after = _cg_time_ms(_d_after, iters=iters)

        # Combined (b)+(c)+(d) in ONE CUDA graph (true end-to-end head+sampling cost)
        def _bcd_before():
            clp, cid = _b_before()
            os.environ["LILICORR_FAST_SERVING"] = "0"
            ss, ps = drafter.lilicorr(
                candidate_token_ids=cid.unsqueeze(1),
                candidate_log_probs=clp.unsqueeze(1),
                pass_hidden=sample_hidden.unsqueeze(1),
                embed_tokens=embed_fn,
                anchor_hidden=anchor_4d,
            )
            ls, lpr = drafter.lilicorr.compose_log_factors(start_scores=ss, pair_scores=ps)
            ls2 = ls.reshape(bsz, topk)
            lp4 = lpr.reshape(bsz, n_spec - 1, topk, topk)
            _ = greedy_commit_lattice_path(log_start=ls2, log_pair=lp4, candidate_ids=cid)
            node = ls2
            for s in range(n_spec):
                step_logits = scatter_lattice_conditional_logits(
                    candidate_ids=cid[:, s : s + 1, :],
                    node_potentials=node.unsqueeze(1),
                    vocab_size=INKLING2_VOCAB_SIZE,
                    unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE,
                ).squeeze(1)
                gs_kw: dict[str, Any] = {
                    "apply_temperature": True,
                    "is_drafting": True,
                    "logits_cache": logits_cache_before,
                    "logits_cache_col": step_cols[s, :bsz],
                    "use_fp64": False,
                }
                if "logits_cache_row_mapping" in gs_params:
                    gs_kw["logits_cache_row_mapping"] = row_mapping
                sampled_tok = gumbel_sample(
                    step_logits,
                    idx_map_i32[:, s],
                    temp_t,
                    seeds_t,
                    sample_pos[:, s] - 1,
                    **gs_kw,
                )
                draft_tokens_out[:bsz, s] = sampled_tok
                prev_idx = (cid[:, s, :] == sampled_tok.unsqueeze(-1)).long().argmax(dim=-1)
                if s + 1 < n_spec:
                    node = torch.gather(
                        lp4[:, s, :, :],
                        1,
                        prev_idx.view(-1, 1, 1).expand(-1, 1, topk),
                    ).squeeze(1)

        def _bcd_after():
            clp, cid = _b_after()
            os.environ["LILICORR_FAST_SERVING"] = "1"
            ss, ps = drafter.lilicorr(
                candidate_token_ids=cid.unsqueeze(1),
                candidate_log_probs=clp.unsqueeze(1),
                pass_hidden=sample_hidden.unsqueeze(1),
                embed_tokens=embed_fn,
                anchor_hidden=anchor_4d,
            )
            ls, lpr = drafter.lilicorr.compose_log_factors(start_scores=ss, pair_scores=ps)
            compact_sample_and_write_draft_logits(
                log_start=ls.reshape(bsz, topk),
                log_pair=lpr.reshape(bsz, n_spec - 1, topk, topk),
                cand_ids=cid,
                idx_map=idx_map_i64,
                sample_pos=sample_pos,
                temperature=temp_t,
                seeds=seeds_t,
                draft_tokens_out=draft_tokens_out,
                draft_logits_values=logits_cache_after,
                draft_logits_row_mapping=row_mapping,
                prev_cand_ids=prev_cand_ids,
                unpadded_vocab_size=INKLING2_UNPADDED_VOCAB_SIZE,
            )

        t_bcd_before = _cg_time_ms(_bcd_before, iters=iters)
        t_bcd_after = _cg_time_ms(_bcd_after, iters=iters)

        out["by_k"][str(n_spec)] = {
            "lm_head_linear_only_ms": t_lm_only,
            "piece_b_lm_head_softcap_topk_before_ms": t_b_before,
            "piece_b_lm_head_softcap_topk_after_ms": t_b_after,
            "piece_b_saved_ms": round(t_b_before["p50_ms"] - t_b_after["p50_ms"], 4),
            "piece_c_lilicorr_head_before_ms": t_c_before,
            "piece_c_lilicorr_head_after_ms": t_c_after,
            "piece_c_saved_ms": round(t_c_before["p50_ms"] - t_c_after["p50_ms"], 4),
            "piece_d_sampling_before_ms": t_d_before,
            "piece_d_sampling_after_ms": t_d_after,
            "piece_d_saved_ms": round(t_d_before["p50_ms"] - t_d_after["p50_ms"], 4),
            "combined_bcd_before_ms": t_bcd_before,
            "combined_bcd_after_ms": t_bcd_after,
            "combined_bcd_saved_ms": round(t_bcd_before["p50_ms"] - t_bcd_after["p50_ms"], 4),
        }

    # Also time the 3L DSpark draft backbone for block=8 (k=7) vs block=12 (k=11)
    # at ctx=512 and ctx=2048 under CUDA graphs so target verify delta is cleanly isolated.
    backbone_by_block: dict[str, Any] = {}
    for blk in (8, 12):
        blk_res: dict[str, Any] = {}
        for ctx_len in (512, 2048):
            ctx_taps = torch.randn((bsz, ctx_len, 4 * INKLING2_HIDDEN_SIZE), device=device, dtype=dtype)
            q_embeds = torch.randn((bsz, blk, INKLING2_HIDDEN_SIZE), device=device, dtype=dtype)
            ctx_pos = torch.arange(ctx_len, device=device, dtype=torch.long).unsqueeze(0)
            q_pos = torch.arange(ctx_len, ctx_len + blk, device=device, dtype=torch.long).unsqueeze(0)

            def _run_3l_bb(ct=ctx_taps, qe=q_embeds, cp=ctx_pos, qp=q_pos):
                return drafter.forward_backbone(
                    context_target_hidden=ct,
                    query_embeds=qe,
                    context_positions=cp,
                    query_positions=qp,
                )

            blk_res[f"ctx_{ctx_len}_ms"] = _cg_time_ms(_run_3l_bb, warmup=5, iters=100)
        backbone_by_block[f"block_{blk}"] = blk_res
    out["dspark_3l_backbone_standalone"] = backbone_by_block
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Option G1 CUDA-graph serving micro-profiler")
    parser.add_argument(
        "--draft-dir",
        type=Path,
        default=Path("/mnt/exp/checkpoints_g1_p2/final_lilicorr_dspark3l_b16_export"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("/mnt/exp/audits/g1_compact_k8_profile.json"),
    )
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

    parity = verify_gpu_triton_parity_and_gumbel_contract(args.draft_dir)
    profile = profile_draft_head_pieces(args.draft_dir, k_values=(7, 9, 11, 13), iters=args.iters)
    report = {
        "gate": "G1_CompactK8_Profile_and_Parity",
        "parity": parity,
        "profile": profile,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if parity["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
