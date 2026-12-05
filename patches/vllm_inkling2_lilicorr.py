# SPDX-License-Identifier: Apache-2.0
"""vLLM 0.34.1+ LiLiCorr Speculative Decoding Integration for thinkingmachines/Inkling-2-Mini.

Implements exact serving-side parity with NVIDIA ModelOpt's ``LiLiCorrModule`` /
``LiLiCorrHead`` (``modelopt/torch/speculative/plugins/modeling_lilicorr.py``) and
``HFLiLiCorrModel`` greedy left-to-right path commitment, integrated into vLLM's
``DFlashSpeculator`` + ``DFlashCudaGraphManager`` so Run C runs under the exact
same ``FULL_AND_PIECEWISE`` CUDA graph mode as Run A (AR) and Run B (DSpark).

Key invariants enforced:
1. Native Inkling-2-Mini looped hidden-state tap extraction at visits ``[5, 23, 41, 48]``
   via ``Inkling2LoopForConditionalGeneration.set_aux_hidden_state_layers``.
2. Strict FP32 soft-cap-before-mask (``30.0 * tanh(x / 30.0)`` then mask ``>= 200058``
   to ``-inf``) on frozen target ``lm_head`` outputs so padded token IDs are never proposed.
3. Exact 2-layer bidirectional candidate-lattice reranker (``LiLiCorrHead``) with
   L2-normalized cosine start/pair factors scaled by fixed ``logit_scale`` (8.0).
4. Supports arbitrary ``num_speculative_tokens`` k in ``{3, 5, 7}`` within ``block_size=8``
   and both greedy (``T=0.0``) and probabilistic (``T=1.0``) lossless verification.
5. Core PyTorch modules (``LiLiCorrHead``, ``StandaloneInkling2LiLiCorrDraft``,
   ``rerank_draft_tokens``) have zero vLLM import requirement so Gate G5.1
   ``src/offline_verify.py`` and CPU unit tests can verify exact numerical parity.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Inkling-2-Mini & LiLiCorr Constants
# ---------------------------------------------------------------------------

INKLING2_HIDDEN_SIZE = 2304
INKLING2_VOCAB_SIZE = 201024
INKLING2_UNPADDED_VOCAB_SIZE = 200058
INKLING2_LOGIT_SOFT_CAP = 30.0
INKLING2_TAP_VISITS = (5, 23, 41, 48)
INKLING2_MASK_TOKEN_ID = 200007
INKLING2_BLOCK_SIZE = 8

# Per-candidate input features in exact ModelOpt order:
#   [log_probs, probs, logprob_gap, rank_frac, is_top1]
_NUM_CANDIDATE_FEATURES = 5


# ---------------------------------------------------------------------------
# Strict FP32 Soft-Cap-Before-Mask Numerics Contract
# ---------------------------------------------------------------------------


def _use_fast_serving() -> bool:
    """Return True unless explicitly disabled via ``LILICORR_FAST_SERVING=0``."""
    return os.environ.get("LILICORR_FAST_SERVING", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return float(default)
    return float(raw.strip())


def get_stoch_serving_config() -> dict[str, Any]:
    """Return opt-in lossless stochastic (``T > 0``) serving calibration controls.

    All defaults preserve bit-for-bit baseline behavior. None of these controls
    alter greedy (``T <= 0``) decoding.
    """
    return {
        "full_vocab_p0": _env_flag("LILICORR_FULL_VOCAB_P0", False),
        "p0_scale": _env_float("LILICORR_STOCH_P0_SCALE", 1.0),
        "start_scale": _env_float("LILICORR_STOCH_START_SCALE", 1.0),
        "pair_scale": _env_float("LILICORR_STOCH_PAIR_SCALE", 1.0),
        "backbone_blend": _env_float("LILICORR_STOCH_BACKBONE_BLEND", 0.0),
    }


def apply_stochastic_factor_calibration(
    *,
    log_start: torch.Tensor,
    log_pair: torch.Tensor,
    cand_log_probs: torch.Tensor,
    idx_map: torch.Tensor,
    temperature: torch.Tensor,
    start_scale: float = 1.0,
    pair_scale: float = 1.0,
    backbone_blend: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply lossless ``T > 0`` logit-scale & backbone-logprob calibration.

    Only requests with ``temperature > 0`` are scaled/blended; greedy (``T <= 0``)
    rows are returned bit-for-bit unchanged. Because both Gumbel sampling and
    ``draft_logits_values`` consume the calibrated factors, Leviathan et al.
    rejection sampling remains 100% lossless.
    """
    if start_scale == 1.0 and pair_scale == 1.0 and backbone_blend == 0.0:
        return log_start, log_pair

    req_idx0 = idx_map[:, 0]
    safe_req0 = req_idx0.clamp_min(0)
    req_temp = torch.where(
        req_idx0 >= 0,
        temperature[safe_req0].float(),
        torch.zeros_like(safe_req0, dtype=torch.float32),
    )
    is_stoch = req_temp > 0.0

    ls_f = log_start.float()
    lp_f = log_pair.float()
    clp_f = cand_log_probs.float()

    cal_start = ls_f * float(start_scale)
    if backbone_blend != 0.0:
        cal_start = cal_start + float(backbone_blend) * clp_f[:, 0, :]
    eff_start = torch.where(is_stoch.unsqueeze(-1), cal_start, ls_f)

    if lp_f.shape[1] > 0:
        cal_pair = lp_f * float(pair_scale)
        if backbone_blend != 0.0:
            # clp_f[:, 1:, :] has shape [B, n_spec - 1, K]; broadcast over prev_k dim
            cal_pair = cal_pair + float(backbone_blend) * clp_f[:, 1:, None, :]
        eff_pair = torch.where(is_stoch.view(-1, 1, 1, 1), cal_pair, lp_f)
    else:
        eff_pair = lp_f

    return eff_start, eff_pair


def apply_softcap_and_vocab_mask(
    logits: torch.Tensor,
    soft_cap: float = INKLING2_LOGIT_SOFT_CAP,
    unpadded_vocab_size: int = INKLING2_UNPADDED_VOCAB_SIZE,
) -> torch.Tensor:
    """Apply Inkling-2-Mini's mandatory FP32 soft-cap-before-mask contract.

    1. Cast to FP32.
    2. Apply ``soft_cap * tanh(x / soft_cap)``.
    3. Mask padded indices ``[..., unpadded_vocab_size:]`` to ``-inf`` *after*
       soft-capping (avoiding ``30 * tanh(-inf) = -30`` probability leakage).
    """
    x = logits.float()
    if soft_cap is not None and soft_cap > 0.0:
        x = soft_cap * torch.tanh(x / soft_cap)
    vocab_dim = x.shape[-1]
    if unpadded_vocab_size < vocab_dim:
        pad_mask = torch.arange(vocab_dim, device=x.device) >= unpadded_vocab_size
        x = x.masked_fill(pad_mask, float("-inf"))
    return x


try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU / non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _fused_softcap_chunk_topk_lse_kernel(
        raw_ptr,
        raw_row_stride,
        out_vals_ptr,
        out_ids_ptr,
        out_max_ptr,
        out_sumexp_ptr,
        valid_vocab,
        soft_cap,
        num_chunks,
        CHUNK_SIZE: tl.constexpr,
        TOPK: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
    ):
        """Fused single-pass BF16/FP32 -> FP32 softcap + chunk top-K + chunk LSE.

        Reads each valid vocab logit exactly once with zero full-vocab FP32
        intermediate allocation and never reads padded indices >= valid_vocab.
        """
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        chunk_start = chunk * CHUNK_SIZE
        local_offs = tl.arange(0, CHUNK_SIZE)
        vocab_offs = chunk_start + local_offs
        in_bounds = vocab_offs < valid_vocab

        raw = tl.load(
            raw_ptr + row * raw_row_stride + vocab_offs,
            mask=in_bounds,
            other=0.0,
        ).to(tl.float32)

        if HAS_SOFTCAP:
            y = raw / soft_cap
            # Overflow-free exact tanh(y) across all finite FP32 values:
            #   y >= 0: (1 - exp(-2y)) / (1 + exp(-2y))
            #   y <  0: (exp(2y) - 1)  / (exp(2y) + 1)
            abs_y = tl.abs(y)
            e = tl.exp(-2.0 * abs_y)
            t = (1.0 - e) / (1.0 + e)
            capped = tl.where(y >= 0.0, t, -t) * soft_cap
        else:
            capped = raw

        vals = tl.where(in_bounds, capped, float("-inf"))
        chunk_max = tl.max(vals, axis=0)
        # Guard against an all-masked chunk (impossible for valid_vocab > 0, safe anyway)
        safe_max = tl.where(chunk_max == float("-inf"), 0.0, chunk_max)
        chunk_sumexp = tl.sum(
            tl.where(in_bounds, tl.exp(vals - safe_max), 0.0),
            axis=0,
        )
        stat_off = row * num_chunks + chunk
        tl.store(out_max_ptr + stat_off, chunk_max)
        tl.store(out_sumexp_ptr + stat_off, chunk_sumexp)

        work = vals
        base_out = (row * num_chunks + chunk) * TOPK
        for r in tl.static_range(TOPK):
            best_val = tl.max(work, axis=0)
            best_local = tl.argmax(work, axis=0)
            tl.store(out_vals_ptr + base_out + r, best_val)
            tl.store(out_ids_ptr + base_out + r, chunk_start + best_local)
            work = tl.where(local_offs == best_local, float("-inf"), work)

    @triton.jit
    def _full_vocab_p0_gumbel_and_write_kernel(
        raw_p0_ptr,
        raw_p0_stride_row,
        idx_map_ptr,
        sample_pos_ptr,
        temperature_ptr,
        seeds_ptr,
        row_mapping_ptr,
        draft_logits_ptr,
        draft_logits_stride_row,
        out_chunk_score_ptr,
        out_chunk_id_ptr,
        vocab_size,
        unpadded_vocab_size,
        soft_cap,
        p0_scale,
        num_chunks,
        n_spec,
        HAS_ROW_MAPPING: tl.constexpr,
        WRITE_LOGITS_CACHE: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
    ):
        """Single-pass full-vocab FP32 softcap + Philox Gumbel-max + slot-0 cache write.

        For ``T > 0`` rows, writes exact soft-capped full-vocab logits (scaled by
        ``p0_scale``, masked to ``-inf`` at ``>= unpadded_vocab_size``) into
        ``draft_logits_values[cache_row, 0, :]`` and computes chunk-local max
        Gumbel score/id over ``[0, unpadded_vocab_size)``. For ``T <= 0`` rows,
        clears ``draft_logits_values[cache_row, 0, :]`` to ``-inf`` so subsequent
        sparse greedy writes at slot 0 have zero stale entries.
        """
        b = tl.program_id(0)
        chunk = tl.program_id(1)
        chunk_start = chunk * CHUNK_SIZE
        local_offs = tl.arange(0, CHUNK_SIZE)
        vocab_offs = chunk_start + local_offs
        in_vocab = vocab_offs < vocab_size
        in_unpadded = vocab_offs < unpadded_vocab_size

        req_idx0 = tl.load(idx_map_ptr + b * n_spec).to(tl.int64)
        valid_req0 = req_idx0 >= 0
        safe_req0 = tl.where(valid_req0, req_idx0, 0)
        temp = tl.where(
            valid_req0,
            tl.load(temperature_ptr + safe_req0).to(tl.float32),
            0.0,
        )
        seed = tl.where(
            valid_req0,
            tl.load(seeds_ptr + safe_req0).to(tl.int64),
            0,
        )
        pos0 = tl.load(sample_pos_ptr + b * n_spec).to(tl.int64) - 1

        raw = tl.load(
            raw_p0_ptr + b * raw_p0_stride_row + vocab_offs,
            mask=in_unpadded,
            other=0.0,
        ).to(tl.float32)

        if HAS_SOFTCAP:
            y = raw / soft_cap
            abs_y = tl.abs(y)
            e = tl.exp(-2.0 * abs_y)
            t = (1.0 - e) / (1.0 + e)
            capped = tl.where(y >= 0.0, t, -t) * soft_cap
        else:
            capped = raw

        scaled = capped * p0_scale
        valid_logits = tl.where(in_unpadded, scaled, float("-inf"))

        if WRITE_LOGITS_CACHE:
            if req_idx0 >= 0:
                if HAS_ROW_MAPPING:
                    cache_row = tl.load(row_mapping_ptr + req_idx0).to(tl.int64)
                else:
                    cache_row = req_idx0
                if cache_row >= 0:
                    out_dtype = draft_logits_ptr.dtype.element_ty
                    row_base = cache_row * draft_logits_stride_row
                    to_store = tl.where(temp > 0.0, valid_logits, float("-inf")).to(
                        out_dtype
                    )
                    tl.store(
                        draft_logits_ptr + row_base + vocab_offs,
                        to_store,
                        mask=in_vocab,
                    )

        safe_temp = tl.where(temp > 0.0, temp, 1.0)
        mixed = (
            seed
            ^ (pos0 * 0x9E3779B9)
            ^ (chunk.to(tl.int64) * 0x517CC1B7)
            ^ ((pos0 >> 32) * 0x85EBCA6B)
        )
        u = tl.rand(mixed.to(tl.uint32), local_offs.to(tl.int32)).to(tl.float32)
        u = tl.minimum(tl.maximum(u, 1.0e-7), 1.0 - 1.0e-7)
        gumbel = -tl.log(-tl.log(u))
        scores = tl.where(in_unpadded, valid_logits / safe_temp + gumbel, float("-inf"))

        best_score = tl.max(scores, axis=0)
        best_local = tl.argmax(scores, axis=0)
        stat_off = b * num_chunks + chunk
        tl.store(out_chunk_score_ptr + stat_off, best_score)
        tl.store(out_chunk_id_ptr + stat_off, (chunk_start + best_local).to(tl.int64))

    @triton.jit
    def _compact_lilicorr_chain_sample_and_write_kernel(
        log_start_ptr,
        log_pair_ptr,
        cand_ids_ptr,
        cand_lp_ptr,
        precomputed_p0_tok_ptr,
        idx_map_ptr,
        sample_pos_ptr,
        temperature_ptr,
        seeds_ptr,
        row_mapping_ptr,
        draft_tokens_ptr,
        draft_logits_ptr,
        draft_logits_stride_row,
        draft_logits_stride_step,
        prev_cand_ids_ptr,
        vocab_size,
        unpadded_vocab_size,
        HAS_ROW_MAPPING: tl.constexpr,
        WRITE_LOGITS_CACHE: tl.constexpr,
        HAS_PRECOMPUTED_P0: tl.constexpr,
        N_SPEC: tl.constexpr,
        TOPK: tl.constexpr,
    ):
        """Fused compact K=8 sequential LiLiCorr chain sampler + sparse cache update.

        Runs all ``N_SPEC`` sequential steps inside registers over ``[TOPK]``
        candidates (exact greedy when ``T <= 0``, exact Philox Gumbel-max when
        ``T > 0``) and updates ``draft_logits_values[cache_row, s, :]`` by
        clearing only the previous step's ``TOPK`` indices to ``-inf`` and
        scattering the new ``TOPK`` conditional log-potentials (zero 201K-vocab
        loops or temporary buffers). When ``HAS_PRECOMPUTED_P0`` is True and
        ``T > 0``, slot 0 emits ``precomputed_p0_tok`` (whose full-vocab logits
        were already written to ``draft_logits_values[cache_row, 0, :]``) and
        seamlessly hands off to ``log_pair`` on top-K hit or ``cand_lp`` on miss.
        """
        b = tl.program_id(0)
        offs_k = tl.arange(0, TOPK)

        # Load request index for slot 0 to fetch per-request temperature & seed.
        req_idx0 = tl.load(idx_map_ptr + b * N_SPEC).to(tl.int64)
        valid_req0 = req_idx0 >= 0
        safe_req0 = tl.where(valid_req0, req_idx0, 0)
        temp = tl.where(
            valid_req0,
            tl.load(temperature_ptr + safe_req0).to(tl.float32),
            0.0,
        )
        seed = tl.where(
            valid_req0,
            tl.load(seeds_ptr + safe_req0).to(tl.int64),
            0,
        )

        node = tl.load(log_start_ptr + b * TOPK + offs_k).to(tl.float32)

        for s in tl.static_range(N_SPEC):
            slot_idx = b * N_SPEC + s
            req_idx = tl.load(idx_map_ptr + slot_idx).to(tl.int64)
            pos_s = tl.load(sample_pos_ptr + slot_idx).to(tl.int64) - 1
            cids = tl.load(cand_ids_ptr + slot_idx * TOPK + offs_k).to(tl.int64)

            if HAS_PRECOMPUTED_P0 and s == 0:
                if temp > 0.0:
                    tok0 = tl.load(precomputed_p0_tok_ptr + b).to(tl.int64)
                    tl.store(draft_tokens_ptr + slot_idx, tok0)
                    if N_SPEC > 1:
                        eq_mask = (cids == tok0).to(tl.int32)
                        hit_p0 = tl.sum(eq_mask, axis=0) > 0
                        picked_k0 = tl.argmax(eq_mask, axis=0).to(tl.int64)
                        pair_base = ((b * (N_SPEC - 1) + 0) * TOPK + picked_k0) * TOPK
                        pair_node = tl.load(log_pair_ptr + pair_base + offs_k).to(
                            tl.float32
                        )
                        fb_node = tl.load(
                            cand_lp_ptr + (b * N_SPEC + 1) * TOPK + offs_k
                        ).to(tl.float32)
                        node = tl.where(hit_p0, pair_node, fb_node)
                else:
                    picked_k = tl.argmax(node, axis=0).to(tl.int64)
                    sampled_tok = tl.load(cand_ids_ptr + slot_idx * TOPK + picked_k).to(
                        tl.int64
                    )
                    tl.store(draft_tokens_ptr + slot_idx, sampled_tok)
                    if WRITE_LOGITS_CACHE:
                        if req_idx >= 0:
                            if HAS_ROW_MAPPING:
                                cache_row = tl.load(row_mapping_ptr + req_idx).to(
                                    tl.int64
                                )
                            else:
                                cache_row = req_idx
                            if cache_row >= 0:
                                row_step_base = (
                                    cache_row * draft_logits_stride_row
                                    + s * draft_logits_stride_step
                                )
                                prev_base = (cache_row * N_SPEC + s) * TOPK
                                out_dtype = draft_logits_ptr.dtype.element_ty
                                new_valid = (cids >= 0) & (cids < unpadded_vocab_size)
                                tl.store(
                                    draft_logits_ptr + row_step_base + cids,
                                    node.to(out_dtype),
                                    mask=new_valid,
                                )
                                tl.store(prev_cand_ids_ptr + prev_base + offs_k, cids)
                    if N_SPEC > 1:
                        pair_base = ((b * (N_SPEC - 1) + 0) * TOPK + picked_k) * TOPK
                        node = tl.load(log_pair_ptr + pair_base + offs_k).to(tl.float32)
            else:
                if temp > 0.0:
                    # Deterministic per-(seed, pos, slot) Philox uniform in (0, 1) -> Gumbel(0, 1)
                    mixed = (
                        seed
                        ^ (pos_s * 0x9E3779B9)
                        ^ (s * 0x517CC1B7)
                        ^ ((pos_s >> 32) * 0x85EBCA6B)
                    )
                    u = tl.rand(mixed.to(tl.uint32), offs_k.to(tl.int32)).to(tl.float32)
                    u = tl.minimum(tl.maximum(u, 1.0e-7), 1.0 - 1.0e-7)
                    gumbel = -tl.log(-tl.log(u))
                    score = node / temp + gumbel
                else:
                    score = node

                picked_k = tl.argmax(score, axis=0).to(tl.int64)
                sampled_tok = tl.load(cand_ids_ptr + slot_idx * TOPK + picked_k).to(
                    tl.int64
                )
                tl.store(draft_tokens_ptr + slot_idx, sampled_tok)

                if WRITE_LOGITS_CACHE:
                    if req_idx >= 0:
                        if HAS_ROW_MAPPING:
                            cache_row = tl.load(row_mapping_ptr + req_idx).to(tl.int64)
                        else:
                            cache_row = req_idx
                        if cache_row >= 0:
                            row_step_base = (
                                cache_row * draft_logits_stride_row
                                + s * draft_logits_stride_step
                            )
                            prev_base = (cache_row * N_SPEC + s) * TOPK
                            old_ids = tl.load(
                                prev_cand_ids_ptr + prev_base + offs_k
                            ).to(tl.int64)
                            old_valid = (old_ids >= 0) & (old_ids < vocab_size)
                            out_dtype = draft_logits_ptr.dtype.element_ty
                            tl.store(
                                draft_logits_ptr + row_step_base + old_ids,
                                tl.full([TOPK], float("-inf"), dtype=tl.float32).to(
                                    out_dtype
                                ),
                                mask=old_valid,
                            )
                            tl.debug_barrier()
                            new_valid = (cids >= 0) & (cids < unpadded_vocab_size)
                            tl.store(
                                draft_logits_ptr + row_step_base + cids,
                                node.to(out_dtype),
                                mask=new_valid,
                            )
                            tl.store(prev_cand_ids_ptr + prev_base + offs_k, cids)

                if s + 1 < N_SPEC:
                    pair_base = ((b * (N_SPEC - 1) + s) * TOPK + picked_k) * TOPK
                    node = tl.load(log_pair_ptr + pair_base + offs_k).to(tl.float32)


def extract_softcapped_topk_logprobs(
    draft_logits: torch.Tensor,
    *,
    soft_cap: float = INKLING2_LOGIT_SOFT_CAP,
    unpadded_vocab_size: int = INKLING2_UNPADDED_VOCAB_SIZE,
    topk: int = 8,
    use_fast: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract top-K ``(candidate_log_probs, candidate_ids)`` under exact FP32 softcap.

    Enforces Inkling-2-Mini's soft-cap-before-mask contract while avoiding
    redundant full-vocab FP32 intermediates. Uses a single-pass split-V Triton
    kernel on CUDA when available (zero ``[B, slots, V]`` FP32 allocation).
    """
    if use_fast is None:
        use_fast = _use_fast_serving()

    bsz, n_slots, vocab_dim = draft_logits.shape
    valid_vocab = min(vocab_dim, unpadded_vocab_size)
    k_cand = int(topk)
    has_softcap = soft_cap is not None and soft_cap > 0.0

    if (
        use_fast
        and _HAS_TRITON
        and draft_logits.is_cuda
        and k_cand <= 16
        and valid_vocab >= k_cand
    ):
        flat = draft_logits.reshape(bsz * n_slots, vocab_dim)
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        num_rows = flat.shape[0]
        chunk_size = 1024
        num_chunks = (valid_vocab + chunk_size - 1) // chunk_size

        chunk_vals = torch.empty(
            (num_rows, num_chunks, k_cand), dtype=torch.float32, device=flat.device
        )
        chunk_ids = torch.empty(
            (num_rows, num_chunks, k_cand), dtype=torch.int64, device=flat.device
        )
        chunk_max = torch.empty(
            (num_rows, num_chunks), dtype=torch.float32, device=flat.device
        )
        chunk_sumexp = torch.empty(
            (num_rows, num_chunks), dtype=torch.float32, device=flat.device
        )
        _fused_softcap_chunk_topk_lse_kernel[(num_rows, num_chunks)](
            flat,
            flat.stride(0),
            chunk_vals,
            chunk_ids,
            chunk_max,
            chunk_sumexp,
            valid_vocab,
            float(soft_cap) if has_softcap else 1.0,
            num_chunks,
            CHUNK_SIZE=chunk_size,
            TOPK=k_cand,
            HAS_SOFTCAP=has_softcap,
            num_warps=4,
        )
        cand_vals_flat = chunk_vals.view(bsz, n_slots, num_chunks * k_cand)
        cand_ids_flat = chunk_ids.view(bsz, n_slots, num_chunks * k_cand)
        candidate_logits, meta_idx = torch.topk(cand_vals_flat, k=k_cand, dim=-1)
        candidate_ids = torch.gather(cand_ids_flat, -1, meta_idx)

        cmax = chunk_max.view(bsz, n_slots, num_chunks)
        csum = chunk_sumexp.view(bsz, n_slots, num_chunks)
        global_max = cmax.max(dim=-1, keepdim=True).values
        log_denom = global_max + torch.log(
            (csum * torch.exp(cmax - global_max)).sum(dim=-1, keepdim=True)
        )
        candidate_log_probs = candidate_logits - log_denom
        return candidate_log_probs, candidate_ids

    # Single-allocation in-place FP32 path (CPU / fallback): slices valid_vocab
    # first so padded columns are never touched.
    valid_logits = draft_logits[..., :valid_vocab].to(dtype=torch.float32, copy=True)
    if has_softcap:
        valid_logits.div_(float(soft_cap)).tanh_().mul_(float(soft_cap))
    candidate_logits, candidate_ids = torch.topk(valid_logits, k=k_cand, dim=-1)
    log_denom = torch.logsumexp(valid_logits, dim=-1, keepdim=True)
    candidate_log_probs = candidate_logits - log_denom
    return candidate_log_probs, candidate_ids


def sample_full_vocab_p0_and_write_draft_logits(
    *,
    raw_logits_p0: torch.Tensor,
    idx_map: torch.Tensor,
    sample_pos: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    draft_logits_values: torch.Tensor | None = None,
    draft_logits_row_mapping: torch.Tensor | None = None,
    soft_cap: float = INKLING2_LOGIT_SOFT_CAP,
    unpadded_vocab_size: int = INKLING2_UNPADDED_VOCAB_SIZE,
    p0_scale: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Lossless full-vocab ``p0`` sampler + slot-0 ``draft_logits_values`` writer.

    For ``T > 0`` rows, applies exact FP32 soft-cap-before-mask to
    ``raw_logits_p0 [B, V]`` (scaled by ``p0_scale``), writes the full row to
    ``draft_logits_values[cache_row, 0, :]``, and returns sampled ``p0_tok [B]``
    drawn via exact Gumbel-max over ``[0, unpadded_vocab_size)``.
    For ``T <= 0`` rows, clears ``draft_logits_values[cache_row, 0, :]`` to
    ``-inf`` so subsequent greedy sparse writes leave zero stale entries.
    """
    bsz, raw_vocab_dim = raw_logits_p0.shape
    n_spec = int(idx_map.shape[1])
    write_cache = draft_logits_values is not None
    vocab_size = int(draft_logits_values.shape[-1]) if write_cache else int(raw_vocab_dim)
    valid_vocab = min(int(raw_vocab_dim), int(unpadded_vocab_size), vocab_size)
    has_softcap = soft_cap is not None and soft_cap > 0.0

    if _HAS_TRITON and raw_logits_p0.is_cuda and generator is None:
        raw_p0 = raw_logits_p0.contiguous()
        imap = idx_map.contiguous()
        spos = sample_pos.contiguous()
        temp = temperature.contiguous()
        sds = seeds.contiguous()
        has_rmap = draft_logits_row_mapping is not None
        rmap_arg = draft_logits_row_mapping.contiguous() if has_rmap else imap
        dl_arg = draft_logits_values if write_cache else raw_p0
        dl_s0 = draft_logits_values.stride(0) if write_cache else 0

        chunk_size = 1024
        num_chunks = (vocab_size + chunk_size - 1) // chunk_size
        chunk_scores = torch.empty((bsz, num_chunks), dtype=torch.float32, device=raw_p0.device)
        chunk_ids = torch.empty((bsz, num_chunks), dtype=torch.int64, device=raw_p0.device)

        _full_vocab_p0_gumbel_and_write_kernel[(bsz, num_chunks)](
            raw_p0,
            raw_p0.stride(0),
            imap,
            spos,
            temp,
            sds,
            rmap_arg,
            dl_arg,
            dl_s0,
            chunk_scores,
            chunk_ids,
            vocab_size,
            valid_vocab,
            float(soft_cap) if has_softcap else 1.0,
            float(p0_scale),
            num_chunks,
            n_spec,
            HAS_ROW_MAPPING=has_rmap,
            WRITE_LOGITS_CACHE=write_cache,
            HAS_SOFTCAP=has_softcap,
            CHUNK_SIZE=chunk_size,
            num_warps=4,
        )
        best_chunk = chunk_scores.argmax(dim=-1, keepdim=True)
        return chunk_ids.gather(-1, best_chunk).squeeze(-1)

    # Pure-PyTorch fallback (CPU unit tests / non-Triton environments)
    req_idx0 = idx_map[:, 0]
    safe_req0 = req_idx0.clamp_min(0)
    req_temp = torch.where(
        req_idx0 >= 0,
        temperature[safe_req0].float(),
        torch.zeros_like(safe_req0, dtype=torch.float32),
    )
    is_stoch = req_temp > 0.0
    safe_temp = torch.where(is_stoch, req_temp, torch.ones_like(req_temp)).unsqueeze(-1)

    p0_logits = apply_softcap_and_vocab_mask(
        raw_logits_p0,
        soft_cap=soft_cap,
        unpadded_vocab_size=valid_vocab,
    )
    if p0_scale != 1.0:
        p0_logits = torch.where(
            torch.isfinite(p0_logits), p0_logits * float(p0_scale), p0_logits
        )

    valid_slice = p0_logits[:, :valid_vocab]
    u = torch.empty_like(valid_slice).uniform_(1.0e-7, 1.0 - 1.0e-7, generator=generator)
    gumbel = -torch.log(-torch.log(u))
    p0_tok = (valid_slice / safe_temp + gumbel).argmax(dim=-1)

    if write_cache:
        logits_dtype = draft_logits_values.dtype
        for b in range(bsz):
            r_idx = int(idx_map[b, 0].item())
            if r_idx < 0:
                continue
            c_row = (
                int(draft_logits_row_mapping[r_idx].item())
                if draft_logits_row_mapping is not None
                else r_idx
            )
            if c_row < 0:
                continue
            draft_logits_values[c_row, 0].fill_(float("-inf"))
            if bool(is_stoch[b].item()):
                copy_v = min(vocab_size, p0_logits.shape[-1])
                draft_logits_values[c_row, 0, :copy_v] = p0_logits[b, :copy_v].to(
                    dtype=logits_dtype
                )
    return p0_tok


def compact_sample_and_write_draft_logits_torch(
    *,
    log_start: torch.Tensor,
    log_pair: torch.Tensor,
    cand_ids: torch.Tensor,
    idx_map: torch.Tensor,
    temperature: torch.Tensor,
    draft_tokens_out: torch.Tensor,
    draft_logits_values: torch.Tensor | None = None,
    draft_logits_row_mapping: torch.Tensor | None = None,
    prev_cand_ids: torch.Tensor | None = None,
    unpadded_vocab_size: int = INKLING2_UNPADDED_VOCAB_SIZE,
    generator: torch.Generator | None = None,
    precomputed_p0_tok: torch.Tensor | None = None,
    cand_log_probs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure-PyTorch compact ``K``-candidate chain sampler + sparse cache update.

    Samples sequentially inside ``[num_reqs, K]`` (greedy when ``T <= 0``,
    exact Gumbel-max when ``T > 0``) and updates ``draft_logits_values`` in-place
    by clearing only ``prev_cand_ids`` to ``-inf`` and scattering the new ``K``
    conditional log-potentials. Returns ``node_potentials [num_reqs, n_spec, K]``.
    """
    bsz, n_spec, k_cand = cand_ids.shape
    req_idx0 = idx_map[:, 0]
    safe_req0 = req_idx0.clamp_min(0)
    req_temp = torch.where(
        req_idx0 >= 0,
        temperature[safe_req0].float(),
        torch.zeros_like(safe_req0, dtype=torch.float32),
    )
    is_stoch = req_temp > 0.0
    safe_temp = torch.where(is_stoch, req_temp, torch.ones_like(req_temp)).unsqueeze(-1)
    use_pre_p0 = precomputed_p0_tok is not None and cand_log_probs is not None

    node = log_start.float()
    pot_list: list[torch.Tensor] = []
    for s in range(n_spec):
        pot_list.append(node)
        if use_pre_p0 and s == 0:
            # Greedy rows still sample from log_start; stochastic rows use precomputed_p0_tok
            greedy_k = node.argmax(dim=-1)
            greedy_tok = torch.gather(cand_ids[:, 0, :], 1, greedy_k.unsqueeze(-1)).squeeze(-1)
            tok0 = precomputed_p0_tok[:bsz].to(dtype=torch.int64)
            sampled_tok = torch.where(is_stoch, tok0, greedy_tok)
            draft_tokens_out[:bsz, 0] = sampled_tok
            if n_spec > 1:
                eq_mask = cand_ids[:, 0, :] == tok0.unsqueeze(-1)
                hit_p0 = eq_mask.any(dim=-1)
                matched_k = eq_mask.to(dtype=torch.int64).argmax(dim=-1)
                eff_k0 = torch.where(is_stoch, matched_k, greedy_k)
                pair_next = torch.gather(
                    log_pair[:, 0, :, :],
                    1,
                    eff_k0.view(-1, 1, 1).expand(-1, 1, k_cand),
                ).squeeze(1)
                fb_next = cand_log_probs[:, 1, :].float()
                use_fb = is_stoch & (~hit_p0)
                node = torch.where(use_fb.unsqueeze(-1), fb_next, pair_next)
            continue

        u = torch.empty_like(node).uniform_(1.0e-7, 1.0 - 1.0e-7, generator=generator)
        gumbel = -torch.log(-torch.log(u))
        stoch_score = node / safe_temp + gumbel
        score = torch.where(is_stoch.unsqueeze(-1), stoch_score, node)
        picked_k = score.argmax(dim=-1)
        sampled_tok = torch.gather(cand_ids[:, s, :], 1, picked_k.unsqueeze(-1)).squeeze(-1)
        draft_tokens_out[:bsz, s] = sampled_tok
        if s + 1 < n_spec:
            node = torch.gather(
                log_pair[:, s, :, :],
                1,
                picked_k.view(-1, 1, 1).expand(-1, 1, k_cand),
            ).squeeze(1)

    node_potentials = torch.stack(pot_list, dim=1)  # [bsz, n_spec, K]

    if draft_logits_values is not None:
        vocab_size = draft_logits_values.shape[-1]
        logits_dtype = draft_logits_values.dtype
        neg_inf = torch.tensor(float("-inf"), dtype=logits_dtype, device=draft_logits_values.device)
        for b in range(bsz):
            stoch_b = bool(is_stoch[b].item())
            for s in range(n_spec):
                if use_pre_p0 and s == 0 and stoch_b:
                    # Slot 0 full-vocab logits were already written by sample_full_vocab_p0
                    continue
                r_idx = int(idx_map[b, s].item())
                if r_idx < 0:
                    continue
                c_row = (
                    int(draft_logits_row_mapping[r_idx].item())
                    if draft_logits_row_mapping is not None
                    else r_idx
                )
                if c_row < 0:
                    continue
                if prev_cand_ids is not None and not (use_pre_p0 and s == 0):
                    old_ids = prev_cand_ids[c_row, s]
                    old_valid = (old_ids >= 0) & (old_ids < vocab_size)
                    if bool(old_valid.any()):
                        draft_logits_values[c_row, s, old_ids[old_valid]] = neg_inf
                elif not (use_pre_p0 and s == 0):
                    draft_logits_values[c_row, s].fill_(float("-inf"))
                new_ids = cand_ids[b, s]
                new_valid = (new_ids >= 0) & (new_ids < unpadded_vocab_size)
                if bool(new_valid.any()):
                    draft_logits_values[c_row, s, new_ids[new_valid]] = node_potentials[
                        b, s, new_valid
                    ].to(dtype=logits_dtype)
                if prev_cand_ids is not None:
                    prev_cand_ids[c_row, s] = new_ids
    return node_potentials


def compact_sample_and_write_draft_logits(
    *,
    log_start: torch.Tensor,
    log_pair: torch.Tensor,
    cand_ids: torch.Tensor,
    idx_map: torch.Tensor,
    sample_pos: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    draft_tokens_out: torch.Tensor,
    draft_logits_values: torch.Tensor | None = None,
    draft_logits_row_mapping: torch.Tensor | None = None,
    prev_cand_ids: torch.Tensor | None = None,
    unpadded_vocab_size: int = INKLING2_UNPADDED_VOCAB_SIZE,
    precomputed_p0_tok: torch.Tensor | None = None,
    cand_log_probs: torch.Tensor | None = None,
) -> None:
    """CUDA-graph-safe compact K-candidate chain sampler + sparse draft_logits updater.

    On CUDA with Triton and power-of-2 ``K`` (``K == 8``), runs the entire
    ``n_spec``-step sequential sampling + sparse undo/write update of
    ``draft_logits_values`` in a SINGLE Triton kernel launch (zero 201K-vocab
    allocations or loops). Falls back to pure-PyTorch compact sampling on CPU.
    """
    bsz, n_spec, k_cand = cand_ids.shape
    is_pow2_k = k_cand > 0 and (k_cand & (k_cand - 1)) == 0
    has_pre_p0 = precomputed_p0_tok is not None and cand_log_probs is not None
    if (
        _HAS_TRITON
        and log_start.is_cuda
        and is_pow2_k
        and k_cand <= 16
        and (draft_logits_values is None or prev_cand_ids is not None)
    ):
        ls = log_start.contiguous()
        lp = log_pair.contiguous()
        cids = cand_ids.contiguous()
        clp_arg = cand_log_probs.contiguous() if has_pre_p0 else ls
        p0_arg = precomputed_p0_tok.contiguous() if has_pre_p0 else cids
        imap = idx_map.contiguous()
        spos = sample_pos.contiguous()
        temp = temperature.contiguous()
        sds = seeds.contiguous()
        dt_view = draft_tokens_out[:bsz]
        if not dt_view.is_contiguous():
            raise ValueError("draft_tokens_out[:bsz] must be contiguous")
        write_cache = draft_logits_values is not None
        has_rmap = draft_logits_row_mapping is not None
        rmap_arg = (
            draft_logits_row_mapping.contiguous() if has_rmap else imap
        )
        dl_arg = draft_logits_values if write_cache else ls
        dl_s0 = draft_logits_values.stride(0) if write_cache else 0
        dl_s1 = draft_logits_values.stride(1) if write_cache else 0
        vocab_size = draft_logits_values.shape[-1] if write_cache else unpadded_vocab_size
        pcids_arg = prev_cand_ids.contiguous() if (write_cache and prev_cand_ids is not None) else cids

        _compact_lilicorr_chain_sample_and_write_kernel[(bsz,)](
            ls,
            lp,
            cids,
            clp_arg,
            p0_arg,
            imap,
            spos,
            temp,
            sds,
            rmap_arg,
            dt_view,
            dl_arg,
            dl_s0,
            dl_s1,
            pcids_arg,
            vocab_size,
            unpadded_vocab_size,
            HAS_ROW_MAPPING=has_rmap,
            WRITE_LOGITS_CACHE=write_cache,
            HAS_PRECOMPUTED_P0=has_pre_p0,
            N_SPEC=n_spec,
            TOPK=k_cand,
            num_warps=1,
        )
        return

    compact_sample_and_write_draft_logits_torch(
        log_start=log_start,
        log_pair=log_pair,
        cand_ids=cand_ids,
        idx_map=idx_map,
        temperature=temperature,
        draft_tokens_out=draft_tokens_out,
        draft_logits_values=draft_logits_values,
        draft_logits_row_mapping=draft_logits_row_mapping,
        prev_cand_ids=prev_cand_ids,
        unpadded_vocab_size=unpadded_vocab_size,
        precomputed_p0_tok=precomputed_p0_tok,
        cand_log_probs=cand_log_probs,
    )


# ---------------------------------------------------------------------------
# Pure PyTorch RMSNorm & Exact ModelOpt LiLiCorrHead / LiLiCorrLayer
# ---------------------------------------------------------------------------


class LiLiCorrRMSNorm(nn.Module):
    """Exact Qwen3RMSNorm math (FP32 variance, single ``weight`` parameter)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x.to(input_dtype)


class LiLiCorrLayer(nn.Module):
    """One bidirectional attention layer over the ``slots x topk`` candidate lattice.

    Matches ``modelopt.torch.speculative.plugins.modeling_lilicorr.LiLiCorrLayer``
    line-for-line, including exact submodule names (``attn_norm``, ``attn``,
    ``mlp_norm``, ``mlp``).
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float,
        rms_norm_eps: float,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"LiLiCorr hidden_size={hidden_size} must be divisible by num_heads={num_heads}."
            )
        self.attn_norm = LiLiCorrRMSNorm(hidden_size, eps=rms_norm_eps)
        self.attn = nn.MultiheadAttention(
            hidden_size, num_heads, batch_first=True, dropout=0.0
        )
        self.mlp_norm = LiLiCorrRMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, int(hidden_size * mlp_ratio)),
            nn.SiLU(),
            nn.Linear(int(hidden_size * mlp_ratio), hidden_size),
        )

    def forward(
        self, hidden_states: torch.Tensor, attention_bias: torch.Tensor
    ) -> torch.Tensor:
        attn_input = self.attn_norm(hidden_states)
        if (
            not self.training
            and _use_fast_serving()
            and self.attn._qkv_same_embed_dim
            and self.attn.bias_k is None
            and self.attn.bias_v is None
            and not self.attn.add_zero_attn
        ):
            bsz, seq_len, hidden_size = attn_input.shape
            num_heads = self.attn.num_heads
            head_dim = hidden_size // num_heads
            qkv = F.linear(
                attn_input, self.attn.in_proj_weight, self.attn.in_proj_bias
            )
            q, k, v = qkv.view(bsz, seq_len, 3, num_heads, head_dim).unbind(dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            bias_4d = (
                attention_bias.view(bsz, num_heads, seq_len, seq_len)
                if attention_bias.ndim == 3
                else attention_bias
            )
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=bias_4d, dropout_p=0.0, is_causal=False
            )
            out = out.transpose(1, 2).contiguous().view(bsz, seq_len, hidden_size)
            attn_output = F.linear(
                out, self.attn.out_proj.weight, self.attn.out_proj.bias
            )
        else:
            attn_output, _ = self.attn(
                attn_input,
                attn_input,
                attn_input,
                attn_mask=attention_bias,
                need_weights=False,
            )
        hidden_states = hidden_states + attn_output
        return hidden_states + self.mlp(self.mlp_norm(hidden_states))


class LiLiCorrHead(nn.Module):
    """Anchor-conditioned candidate-lattice chain scorer.

    Matches ``modelopt.torch.speculative.plugins.modeling_lilicorr.LiLiCorrHead``
    line-for-line in parameter names, tensor shapes, and forward math, while also
    allowing serving any ``1 <= n_slots <= block_size - 1`` (supporting
    ``num_speculative_tokens`` k in ``{3, 5, 7}`` from a ``block_size=8`` checkpoint)
    and running cleanly inside CUDA graphs (zero host syncs).
    """

    def __init__(
        self,
        *,
        model_hidden_size: int = INKLING2_HIDDEN_SIZE,
        hidden_size: int = 1024,
        num_layers: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        block_size: int = INKLING2_BLOCK_SIZE,
        candidate_topk: int = 8,
        factor_dim: int = 1024,
        rms_norm_eps: float = 1e-6,
        vector_eps: float = 1.0e-4,
        logit_scale: float = 8.0,
    ) -> None:
        super().__init__()
        if block_size < 2:
            raise ValueError(f"LiLiCorr block_size must be >= 2, got {block_size}.")
        if candidate_topk < 1:
            raise ValueError(
                f"LiLiCorr candidate_topk must be >= 1, got {candidate_topk}."
            )
        if num_layers <= 0:
            raise ValueError(f"LiLiCorr num_layers must be positive, got {num_layers}.")
        if factor_dim <= 0:
            raise ValueError(f"LiLiCorr factor_dim must be positive, got {factor_dim}.")
        if not 0.0 < vector_eps < 0.5:
            raise ValueError(
                f"LiLiCorr vector_eps must be in (0, 0.5), got {vector_eps}."
            )
        if logit_scale <= 0.0:
            raise ValueError(
                f"LiLiCorr logit_scale must be positive, got {logit_scale}."
            )

        self.model_hidden_size = int(model_hidden_size)
        self.block_size = int(block_size)
        self.num_candidate_slots = self.block_size - 1
        self.candidate_topk = int(candidate_topk)
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.factor_dim = int(factor_dim)
        self.vector_eps = float(vector_eps)
        self.logit_scale = float(logit_scale)

        self.token_proj: nn.Module = (
            nn.Identity()
            if model_hidden_size == hidden_size
            else nn.Linear(model_hidden_size, hidden_size)
        )
        self.pass_hidden_proj = nn.Linear(model_hidden_size, hidden_size)
        self.feature_mlp = nn.Sequential(
            nn.LayerNorm(_NUM_CANDIDATE_FEATURES),
            nn.Linear(_NUM_CANDIDATE_FEATURES, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.slot_embedding = nn.Parameter(
            torch.zeros(1, 1, self.num_candidate_slots, 1, hidden_size)
        )
        self.rank_embedding = nn.Parameter(
            torch.zeros(1, 1, 1, self.candidate_topk, hidden_size)
        )
        self.relative_slot_bias = nn.Parameter(
            torch.zeros(num_heads, 2 * self.block_size - 1)
        )
        self.same_slot_bias = nn.Parameter(torch.zeros(num_heads))
        self.context_proj = nn.Linear(model_hidden_size, hidden_size)

        self.layers = nn.ModuleList(
            [
                LiLiCorrLayer(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    rms_norm_eps=rms_norm_eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_norm = LiLiCorrRMSNorm(hidden_size, eps=rms_norm_eps)
        self.anchor_norm = LiLiCorrRMSNorm(hidden_size, eps=rms_norm_eps)
        self.factor_input_proj = nn.Linear(hidden_size * 3, hidden_size)
        self.out_head = nn.Linear(hidden_size, factor_dim)
        self.in_head = nn.Linear(hidden_size, factor_dim)
        self.anchor_out_head = nn.Linear(hidden_size, factor_dim)
        self.reset_factor_heads()

        # Precomputed constant rank/top1 feature buffers (non-persistent so state_dict is unchanged).
        if self.candidate_topk == 1:
            rf = torch.zeros(1, 1, 1, 1, dtype=torch.float32)
        else:
            rf = (
                torch.arange(self.candidate_topk, dtype=torch.float32).view(
                    1, 1, 1, self.candidate_topk
                )
                / float(self.candidate_topk - 1)
            )
        t1 = torch.zeros(1, 1, 1, self.candidate_topk, dtype=torch.float32)
        t1[..., 0] = 1.0
        self.register_buffer("_rank_frac_buf", rf, persistent=False)
        self.register_buffer("_is_top1_buf", t1, persistent=False)
        self._attn_bias_cache: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}

    def reset_factor_heads(self) -> None:
        for head in (self.out_head, self.in_head, self.anchor_out_head):
            nn.init.normal_(head.weight, std=0.02)
            nn.init.zeros_(head.bias)

    @torch.no_grad()
    def prepare_inference_cache(
        self,
        *,
        n_slots: int,
        topk: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Precompute static attention-bias tensor for CUDA-graph inference."""
        k_val = int(topk or self.candidate_topk)
        dev = device or self.relative_slot_bias.device
        dt = dtype or self.relative_slot_bias.dtype
        self._attn_bias_cache.clear()
        bias_4d = self._compute_attention_bias_4d(
            device=dev, dtype=dt, n_slots=int(n_slots), topk=k_val
        )
        self._attn_bias_cache[(int(n_slots), k_val, str(dev), dt)] = bias_4d

    def compose_log_factors(
        self, *, start_scores: torch.Tensor, pair_scores: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scale cosine factors in ``[-1, 1]`` by fixed ``logit_scale`` in FP32."""
        return (
            self.logit_scale * start_scores.float(),
            self.logit_scale * pair_scores.float(),
        )

    def _compute_attention_bias_4d(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        n_slots: int,
        topk: int,
    ) -> torch.Tensor:
        slot_ids = torch.arange(n_slots, device=device, dtype=torch.long).repeat_interleave(
            topk
        )
        rel = (slot_ids.view(-1, 1) - slot_ids.view(1, -1)).clamp(
            min=-(self.block_size - 1), max=self.block_size - 1
        )
        bias = self.relative_slot_bias[:, rel + self.block_size - 1]
        same_slot = slot_ids.view(-1, 1) == slot_ids.view(1, -1)
        bias = bias + same_slot.unsqueeze(0).to(dtype=bias.dtype) * self.same_slot_bias.view(
            -1, 1, 1
        )
        return bias.to(device=device, dtype=dtype).unsqueeze(0).contiguous()

    def _attention_bias(
        self,
        batch_blocks: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        n_slots: int,
        topk: int,
    ) -> torch.Tensor:
        if not self.training and _use_fast_serving():
            key = (n_slots, topk, str(device), dtype)
            cached = self._attn_bias_cache.get(key)
            if cached is not None:
                return cached
            bias_4d = self._compute_attention_bias_4d(
                device=device, dtype=dtype, n_slots=n_slots, topk=topk
            )
            if not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
                self._attn_bias_cache[key] = bias_4d
            return bias_4d
        bias_4d = self._compute_attention_bias_4d(
            device=device, dtype=dtype, n_slots=n_slots, topk=topk
        )
        return (
            bias_4d.expand(batch_blocks, -1, -1, -1)
            .reshape(batch_blocks * self.num_heads, bias_4d.shape[-2], bias_4d.shape[-1])
        )

    def _project_anchor(
        self,
        *,
        anchor_hidden: torch.Tensor,
        anchor_valid: torch.Tensor | None,
        bsz: int,
        n_blocks: int,
    ) -> torch.Tensor:
        expected = (bsz, n_blocks, 1)
        if tuple(anchor_hidden.shape[:3]) != expected:
            raise ValueError(
                f"anchor_hidden must be {expected} + [dim], got {tuple(anchor_hidden.shape)}."
            )
        anchor_state = self.context_proj(
            anchor_hidden.reshape(bsz * n_blocks, anchor_hidden.shape[-1])
        )
        if anchor_valid is not None:
            valid = anchor_valid.reshape(bsz * n_blocks).to(
                device=anchor_state.device, dtype=anchor_state.dtype
            )
            anchor_state = anchor_state * valid.unsqueeze(-1)
        return anchor_state

    def forward(
        self,
        *,
        candidate_token_ids: torch.Tensor,
        candidate_log_probs: torch.Tensor,
        pass_hidden: torch.Tensor,
        embed_tokens: nn.Module,
        anchor_hidden: torch.Tensor,
        anchor_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score the candidate lattice, returning ``(start_scores, pair_scores)``."""
        if candidate_token_ids.ndim != 4:
            raise ValueError(
                "candidate_token_ids must be [batch, blocks, slots, k], got "
                f"{tuple(candidate_token_ids.shape)}."
            )
        bsz, n_blocks, n_slots, topk = candidate_token_ids.shape
        if not (1 <= n_slots <= self.num_candidate_slots) or not (
            1 <= topk <= self.candidate_topk
        ):
            raise ValueError(
                f"lattice slots={n_slots}, k={topk} incompatible with "
                f"max_slots={self.num_candidate_slots}, trained_k={self.candidate_topk}."
            )
        if candidate_log_probs.shape != candidate_token_ids.shape:
            raise ValueError(
                f"candidate_log_probs {tuple(candidate_log_probs.shape)} != "
                f"candidate_token_ids {tuple(candidate_token_ids.shape)}."
            )
        if pass_hidden.shape[:3] != (bsz, n_blocks, n_slots):
            raise ValueError(
                f"pass_hidden must be [batch, blocks, slots, dim], got {tuple(pass_hidden.shape)}."
            )

        token_states = self.token_proj(embed_tokens(candidate_token_ids).detach())
        pass_states = self.pass_hidden_proj(pass_hidden).unsqueeze(-2)

        log_probs = candidate_log_probs.float()
        probs = log_probs.exp()
        logprob_gap = log_probs - log_probs.max(dim=-1, keepdim=True).values
        if topk == self.candidate_topk:
            rank_frac = self._rank_frac_buf.to(
                device=log_probs.device, dtype=log_probs.dtype
            ).expand_as(log_probs)
            is_top1 = self._is_top1_buf.to(
                device=log_probs.device, dtype=log_probs.dtype
            ).expand_as(log_probs)
        else:
            if topk == 1:
                rank_frac = torch.zeros_like(log_probs)
            else:
                rank_frac = (
                    torch.arange(topk, device=log_probs.device, dtype=log_probs.dtype).view(
                        1, 1, 1, topk
                    )
                    / float(topk - 1)
                ).expand_as(log_probs)
            is_top1 = self._is_top1_buf[..., :topk].to(
                device=log_probs.device, dtype=log_probs.dtype
            ).expand_as(log_probs)
        features = torch.stack(
            [log_probs, probs, logprob_gap, rank_frac, is_top1], dim=-1
        )

        hidden_states = token_states + pass_states
        hidden_states = hidden_states + self.feature_mlp(
            features.to(dtype=token_states.dtype)
        )
        hidden_states = hidden_states + self.slot_embedding[:, :, :n_slots, :, :].to(
            device=token_states.device, dtype=token_states.dtype
        )
        hidden_states = hidden_states + self.rank_embedding[:, :, :, :topk, :].to(
            device=token_states.device, dtype=token_states.dtype
        )
        hidden_states = hidden_states.reshape(
            bsz * n_blocks, n_slots * topk, token_states.shape[-1]
        )

        anchor_state = self._project_anchor(
            anchor_hidden=anchor_hidden,
            anchor_valid=anchor_valid,
            bsz=bsz,
            n_blocks=n_blocks,
        )
        attention_bias = self._attention_bias(
            bsz * n_blocks,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
            n_slots=n_slots,
            topk=topk,
        )
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_bias=attention_bias)
        hidden_states = self.output_norm(hidden_states).reshape(
            bsz, n_blocks, n_slots, topk, -1
        )
        anchor_state = self.anchor_norm(anchor_state).reshape(bsz, n_blocks, -1)

        anchor_for_candidate = anchor_state[:, :, None, None, :].expand_as(hidden_states)
        factor_hidden = F.silu(
            self.factor_input_proj(
                torch.cat(
                    [
                        hidden_states,
                        anchor_for_candidate,
                        hidden_states * anchor_for_candidate,
                    ],
                    dim=-1,
                )
            )
        )
        out_vec = F.normalize(
            self.out_head(factor_hidden), dim=-1, eps=self.vector_eps
        )
        in_vec = F.normalize(
            self.in_head(factor_hidden), dim=-1, eps=self.vector_eps
        )
        anchor_out = F.normalize(
            self.anchor_out_head(anchor_state), dim=-1, eps=self.vector_eps
        )

        start_scores = torch.matmul(
            in_vec[:, :, 0, :, :], anchor_out.unsqueeze(-1)
        ).squeeze(-1)
        pair_scores = torch.matmul(
            out_vec[:, :, :-1, :, :], in_vec[:, :, 1:, :, :].transpose(-1, -2)
        )
        return start_scores, pair_scores


# ---------------------------------------------------------------------------
# Exact Greedy & Probabilistic Left-to-Right Path Commitment
# ---------------------------------------------------------------------------


def greedy_commit_lattice_path(
    *,
    log_start: torch.Tensor,
    log_pair: torch.Tensor,
    candidate_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact ModelOpt greedy left-to-right lattice decode.

    Matches ``HFLiLiCorrModel._lattice_metrics`` (``modelopt_hf_lilicorr.py``
    lines 551-560) line-for-line.

    Args:
        log_start: ``[B, K]`` FP32 log-potentials for slot 0.
        log_pair: ``[B, slots - 1, K, K]`` FP32 transition log-potentials.
        candidate_ids: ``[B, slots, K]`` LongTensor of candidate token IDs.

    Returns:
        ``(selected_ids [B, slots], selected_indices [B, slots], node_potentials [B, slots, K])``.
    """
    _, n_slots, topk = candidate_ids.shape
    current = log_start.argmax(dim=-1)  # [B]
    selected = [current]
    node_potentials = [log_start]
    for slot in range(1, n_slots):
        transition = torch.gather(
            log_pair[:, slot - 1, :, :],
            1,
            current.view(-1, 1, 1).expand(-1, 1, topk),
        ).squeeze(1)
        node_potentials.append(transition)
        current = transition.argmax(dim=-1)
        selected.append(current)
    selected_indices = torch.stack(selected, dim=-1)  # [B, slots]
    selected_ids = torch.gather(
        candidate_ids, 2, selected_indices.unsqueeze(-1)
    ).squeeze(-1)
    return selected_ids, selected_indices, torch.stack(node_potentials, dim=1)


def rerank_draft_tokens(
    *,
    lilicorr_head: LiLiCorrHead,
    draft_logits: torch.Tensor,
    pass_hidden: torch.Tensor,
    anchor_hidden: torch.Tensor,
    embed_tokens: nn.Module,
    soft_cap: float = INKLING2_LOGIT_SOFT_CAP,
    unpadded_vocab_size: int = INKLING2_UNPADDED_VOCAB_SIZE,
    topk: int | None = None,
    anchor_valid: torch.Tensor | None = None,
    temperature: float | torch.Tensor = 0.0,
    generator: torch.Generator | None = None,
    commit_path: bool = True,
    return_capped_logits: bool = False,
) -> dict[str, torch.Tensor]:
    """End-to-end LiLiCorr candidate extraction, lattice scoring, and path commitment.

    CUDA-graph safe when ``temperature`` is a float (or tensor) with greedy decode
    or ``commit_path=False``, and supports both ``T=0.0`` (exact greedy left-to-right)
    and ``T>0.0`` (stochastic sequential sampling over conditional lattice
    log-potentials, returning exact conditional draft logits for lossless
    Leviathan et al. rejection sampling).

    Args:
        lilicorr_head: Trained ``LiLiCorrHead`` module.
        draft_logits: Raw or pre-capped logits ``[B, slots, V]`` from target ``lm_head``.
        pass_hidden: Draft backbone hidden states ``[B, slots, H]``.
        anchor_hidden: Projected target anchor hidden state ``[B, H]`` or ``[B, 1, H]``.
        embed_tokens: Frozen target embedding table.
        soft_cap: Inkling-2-Mini logit soft-cap (``30.0``).
        unpadded_vocab_size: Unpadded vocab boundary (``200058``).
        topk: Candidate lattice width (defaults to ``lilicorr_head.candidate_topk``).
        anchor_valid: Optional ``[B, 1, 1]`` validity mask.
        temperature: ``0.0`` for greedy, ``> 0.0`` for stochastic sampling.
        generator: Optional ``torch.Generator`` for reproducible offline sampling.
        commit_path: If ``False``, skip sequential path commitment (used by the
            fused compact K=8 vLLM serving sampler).
        return_capped_logits: If ``True``, also materialize and return full-vocab
            ``capped_logits``.
    """
    bsz, n_slots, _ = draft_logits.shape
    k_cand = int(topk or lilicorr_head.candidate_topk)

    capped_logits: torch.Tensor | None = None
    if return_capped_logits or not _use_fast_serving():
        capped_logits = apply_softcap_and_vocab_mask(
            draft_logits,
            soft_cap=soft_cap,
            unpadded_vocab_size=unpadded_vocab_size,
        )
        valid_vocab = min(capped_logits.shape[-1], unpadded_vocab_size)
        valid_logits = capped_logits[..., :valid_vocab]
        candidate_logits, candidate_ids = torch.topk(valid_logits, k=k_cand, dim=-1)
        log_denom = torch.logsumexp(valid_logits, dim=-1, keepdim=True)
        candidate_log_probs = candidate_logits - log_denom
    else:
        candidate_log_probs, candidate_ids = extract_softcapped_topk_logprobs(
            draft_logits,
            soft_cap=soft_cap,
            unpadded_vocab_size=unpadded_vocab_size,
            topk=k_cand,
            use_fast=True,
        )

    if anchor_hidden.ndim == 2:
        anchor_4d = anchor_hidden[:, None, None, :]
    elif anchor_hidden.ndim == 3:
        anchor_4d = anchor_hidden[:, None, :, :]
    else:
        anchor_4d = anchor_hidden

    start_scores, pair_scores = lilicorr_head(
        candidate_token_ids=candidate_ids.unsqueeze(1),
        candidate_log_probs=candidate_log_probs.unsqueeze(1),
        pass_hidden=pass_hidden.unsqueeze(1),
        embed_tokens=embed_tokens,
        anchor_hidden=anchor_4d,
        anchor_valid=anchor_valid,
    )
    log_start, log_pair = lilicorr_head.compose_log_factors(
        start_scores=start_scores, pair_scores=pair_scores
    )
    log_start_2d = log_start.reshape(bsz, k_cand)
    log_pair_4d = log_pair.reshape(bsz, max(n_slots - 1, 0), k_cand, k_cand)

    out: dict[str, torch.Tensor] = {
        "candidate_ids": candidate_ids,
        "candidate_log_probs": candidate_log_probs,
        "log_start": log_start_2d,
        "log_pair": log_pair_4d,
    }
    if capped_logits is not None:
        out["capped_logits"] = capped_logits

    if not commit_path:
        return out

    is_greedy = isinstance(temperature, (int, float)) and float(temperature) <= 0.0
    if is_greedy:
        selected_ids, selected_indices, node_potentials = greedy_commit_lattice_path(
            log_start=log_start_2d,
            log_pair=log_pair_4d,
            candidate_ids=candidate_ids,
        )
    else:
        temp_val = float(temperature) if isinstance(temperature, (int, float)) else 1.0
        selected_list: list[torch.Tensor] = []
        pot_list: list[torch.Tensor] = []
        node = log_start_2d
        for slot in range(n_slots):
            if slot > 0:
                prev = selected_list[-1]
                node = torch.gather(
                    log_pair_4d[:, slot - 1, :, :],
                    1,
                    prev.view(-1, 1, 1).expand(-1, 1, k_cand),
                ).squeeze(1)
            pot_list.append(node)
            probs = F.softmax(node / max(temp_val, 1e-6), dim=-1)
            picked = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
            selected_list.append(picked)
        selected_indices = torch.stack(selected_list, dim=-1)
        selected_ids = torch.gather(
            candidate_ids, 2, selected_indices.unsqueeze(-1)
        ).squeeze(-1)
        node_potentials = torch.stack(pot_list, dim=1)

    out["draft_tokens"] = selected_ids
    out["selected_indices"] = selected_indices
    out["node_potentials"] = node_potentials
    return out


def scatter_lattice_conditional_logits(
    *,
    candidate_ids: torch.Tensor,
    node_potentials: torch.Tensor,
    vocab_size: int = INKLING2_VOCAB_SIZE,
    unpadded_vocab_size: int = INKLING2_UNPADDED_VOCAB_SIZE,
) -> torch.Tensor:
    """Build dense ``[B, slots, V]`` FP32 conditional logits from lattice potentials.

    Non-candidate tokens and all padded tokens ``>= unpadded_vocab_size`` receive
    ``-inf`` so softmax / rejection sampling has exact support over the top-k lattice.
    """
    bsz, n_slots, _ = candidate_ids.shape
    out = torch.full(
        (bsz, n_slots, vocab_size),
        float("-inf"),
        dtype=torch.float32,
        device=candidate_ids.device,
    )
    out.scatter_(2, candidate_ids.long(), node_potentials.float())
    if unpadded_vocab_size < vocab_size:
        out[..., unpadded_vocab_size:] = float("-inf")
    return out


# ---------------------------------------------------------------------------
# Checkpoint Config Parsing (Supports Both ModelOpt & train_lilicorr.py Formats)
# ---------------------------------------------------------------------------


@dataclass
class Inkling2LiLiCorrSpec:
    """Normalized draft architecture spec parsed from exported ``config.json``."""

    hidden_size: int = INKLING2_HIDDEN_SIZE
    num_hidden_layers: int = 5
    num_attention_heads: int = 18
    num_key_value_heads: int = 6
    head_dim: int = 128
    intermediate_size: int = 6144
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 131072
    vocab_size: int = INKLING2_VOCAB_SIZE
    unpadded_vocab_size: int = INKLING2_UNPADDED_VOCAB_SIZE
    final_logit_softcapping: float = INKLING2_LOGIT_SOFT_CAP
    target_layer_ids: tuple[int, ...] = INKLING2_TAP_VISITS
    dflash_block_size: int = INKLING2_BLOCK_SIZE
    dflash_mask_token_id: int = INKLING2_MASK_TOKEN_ID
    lilicorr_candidate_topk: int = 8
    lilicorr_hidden_size: int = 1024
    lilicorr_factor_dim: int = 1024
    lilicorr_num_layers: int = 2
    lilicorr_num_heads: int = 8
    lilicorr_mlp_ratio: float = 2.0
    lilicorr_logit_scale: float = 8.0
    lilicorr_vector_eps: float = 1.0e-4
    fc_bias: bool = False
    backbone_type: str = "dflash"
    local_layer_ids: tuple[int, ...] = ()
    sliding_window_size: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Inkling2LiLiCorrSpec:
        dflash_cfg = raw.get("dflash_config") or {}
        arch_cfg = raw.get("dflash_architecture_config") or {}

        def _get(key: str, default: Any, *aliases: str) -> Any:
            for src in (arch_cfg, dflash_cfg, raw):
                if isinstance(src, Mapping):
                    for k in (key, *aliases):
                        if k in src and src[k] is not None:
                            return src[k]
            return default

        hidden_size = int(_get("hidden_size", INKLING2_HIDDEN_SIZE))
        head_dim = int(_get("head_dim", 128))
        default_heads = max(1, hidden_size // head_dim)
        num_heads = int(_get("num_attention_heads", default_heads))
        num_kv_heads = int(_get("num_key_value_heads", min(6, num_heads)))
        taps = tuple(
            int(v)
            for v in _get(
                "target_layer_ids",
                list(INKLING2_TAP_VISITS),
                "eagle_aux_hidden_state_layer_ids",
            )
        )
        return cls(
            hidden_size=hidden_size,
            num_hidden_layers=int(_get("num_hidden_layers", 5, "num_draft_layers")),
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=int(_get("intermediate_size", hidden_size * 8 // 3)),
            rms_norm_eps=float(_get("rms_norm_eps", 1e-6)),
            rope_theta=float(_get("rope_theta", 1_000_000.0)),
            max_position_embeddings=int(_get("max_position_embeddings", 131072)),
            vocab_size=int(_get("vocab_size", INKLING2_VOCAB_SIZE)),
            unpadded_vocab_size=int(
                _get("unpadded_vocab_size", INKLING2_UNPADDED_VOCAB_SIZE)
            ),
            final_logit_softcapping=float(
                _get("final_logit_softcapping", INKLING2_LOGIT_SOFT_CAP)
            ),
            target_layer_ids=taps,
            dflash_block_size=int(
                _get("dflash_block_size", INKLING2_BLOCK_SIZE, "block_size")
            ),
            dflash_mask_token_id=int(
                _get("dflash_mask_token_id", INKLING2_MASK_TOKEN_ID, "mask_token_id")
            ),
            lilicorr_candidate_topk=int(
                _get("lilicorr_candidate_topk", 8, "correlator_top_k")
            ),
            lilicorr_hidden_size=int(_get("lilicorr_hidden_size", 1024)),
            lilicorr_factor_dim=int(_get("lilicorr_factor_dim", 1024)),
            lilicorr_num_layers=int(
                _get("lilicorr_num_layers", 2, "correlator_num_layers")
            ),
            lilicorr_num_heads=int(_get("lilicorr_num_heads", 8)),
            lilicorr_mlp_ratio=float(_get("lilicorr_mlp_ratio", 2.0)),
            lilicorr_logit_scale=float(_get("lilicorr_logit_scale", 8.0)),
            lilicorr_vector_eps=float(_get("lilicorr_vector_eps", 1.0e-4)),
            fc_bias=bool(_get("fc_bias", False)),
            backbone_type=str(_get("backbone_type", "dflash")),
            local_layer_ids=tuple(int(i) for i in (_get("local_layer_ids", ()) or ())),
            sliding_window_size=int(_get("sliding_window_size", 0) or 0),
        )

    @classmethod
    def from_dir(cls, checkpoint_dir: str | Path) -> Inkling2LiLiCorrSpec:
        cfg_path = Path(checkpoint_dir) / "config.json"
        with open(cfg_path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# ---------------------------------------------------------------------------
# Standalone Pure-PyTorch DFlash Backbone + LiLiCorr Draft (For Gate G5.1 Parity)
# ---------------------------------------------------------------------------


def _apply_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply standard half-rotated RoPE to ``[B, H, S, D]`` in FP32 math."""
    orig_dtype = x.dtype
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return ((xf * cos.float()) + (rotated * sin.float())).to(dtype=orig_dtype)


def _build_rope_cos_sin(
    positions: torch.Tensor,
    head_dim: int,
    theta: float,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.amp.autocast(device_type=positions.device.type, enabled=False):
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim)
        )
        freqs = positions.float().unsqueeze(-1) * inv_freq
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().unsqueeze(1)
        sin = emb.sin().unsqueeze(1)
    return cos, sin


class _StandaloneDFlashAttention(nn.Module):
    """DFlash KV-injection bidirectional block attention (exact ModelOpt math)."""

    def __init__(self, spec: Inkling2LiLiCorrSpec) -> None:
        super().__init__()
        self.num_heads = spec.num_attention_heads
        self.num_kv_heads = spec.num_key_value_heads
        self.head_dim = spec.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(
            spec.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            spec.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            spec.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, spec.hidden_size, bias=False
        )
        self.q_norm = LiLiCorrRMSNorm(self.head_dim, eps=spec.rms_norm_eps)
        self.k_norm = LiLiCorrRMSNorm(self.head_dim, eps=spec.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        context_states: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        ctx_cos: torch.Tensor,
        ctx_sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        ctx_len = context_states.shape[1]

        q = self.q_norm(
            self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        ).transpose(1, 2)
        k_q = self.k_norm(
            self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v_q = self.v_proj(hidden_states).view(
            bsz, q_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        k_ctx = self.k_norm(
            self.k_proj(context_states).view(
                bsz, ctx_len, self.num_kv_heads, self.head_dim
            )
        ).transpose(1, 2)
        v_ctx = self.v_proj(context_states).view(
            bsz, ctx_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        q = _apply_rotary_pos_emb(q, q_cos, q_sin)
        k_q = _apply_rotary_pos_emb(k_q, q_cos, q_sin)
        k_ctx = _apply_rotary_pos_emb(k_ctx, ctx_cos, ctx_sin)

        k = torch.cat([k_ctx, k_q], dim=2)
        v = torch.cat([v_ctx, v_q], dim=2)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        return self.o_proj(out)


class _StandaloneDFlashMLP(nn.Module):
    def __init__(self, spec: Inkling2LiLiCorrSpec) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
        self.up_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
        self.down_proj = nn.Linear(spec.intermediate_size, spec.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _StandaloneDFlashLayer(nn.Module):
    def __init__(self, spec: Inkling2LiLiCorrSpec) -> None:
        super().__init__()
        self.input_layernorm = LiLiCorrRMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.post_attention_layernorm = LiLiCorrRMSNorm(
            spec.hidden_size, eps=spec.rms_norm_eps
        )
        self.self_attn = _StandaloneDFlashAttention(spec)
        self.mlp = _StandaloneDFlashMLP(spec)

    def forward(
        self,
        hidden_states: torch.Tensor,
        context_states: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        ctx_cos: torch.Tensor,
        ctx_sin: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        x = self.input_layernorm(hidden_states)
        x = self.self_attn(x, context_states, q_cos, q_sin, ctx_cos, ctx_sin)
        hidden_states = residual + x
        residual = hidden_states
        x = self.post_attention_layernorm(hidden_states)
        return residual + self.mlp(x)


class _StandaloneDSparkAttention(nn.Module):
    """Exact PyTorch replica of ``Inkling2DraftSelfAttention`` (separate ctx KV + SWA)."""

    def __init__(self, spec: Inkling2LiLiCorrSpec, is_local: bool) -> None:
        super().__init__()
        self.num_heads = spec.num_attention_heads
        self.num_kv_heads = spec.num_key_value_heads
        self.head_dim = spec.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.is_local = is_local
        self.sliding_window_size = int(spec.sliding_window_size) if is_local else 0

        self.q_proj = nn.Linear(spec.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(spec.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(spec.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.k_proj_ctx = nn.Linear(spec.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj_ctx = nn.Linear(spec.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, spec.hidden_size, bias=False)
        self.q_norm = LiLiCorrRMSNorm(self.head_dim, eps=spec.rms_norm_eps)
        self.k_norm = LiLiCorrRMSNorm(self.head_dim, eps=spec.rms_norm_eps)
        self.k_norm_ctx = LiLiCorrRMSNorm(self.head_dim, eps=spec.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        context_hidden: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        ctx_cos: torch.Tensor,
        ctx_sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        ctx_len = context_hidden.shape[1]

        if self.is_local and self.sliding_window_size > 0 and ctx_len > self.sliding_window_size:
            context_hidden = context_hidden[:, -self.sliding_window_size :, :]
            ctx_cos = ctx_cos[:, :, -self.sliding_window_size :, :]
            ctx_sin = ctx_sin[:, :, -self.sliding_window_size :, :]
            ctx_len = context_hidden.shape[1]

        q = self.q_norm(
            self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        ).transpose(1, 2)
        k_q = self.k_norm(
            self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v_q = self.v_proj(hidden_states).view(
            bsz, q_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        k_ctx = self.k_norm_ctx(
            self.k_proj_ctx(context_hidden).view(
                bsz, ctx_len, self.num_kv_heads, self.head_dim
            )
        ).transpose(1, 2)
        v_ctx = self.v_proj_ctx(context_hidden).view(
            bsz, ctx_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        q = _apply_rotary_pos_emb(q, q_cos, q_sin)
        k_q = _apply_rotary_pos_emb(k_q, q_cos, q_sin)
        k_ctx = _apply_rotary_pos_emb(k_ctx, ctx_cos, ctx_sin)

        k = torch.cat([k_ctx, k_q], dim=2)
        v = torch.cat([v_ctx, v_q], dim=2)
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class _StandaloneDSparkLayer(nn.Module):
    def __init__(self, spec: Inkling2LiLiCorrSpec, is_local: bool) -> None:
        super().__init__()
        self.input_layernorm = LiLiCorrRMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.post_attention_layernorm = LiLiCorrRMSNorm(
            spec.hidden_size, eps=spec.rms_norm_eps
        )
        self.dflare_norm = LiLiCorrRMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.self_attn = _StandaloneDSparkAttention(spec, is_local=is_local)
        self.mlp = _StandaloneDFlashMLP(spec)

    def forward(
        self,
        hidden_states: torch.Tensor,
        context_hidden: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        ctx_cos: torch.Tensor,
        ctx_sin: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        h = self.self_attn(
            self.input_layernorm(hidden_states),
            context_hidden,
            q_cos,
            q_sin,
            ctx_cos,
            ctx_sin,
        )
        hidden_states = residual + h
        residual = hidden_states
        return residual + self.mlp(self.post_attention_layernorm(hidden_states))


class StandaloneInkling2LiLiCorrDraft(nn.Module):
    """Standalone pure-PyTorch DFlash (5L) or DSpark (3L) + LiLiCorr draft model.

    Used by Gate G5.1 ``src/offline_verify.py`` and CPU parity tests to verify exact
    numerical equivalence against the vLLM serving path.
    """

    def __init__(self, spec: Inkling2LiLiCorrSpec) -> None:
        super().__init__()
        self.spec = spec
        num_taps = len(spec.target_layer_ids)
        if spec.backbone_type == "dspark_3l":
            local_set = set(spec.local_layer_ids)
            self.fuse_weight = nn.Parameter(
                torch.zeros(spec.num_hidden_layers + 1, num_taps)
            )
            self.mask_embed = nn.Parameter(torch.zeros(spec.hidden_size))
            self.anchor_dflare_norm = LiLiCorrRMSNorm(
                spec.hidden_size, eps=spec.rms_norm_eps
            )
            self.layers = nn.ModuleList(
                [
                    _StandaloneDSparkLayer(spec, is_local=(i in local_set))
                    for i in range(spec.num_hidden_layers)
                ]
            )
        else:
            self.fc = nn.Linear(
                num_taps * spec.hidden_size, spec.hidden_size, bias=spec.fc_bias
            )
            self.hidden_norm = LiLiCorrRMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
            self.layers = nn.ModuleList(
                [_StandaloneDFlashLayer(spec) for _ in range(spec.num_hidden_layers)]
            )
        self.norm = LiLiCorrRMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.lilicorr = LiLiCorrHead(
            model_hidden_size=spec.hidden_size,
            hidden_size=spec.lilicorr_hidden_size,
            num_layers=spec.lilicorr_num_layers,
            num_heads=spec.lilicorr_num_heads,
            mlp_ratio=spec.lilicorr_mlp_ratio,
            block_size=spec.dflash_block_size,
            candidate_topk=spec.lilicorr_candidate_topk,
            factor_dim=spec.lilicorr_factor_dim,
            rms_norm_eps=spec.rms_norm_eps,
            vector_eps=spec.lilicorr_vector_eps,
            logit_scale=spec.lilicorr_logit_scale,
        )

    def mix_taps(
        self, target_hidden: torch.Tensor, row: int, norm: LiLiCorrRMSNorm
    ) -> torch.Tensor:
        alpha = F.softmax(self.fuse_weight.float(), dim=-1)[row]
        num_taps = len(self.spec.target_layer_ids)
        taps = target_hidden.view(*target_hidden.shape[:-1], num_taps, self.spec.hidden_size)
        mixed = (taps.float() * alpha.view(*([1] * (taps.ndim - 2)), num_taps, 1)).sum(dim=-2)
        return norm(mixed).to(dtype=target_hidden.dtype)

    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        if self.spec.backbone_type == "dspark_3l":
            return self.mix_taps(target_hidden, -1, self.anchor_dflare_norm)
        return self.hidden_norm(self.fc(target_hidden))

    def forward_backbone(
        self,
        *,
        context_target_hidden: torch.Tensor,
        query_embeds: torch.Tensor,
        context_positions: torch.Tensor | None = None,
        query_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run DFlash/DSpark feature fusion + bidirectional cross-attention backbone."""
        bsz, ctx_len, _ = context_target_hidden.shape
        q_len = query_embeds.shape[1]
        device = query_embeds.device
        dtype = query_embeds.dtype

        if context_positions is None:
            context_positions = (
                torch.arange(ctx_len, device=device).unsqueeze(0).expand(bsz, -1)
            )
        if query_positions is None:
            query_positions = (
                torch.arange(ctx_len, ctx_len + q_len, device=device)
                .unsqueeze(0)
                .expand(bsz, -1)
            )
        ctx_cos, ctx_sin = _build_rope_cos_sin(
            context_positions, self.spec.head_dim, self.spec.rope_theta, dtype
        )
        q_cos, q_sin = _build_rope_cos_sin(
            query_positions, self.spec.head_dim, self.spec.rope_theta, dtype
        )

        x = query_embeds
        if self.spec.backbone_type == "dspark_3l":
            for i, layer in enumerate(self.layers):
                ctx_i = self.mix_taps(context_target_hidden, i, layer.dflare_norm).to(dtype=dtype)
                x = layer(x, ctx_i, q_cos, q_sin, ctx_cos, ctx_sin)
            projected_ctx = self.mix_taps(
                context_target_hidden, -1, self.anchor_dflare_norm
            ).to(dtype=dtype)
            return self.norm(x), projected_ctx

        projected_ctx = self.project_target_hidden(context_target_hidden)
        for layer in self.layers:
            x = layer(x, projected_ctx, q_cos, q_sin, ctx_cos, ctx_sin)
        return self.norm(x), projected_ctx

    def draft_step(
        self,
        *,
        context_target_hidden: torch.Tensor,
        bonus_token_ids: torch.Tensor,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        embed_norm: nn.Module | None = None,
        num_speculative_tokens: int = 7,
        use_correlator: bool = True,
        temperature: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Draft ``k`` tokens from context taps + committed bonus token.

        Uses ``embed_norm(embed_tokens(ids))`` when ``embed_norm`` is provided,
        matching ``Inkling2Model.embed_input_ids`` in both training and serving.
        """
        bsz = bonus_token_ids.shape[0]
        device = bonus_token_ids.device
        k = int(num_speculative_tokens)
        if not (1 <= k <= self.spec.dflash_block_size - 1):
            raise ValueError(
                f"num_speculative_tokens={k} must be in [1, {self.spec.dflash_block_size - 1}]"
            )

        def _embed_fn(token_ids: torch.Tensor) -> torch.Tensor:
            emb = embed_tokens(token_ids)
            return embed_norm(emb) if embed_norm is not None else emb

        if self.spec.backbone_type == "dspark_3l":
            anchor_emb = _embed_fn(bonus_token_ids.view(bsz, 1).long())
            mask_emb = (
                self.mask_embed.to(device=device, dtype=anchor_emb.dtype)
                .view(1, 1, -1)
                .expand(bsz, k, -1)
            )
            query_embeds = torch.cat([anchor_emb, mask_emb], dim=1)
        else:
            mask_ids = torch.full(
                (bsz, k), self.spec.dflash_mask_token_id, dtype=torch.long, device=device
            )
            query_ids = torch.cat([bonus_token_ids.view(bsz, 1).long(), mask_ids], dim=1)
            query_embeds = _embed_fn(query_ids)

        draft_hidden, projected_ctx = self.forward_backbone(
            context_target_hidden=context_target_hidden,
            query_embeds=query_embeds,
        )
        slot_hidden = draft_hidden[:, 1 : k + 1, :]  # [B, k, H]
        raw_logits = lm_head(slot_hidden)
        capped_logits = apply_softcap_and_vocab_mask(
            raw_logits,
            soft_cap=self.spec.final_logit_softcapping,
            unpadded_vocab_size=self.spec.unpadded_vocab_size,
        )

        if not use_correlator:
            valid_logits = capped_logits[..., : self.spec.unpadded_vocab_size]
            if temperature <= 0.0:
                draft_tokens = torch.argmax(valid_logits, dim=-1)
            else:
                probs = F.softmax(valid_logits / temperature, dim=-1)
                draft_tokens = torch.multinomial(
                    probs.reshape(-1, probs.shape[-1]),
                    num_samples=1,
                    generator=generator,
                ).view(bsz, k)
            return {
                "draft_tokens": draft_tokens,
                "draft_logits": capped_logits,
                "slot_hidden": slot_hidden,
            }

        anchor_hidden = projected_ctx[:, -1, :]  # Last committed target row
        reranked = rerank_draft_tokens(
            lilicorr_head=self.lilicorr,
            draft_logits=raw_logits,
            pass_hidden=slot_hidden,
            anchor_hidden=anchor_hidden,
            embed_tokens=_embed_fn,
            soft_cap=self.spec.final_logit_softcapping,
            unpadded_vocab_size=self.spec.unpadded_vocab_size,
            temperature=temperature,
            generator=generator,
        )
        cond_logits = scatter_lattice_conditional_logits(
            candidate_ids=reranked["candidate_ids"],
            node_potentials=reranked["node_potentials"],
            vocab_size=raw_logits.shape[-1],
            unpadded_vocab_size=self.spec.unpadded_vocab_size,
        )
        reranked["draft_logits"] = cond_logits
        reranked["slot_hidden"] = slot_hidden
        return reranked

    @staticmethod
    def normalize_state_dict_keys(
        raw_state: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Strip optional ``dflash_module.`` / ``model.`` prefixes for clean loading."""
        cleaned: dict[str, torch.Tensor] = {}
        for k, v in raw_state.items():
            name = k
            for prefix in ("dflash_module.", "draft_model.", "model."):
                if name.startswith(prefix):
                    name = name[len(prefix) :]
            if name.startswith(("embed_tokens.", "lm_head.")):
                continue
            cleaned[name] = v
        return cleaned


# ---------------------------------------------------------------------------
# vLLM 0.34.1+ Serving Integration (Guarded for Non-vLLM Environments)
# ---------------------------------------------------------------------------

try:
    from transformers.configuration_utils import PreTrainedConfig
    from vllm.config import VllmConfig
    from vllm.distributed import (
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_gather,
    )
    from vllm.model_executor.layers.attention import Attention
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from vllm.v1.worker.gpu.spec_decode.dflash.utils import load_dflash_model
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        register_speculative_method,
    )

    _VLLM_AVAILABLE = True
except Exception:  # pragma: no cover - local CPU/macOS without vLLM
    _VLLM_AVAILABLE = False


if _VLLM_AVAILABLE:

    class Inkling2LiLiCorrConfig(PreTrainedConfig):
        """HuggingFace / vLLM draft config for Inkling-2-Mini LiLiCorr checkpoints."""

        model_type = "inkling2_lilicorr"

        def __init__(
            self,
            *,
            hidden_size: int = INKLING2_HIDDEN_SIZE,
            num_hidden_layers: int = 5,
            num_attention_heads: int = 18,
            num_key_value_heads: int = 6,
            head_dim: int = 128,
            intermediate_size: int = 6144,
            rms_norm_eps: float = 1e-6,
            rope_theta: float = 1_000_000.0,
            max_position_embeddings: int = 131072,
            vocab_size: int = INKLING2_VOCAB_SIZE,
            unpadded_vocab_size: int = INKLING2_UNPADDED_VOCAB_SIZE,
            final_logit_softcapping: float = INKLING2_LOGIT_SOFT_CAP,
            target_layer_ids: list[int] | None = None,
            dflash_block_size: int = INKLING2_BLOCK_SIZE,
            dflash_mask_token_id: int = INKLING2_MASK_TOKEN_ID,
            dflash_architecture_config: dict[str, Any] | None = None,
            dflash_config: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> None:
            merged = {
                "hidden_size": hidden_size,
                "num_hidden_layers": num_hidden_layers,
                "num_attention_heads": num_attention_heads,
                "num_key_value_heads": num_key_value_heads,
                "head_dim": head_dim,
                "intermediate_size": intermediate_size,
                "rms_norm_eps": rms_norm_eps,
                "rope_theta": rope_theta,
                "max_position_embeddings": max_position_embeddings,
                "vocab_size": vocab_size,
                "unpadded_vocab_size": unpadded_vocab_size,
                "final_logit_softcapping": final_logit_softcapping,
                "target_layer_ids": target_layer_ids or list(INKLING2_TAP_VISITS),
                "dflash_block_size": dflash_block_size,
                "dflash_mask_token_id": dflash_mask_token_id,
                "dflash_architecture_config": dflash_architecture_config or {},
                "dflash_config": dflash_config or {},
                **kwargs,
            }
            spec = Inkling2LiLiCorrSpec.from_dict(merged)
            self.hidden_size = spec.hidden_size
            self.num_hidden_layers = spec.num_hidden_layers
            self.num_attention_heads = spec.num_attention_heads
            self.num_key_value_heads = spec.num_key_value_heads
            self.head_dim = spec.head_dim
            self.intermediate_size = spec.intermediate_size
            self.rms_norm_eps = spec.rms_norm_eps
            self.rope_theta = spec.rope_theta
            self.max_position_embeddings = spec.max_position_embeddings
            self.padded_vocab_size = spec.vocab_size
            self.vocab_size = spec.vocab_size
            self.unpadded_vocab_size = spec.unpadded_vocab_size
            self.final_logit_softcapping = spec.final_logit_softcapping
            self.target_layer_ids = list(spec.target_layer_ids)
            # vLLM's get_eagle3_aux_layers_from_config reads this field to configure
            # Inkling2LoopForConditionalGeneration.set_aux_hidden_state_layers([5,23,41,48]).
            self.eagle_aux_hidden_state_layer_ids = list(spec.target_layer_ids)
            self.dflash_block_size = spec.dflash_block_size
            self.block_size = spec.dflash_block_size
            self.dflash_mask_token_id = spec.dflash_mask_token_id
            self.mask_token_id = spec.dflash_mask_token_id
            self.sample_from_anchor = False
            self.is_causal = False
            self.dflash_config = {
                "target_layer_ids": list(spec.target_layer_ids),
                "mask_token_id": spec.dflash_mask_token_id,
                "block_size": spec.dflash_block_size,
                "sample_from_anchor": False,
            }
            self.dflash_architecture_config = {
                "projector_type": "lilicorr",
                "lilicorr_candidate_topk": spec.lilicorr_candidate_topk,
                "lilicorr_hidden_size": spec.lilicorr_hidden_size,
                "lilicorr_factor_dim": spec.lilicorr_factor_dim,
                "lilicorr_num_layers": spec.lilicorr_num_layers,
                "lilicorr_num_heads": spec.lilicorr_num_heads,
                "lilicorr_mlp_ratio": spec.lilicorr_mlp_ratio,
                "lilicorr_logit_scale": spec.lilicorr_logit_scale,
                "lilicorr_vector_eps": spec.lilicorr_vector_eps,
            }
            self.lilicorr_spec = spec
            kwargs.setdefault("architectures", ["Inkling2LiLiCorrModel"])
            super().__init__(tie_word_embeddings=False, **kwargs)

    try:
        from vllm.v1.worker.gpu.spec_decode.lilicorr_inkling2_config import (
            Inkling2LiLiCorrSpeculatorConfig,
        )
    except ImportError:

        class Inkling2LiLiCorrSpeculatorConfig(DFlashSpeculatorConfig):  # type: ignore[no-redef]
            """vLLM SpeculatorConfig for ``method="lilicorr"`` on Inkling-2-Mini."""

            base_method = "dflash"
            speculator_class = (
                "vllm.v1.worker.gpu.spec_decode.lilicorr_inkling2.Inkling2LiLiCorrSpeculator"
            )
            uses_target_hidden_states = True
            parallel_drafting = True
            projects_context_kv = True

            @classmethod
            def matches(cls, spec: Any) -> bool:
                if spec.draft_model_config is None:
                    return False
                hf_cfg = spec.draft_model_config.hf_config
                proj = getattr(hf_cfg, "projector_type", None)
                dflash_cfg = getattr(hf_cfg, "dflash_config", None) or {}
                arch_cfg = getattr(hf_cfg, "dflash_architecture_config", None) or {}
                if (
                    proj == "lilicorr"
                    or dflash_cfg.get("projector_type") == "lilicorr"
                    or arch_cfg.get("projector_type") == "lilicorr"
                ):
                    return True
                archs = set(getattr(hf_cfg, "architectures", None) or ())
                return bool(archs & {"Inkling2LiLiCorrModel", "LiLiCorrDraftModel"})

            @classmethod
            def adapt_draft_model_config(cls, spec: Any) -> None:
                super().adapt_draft_model_config(spec)
                hf_cfg = spec.draft_model_config.hf_config
                dflash_cfg = dict(getattr(hf_cfg, "dflash_config", None) or {})
                dflash_cfg.setdefault("causal", False)
                hf_cfg.dflash_config = dflash_cfg
                if getattr(hf_cfg, "is_causal", None) is None:
                    hf_cfg.is_causal = False
                if not getattr(hf_cfg, "eagle_aux_hidden_state_layer_ids", None):
                    taps = (
                        getattr(hf_cfg, "target_layer_ids", None)
                        or dflash_cfg.get("target_layer_ids")
                        or list(INKLING2_TAP_VISITS)
                    )
                    hf_cfg.eagle_aux_hidden_state_layer_ids = list(taps)
                if current_platform.is_device_capability_family(120):
                    # Match Inkling2DSparkSpeculatorConfig: keep draft KV cache in BF16 on SM120.
                    if spec.kv_cache_dtype is None:
                        spec.kv_cache_dtype = "auto"
                    elif spec.kv_cache_dtype not in ("auto", "bfloat16"):
                        raise ValueError(
                            "Inkling2 LiLiCorr on SM120 requires BF16 draft KV cache."
                        )

    class _VLLMDFlashAttention(nn.Module):
        """vLLM-paged DFlash bidirectional attention for FULL CUDA graph capture."""

        def __init__(
            self, spec: Inkling2LiLiCorrSpec, prefix: str
        ) -> None:
            super().__init__()
            tp_size = get_tensor_model_parallel_world_size()
            self.head_dim = spec.head_dim
            self.num_heads = spec.num_attention_heads // tp_size
            self.num_kv_heads = spec.num_key_value_heads // tp_size
            self.q_size = self.num_heads * self.head_dim
            self.kv_size = self.num_kv_heads * self.head_dim

            self.qkv_proj = QKVParallelLinear(
                spec.hidden_size,
                self.head_dim,
                spec.num_attention_heads,
                spec.num_key_value_heads,
                bias=False,
                prefix=f"{prefix}.qkv_proj",
            )
            self.o_proj = RowParallelLinear(
                spec.num_attention_heads * self.head_dim,
                spec.hidden_size,
                bias=False,
                prefix=f"{prefix}.o_proj",
            )
            self.q_norm = LiLiCorrRMSNorm(self.head_dim, eps=spec.rms_norm_eps)
            self.k_norm = LiLiCorrRMSNorm(self.head_dim, eps=spec.rms_norm_eps)
            try:
                self.rotary_emb = get_rope(
                    self.head_dim,
                    max_position=spec.max_position_embeddings,
                    rope_parameters={
                        "rope_type": "default",
                        "rope_theta": spec.rope_theta,
                    },
                    is_neox_style=True,
                )
            except TypeError:
                self.rotary_emb = get_rope(
                    self.head_dim,
                    rotary_dim=self.head_dim,
                    max_position=spec.max_position_embeddings,
                    base=spec.rope_theta,
                    is_neox_style=True,
                )
            attn_kwargs: dict[str, Any] = {
                "num_kv_heads": self.num_kv_heads,
                "prefix": f"{prefix}.attn",
            }
            force_triton = os.environ.get("LILICORR_FORCE_TRITON_ATTN", "0") == "1"
            if force_triton or current_platform.is_device_capability_family(120):
                try:
                    from vllm.v1.attention.backends.triton_attn import (
                        TritonAttentionBackend,
                    )

                    # On SM120 (Blackwell RTX PRO 6000) + CUDA 13.0 driver 580,
                    # vLLM's FA2 non-causal varlen_fwd kernel hits PTX version
                    # mismatch; TritonAttentionBackend compiles natively for SM120,
                    # supports non-causal DFlash attention, and has ALWAYS CUDA
                    # graph support (FULL_AND_PIECEWISE). On SM100 (B200), let
                    # vLLM select native FLASH_ATTN (FlashAttention-4) unless
                    # LILICORR_FORCE_TRITON_ATTN=1 is set.
                    attn_kwargs["attn_backend"] = TritonAttentionBackend
                except Exception:
                    pass
            self.attn = Attention(
                self.num_heads,
                self.head_dim,
                self.head_dim**-0.5,
                **attn_kwargs,
            )

        def store_context_kv(
            self,
            context_states: torch.Tensor,
            context_positions: torch.Tensor,
            slot_mapping: torch.Tensor | None,
        ) -> None:
            qkv, _ = self.qkv_proj(context_states)
            q_unused, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            k = self.k_norm(k.reshape(-1, self.num_kv_heads, self.head_dim)).reshape(
                -1, self.kv_size
            )
            # Pass disjoint q_unused and k so in-place CUDA RoPE never rotates k twice.
            _, k = self.rotary_emb(context_positions, q_unused, k)
            if slot_mapping is not None and self.attn.kv_cache.numel() > 0:
                self.attn.impl.do_kv_cache_update(
                    self.attn,
                    k.view(-1, self.num_kv_heads, self.head_dim),
                    v.view(-1, self.num_kv_heads, self.head_dim),
                    self.attn.kv_cache,
                    slot_mapping,
                )

        def forward(
            self, positions: torch.Tensor, hidden_states: torch.Tensor
        ) -> torch.Tensor:
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = self.q_norm(q.reshape(-1, self.num_heads, self.head_dim)).reshape(
                -1, self.q_size
            )
            k = self.k_norm(k.reshape(-1, self.num_kv_heads, self.head_dim)).reshape(
                -1, self.kv_size
            )
            q, k = self.rotary_emb(positions, q, k)
            attn_out = self.attn(q, k, v)
            out, _ = self.o_proj(attn_out)
            return out

    class _VLLMDFlashMLP(nn.Module):
        def __init__(self, spec: Inkling2LiLiCorrSpec, prefix: str) -> None:
            super().__init__()
            self.gate_up_proj = MergedColumnParallelLinear(
                spec.hidden_size,
                [spec.intermediate_size, spec.intermediate_size],
                bias=False,
                prefix=f"{prefix}.gate_up_proj",
            )
            self.down_proj = RowParallelLinear(
                spec.intermediate_size,
                spec.hidden_size,
                bias=False,
                prefix=f"{prefix}.down_proj",
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            gate_up, _ = self.gate_up_proj(x)
            gate, up = gate_up.chunk(2, dim=-1)
            out, _ = self.down_proj(F.silu(gate) * up)
            return out

    class _VLLMDFlashLayer(nn.Module):
        def __init__(self, spec: Inkling2LiLiCorrSpec, prefix: str) -> None:
            super().__init__()
            self.input_layernorm = LiLiCorrRMSNorm(
                spec.hidden_size, eps=spec.rms_norm_eps
            )
            self.post_attention_layernorm = LiLiCorrRMSNorm(
                spec.hidden_size, eps=spec.rms_norm_eps
            )
            self.self_attn = _VLLMDFlashAttention(spec, f"{prefix}.self_attn")
            self.mlp = _VLLMDFlashMLP(spec, f"{prefix}.mlp")

        def forward(
            self, positions: torch.Tensor, hidden_states: torch.Tensor
        ) -> torch.Tensor:
            residual = hidden_states
            x = self.self_attn(positions, self.input_layernorm(hidden_states))
            hidden_states = residual + x
            residual = hidden_states
            return residual + self.mlp(self.post_attention_layernorm(hidden_states))

    class _VLLMDFlashDecoder(nn.Module):
        def __init__(self, spec: Inkling2LiLiCorrSpec, prefix: str) -> None:
            super().__init__()
            self.spec = spec
            num_taps = len(spec.target_layer_ids)
            self.fc = nn.Linear(
                num_taps * spec.hidden_size, spec.hidden_size, bias=spec.fc_bias
            )
            self.hidden_norm = LiLiCorrRMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
            self.layers = nn.ModuleList(
                [
                    _VLLMDFlashLayer(spec, f"{prefix}.layers.{i}")
                    for i in range(spec.num_hidden_layers)
                ]
            )
            self.norm = LiLiCorrRMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
            self.embed_tokens: nn.Module | None = None
            self.embed_norm: nn.Module | None = None

        def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
            """Normalized target embeddings matching ``Inkling2Model.embed_input_ids``."""
            assert self.embed_tokens is not None
            orig_shape = input_ids.shape
            emb = self.embed_tokens(input_ids.reshape(-1))
            if self.embed_norm is not None:
                emb = self.embed_norm(emb)
            return emb.reshape(*orig_shape, -1)

        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            inputs_embeds: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if inputs_embeds is None:
                x = self.embed_input_ids(input_ids)
            else:
                x = inputs_embeds
            for layer in self.layers:
                x = layer(positions, x)
            return self.norm(x)

    class _VLLMDSpark3LDecoder(nn.Module):
        """Native vLLM SM100 DSpark-3L backbone (FA4 + SWA-1024 + fused FlashInfer/Triton ops).

        Reuses ``Inkling2DraftLayer``, ``_RMSNorm``, ``all_reduce_add_rmsnorm``, and
        ``mix_rmsnorm`` directly from ``vllm.models.inkling2.nvidia.dspark`` so our grafted
        DSpark-3L + LiLiCorr model inherits Bundled DSpark's full SM100 kernel speed across
        any ``k in {3, 5, 7, 9, 11, 13, 15}`` (``draft_block_size = k + 1 <= 21``).
        """

        def __init__(
            self,
            spec: Inkling2LiLiCorrSpec,
            *,
            draft_block_size: int,
            max_model_len: int,
            prefix: str,
        ) -> None:
            super().__init__()
            from types import SimpleNamespace

            from vllm.models.inkling2.nvidia.dspark import (
                Inkling2DraftLayer,
                _RMSNorm,
                all_reduce_add_rmsnorm,
            )
            from vllm.models.inkling2.nvidia.ops.dspark import mix_rmsnorm

            self.spec = spec
            self.draft_block_size = int(draft_block_size)
            self._all_reduce_add_rmsnorm = all_reduce_add_rmsnorm
            self._mix_rmsnorm = mix_rmsnorm

            dspark_cfg = SimpleNamespace(
                hidden_size=spec.hidden_size,
                num_hidden_layers=spec.num_hidden_layers,
                num_attention_heads=spec.num_attention_heads,
                num_key_value_heads=spec.num_key_value_heads,
                head_dim=spec.head_dim,
                intermediate_size=spec.intermediate_size,
                rms_norm_eps=spec.rms_norm_eps,
                rope_theta=spec.rope_theta,
                local_layer_ids=list(spec.local_layer_ids),
                sliding_window_size=spec.sliding_window_size,
                draft_block_size=self.draft_block_size,
                target_layer_ids=list(spec.target_layer_ids),
            )
            local_set = set(spec.local_layer_ids)
            self.layers = nn.ModuleList(
                [
                    Inkling2DraftLayer(
                        dspark_cfg, i in local_set, f"{prefix}.layers.{i}"
                    )
                    for i in range(spec.num_hidden_layers)
                ]
            )
            self.norm = _RMSNorm(spec.hidden_size, spec.rms_norm_eps)
            self.anchor_dflare_norm = _RMSNorm(spec.hidden_size, spec.rms_norm_eps)
            self.fuse_weight = nn.Parameter(
                torch.zeros(spec.num_hidden_layers + 1, len(spec.target_layer_ids)),
                requires_grad=False,
            )
            self.mask_embed = nn.Parameter(
                torch.zeros(spec.hidden_size), requires_grad=False
            )
            self.register_buffer(
                "fuse_alpha", torch.empty_like(self.fuse_weight), persistent=False
            )
            self.cos_sin_cache = get_rope(
                spec.head_dim,
                max_position=max_model_len,
                rope_parameters={"rope_type": "default", "rope_theta": spec.rope_theta},
                dtype=torch.float32,
            ).cos_sin_cache
            self.embed_tokens: nn.Module | None = None
            self.embed_norm: nn.Module | None = None

        def mix(self, features: torch.Tensor, row: int, norm: Any) -> torch.Tensor:
            targets = features.view(features.shape[0], -1, self.spec.hidden_size)
            return self._mix_rmsnorm(targets, self.fuse_alpha[row], norm.weight, norm.eps)

        def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
            assert self.embed_tokens is not None
            orig_shape = input_ids.shape
            emb = self.embed_tokens(input_ids.reshape(-1))
            if self.embed_norm is not None:
                emb = self.embed_norm(emb)
            return emb.reshape(*orig_shape, -1)

        def embed_block(self, input_ids: torch.Tensor) -> torch.Tensor:
            assert self.embed_tokens is not None and self.embed_norm is not None
            block = self.draft_block_size
            ids = input_ids.view(-1, block)
            x = self.mask_embed.expand(ids.shape[0], block, -1).clone()
            x[:, 0] = self.embed_norm(self.embed_tokens(ids[:, 0].contiguous()))
            return x.view(-1, self.spec.hidden_size)

        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            inputs_embeds: torch.Tensor | None = None,
        ) -> torch.Tensor:
            x = self.embed_block(input_ids) if inputs_embeds is None else inputs_embeds
            residual = None
            for layer in self.layers:
                x, residual = layer(positions, x, residual, self.cos_sin_cache)
            assert residual is not None
            return self._all_reduce_add_rmsnorm(x, residual, self.norm)

    class Inkling2LiLiCorrModel(nn.Module):
        """vLLM draft model implementing DFlash (5L) or DSpark (3L) backbone + LiLiCorr head."""

        speculator_config_class = Inkling2LiLiCorrSpeculatorConfig
        has_own_embed_tokens = False
        has_own_lm_head = False
        draft_id_to_target_id = None

        _stacked = (
            (".q_proj.", ".qkv_proj.", "q"),
            (".k_proj.", ".qkv_proj.", "k"),
            (".v_proj.", ".qkv_proj.", "v"),
            (".k_proj_ctx.", ".kv_proj_ctx.", 0),
            (".v_proj_ctx.", ".kv_proj_ctx.", 1),
            (".gate_proj.", ".gate_up_proj.", 0),
            (".up_proj.", ".gate_up_proj.", 1),
        )

        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            super().__init__()
            assert vllm_config.speculative_config is not None
            hf_cfg = vllm_config.speculative_config.draft_model_config.hf_config
            raw_dict = (
                hf_cfg.to_dict() if hasattr(hf_cfg, "to_dict") else vars(hf_cfg)
            )
            self.spec = Inkling2LiLiCorrSpec.from_dict(raw_dict)
            self.config = hf_cfg
            self.is_dspark_3l = self.spec.backbone_type == "dspark_3l"

            num_spec = vllm_config.speculative_config.num_speculative_tokens
            if not (1 <= num_spec <= self.spec.dflash_block_size - 1):
                raise ValueError(
                    f"Inkling2 LiLiCorr requires 1 <= num_speculative_tokens <= "
                    f"{self.spec.dflash_block_size - 1}, got {num_spec}."
                )

            if self.is_dspark_3l:
                self.model: nn.Module = _VLLMDSpark3LDecoder(
                    self.spec,
                    draft_block_size=num_spec + 1,
                    max_model_len=vllm_config.model_config.max_model_len,
                    prefix=f"{prefix}model",
                )
            else:
                self.model = _VLLMDFlashDecoder(self.spec, f"{prefix}model")
            self.lilicorr = LiLiCorrHead(
                model_hidden_size=self.spec.hidden_size,
                hidden_size=self.spec.lilicorr_hidden_size,
                num_layers=self.spec.lilicorr_num_layers,
                num_heads=self.spec.lilicorr_num_heads,
                mlp_ratio=self.spec.lilicorr_mlp_ratio,
                block_size=self.spec.dflash_block_size,
                candidate_topk=self.spec.lilicorr_candidate_topk,
                factor_dim=self.spec.lilicorr_factor_dim,
                rms_norm_eps=self.spec.rms_norm_eps,
                vector_eps=self.spec.lilicorr_vector_eps,
                logit_scale=self.spec.lilicorr_logit_scale,
            )
            self.lm_head: nn.Module | None = None

        @torch.no_grad()
        def refresh_derived_weights(self) -> None:
            if self.is_dspark_3l:
                self.model.fuse_alpha.copy_(
                    torch.softmax(self.model.fuse_weight.float(), dim=-1)
                )

        def attach_target(self, target_model: nn.Module) -> None:
            """Share the target's ``embed_norm`` and refresh derived DSpark buffers."""
            target_inner = getattr(target_model, "model", target_model)
            self.model.embed_norm = getattr(target_inner, "embed_norm", None)
            self.refresh_derived_weights()

        def get_draft_kv_cache_layer_names(self) -> list[str]:
            return [layer.self_attn.attn.layer_name for layer in self.model.layers]

        def get_draft_attn_causal(self) -> list[bool]:
            return [False] * len(self.model.layers)

        def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
            if self.is_dspark_3l:
                return hidden_states
            return self.model.hidden_norm(self.model.fc(hidden_states))

        def compute_anchor_hidden(self, rows: torch.Tensor) -> torch.Tensor:
            if self.is_dspark_3l:
                return self.model.mix(rows, -1, self.model.anchor_dflare_norm)
            return rows

        def precompute_and_store_context_kv(
            self,
            context_states: torch.Tensor,
            context_positions: torch.Tensor,
            context_slot_mappings: torch.Tensor | list[torch.Tensor | None] | None = None,
        ) -> None:
            for i, layer in enumerate(self.model.layers):
                if isinstance(context_slot_mappings, list):
                    slots = context_slot_mappings[i]
                else:
                    slots = context_slot_mappings
                if self.is_dspark_3l:
                    ctx_i = self.model.mix(context_states, i, layer.dflare_norm)
                    layer.self_attn.store_context_kv(
                        ctx_i, context_positions, self.model.cos_sin_cache, slots
                    )
                else:
                    layer.self_attn.store_context_kv(
                        context_states, context_positions, slots
                    )

        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            inputs_embeds: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return self.model(input_ids, positions, inputs_embeds)

        def compute_raw_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            """Project hidden states through frozen target ``lm_head`` (pre-softcap)."""
            assert self.lm_head is not None
            raw = F.linear(hidden_states, self.lm_head.weight)
            if get_tensor_model_parallel_world_size() > 1:
                raw = tensor_model_parallel_all_gather(raw)
            return raw

        def compute_softcapped_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            raw = self.compute_raw_logits(hidden_states)
            return apply_softcap_and_vocab_mask(
                raw,
                soft_cap=self.spec.final_logit_softcapping,
                unpadded_vocab_size=self.spec.unpadded_vocab_size,
            )

        def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
            params = dict(self.named_parameters())
            loaded: set[str] = set()
            for raw_name, weight in weights:
                name = raw_name
                for prefix in ("dflash_module.", "draft_model."):
                    if name.startswith(prefix):
                        name = name[len(prefix) :]
                if name.startswith(("embed_tokens.", "lm_head.", "model.embed_tokens.")):
                    continue
                if not name.startswith(("model.", "lilicorr.")):
                    name = f"model.{name}"

                shard = None
                for old, new, shard_id in self._stacked:
                    if old in name:
                        name, shard = name.replace(old, new), shard_id
                        break

                if name not in params:
                    continue
                param = params[name]
                if shard is None:
                    getattr(param, "weight_loader", default_weight_loader)(param, weight)
                else:
                    param.weight_loader(param, weight, shard)
                loaded.add(name)
            return loaded

    class Inkling2LiLiCorrSpeculator(DFlashSpeculator):
        """vLLM ``DFlashSpeculator`` subclass with exact LiLiCorr lattice reranking.

        Captures the entire draft step (context fusion -> anchor gather -> context KV
        store -> DFlash backbone -> FP32 soft-cap-before-mask -> LiLiCorr 2-layer
        lattice reranker -> greedy/probabilistic path commitment) inside vLLM's
        ``FULL_AND_PIECEWISE`` CUDA graph manager with zero host synchronization.
        """

        _speculator_name = "Inkling2 LiLiCorr"

        def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
            super().__init__(vllm_config, device)
            assert not self.sample_from_anchor
            hf_cfg = self.draft_model_config.hf_config
            raw_dict = (
                hf_cfg.to_dict() if hasattr(hf_cfg, "to_dict") else vars(hf_cfg)
            )
            draft_spec = Inkling2LiLiCorrSpec.from_dict(raw_dict)
            self._is_dspark_3l = draft_spec.backbone_type == "dspark_3l"
            if self._is_dspark_3l:
                # Match Inkling2DSparkSpeculator: store raw 4-tap target features eagerly;
                # each draft layer mixes them via mix_rmsnorm inside the FULL CUDA graph.
                self.hidden_states = torch.zeros(
                    self.max_num_tokens,
                    len(draft_spec.target_layer_ids) * draft_spec.hidden_size,
                    dtype=self.dtype,
                    device=device,
                )
                self._aux_staging = None
            self._num_rejected = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=device
            )
            self._step_cols = (
                torch.arange(
                    self.num_speculative_steps, dtype=torch.int32, device=device
                )
                .unsqueeze(1)
                .expand(self.num_speculative_steps, self.max_num_reqs)
                .contiguous()
            )
            self.anchor_hidden = torch.zeros(
                self.max_num_reqs,
                self.hidden_size,
                dtype=self.dtype,
                device=device,
            )
            self._prev_draft_cand_ids: torch.Tensor | None = None

        def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
            """Pre-fill cached proposal logits with ``-inf`` so sparse K=8 updates
            only need to undo/write the 8 active candidate columns per slot."""
            return torch.float32, float("-inf")

        def load_model(self, target_model: nn.Module) -> None:
            super().load_model(target_model)
            if self.draft_logits is not None:
                vals = (
                    self.draft_logits.values
                    if hasattr(self.draft_logits, "values")
                    else self.draft_logits
                )
                vals.fill_(float("-inf"))
                k_cand = int(self.model.spec.lilicorr_candidate_topk)
                self._prev_draft_cand_ids = torch.zeros(
                    (vals.shape[0], self.num_speculative_steps, k_cand),
                    dtype=torch.int64,
                    device=vals.device,
                )
            if hasattr(self.model, "lilicorr") and hasattr(
                self.model.lilicorr, "prepare_inference_cache"
            ):
                self.model.lilicorr.prepare_inference_cache(
                    n_slots=self.num_speculative_steps,
                    topk=self.model.spec.lilicorr_candidate_topk,
                    device=self.device,
                    dtype=self.dtype,
                )

        def load_draft_model(
            self,
            target_model: nn.Module,
            target_attn_layer_names: set[str],
        ) -> nn.Module:
            model = load_dflash_model(target_model, self.vllm_config)
            target_lm = (
                target_model.get_language_model()
                if hasattr(target_model, "get_language_model")
                else target_model
            )
            if hasattr(model, "attach_target"):
                model.attach_target(target_lm)
            return model

        def prepare_context_anchor(
            self,
            num_reqs: int,
            query_start_loc: torch.Tensor,
            num_rejected: torch.Tensor | None,
        ) -> None:
            """Gather each request's projected target anchor row inside FULL CUDA graph."""
            assert num_rejected is not None
            ends = query_start_loc[1 : num_reqs + 1] - num_rejected[:num_reqs]
            anchor_idx = (ends - 1).clamp_min(0).long()
            rows = self.hidden_states[anchor_idx]
            self.anchor_hidden[:num_reqs].copy_(self.model.compute_anchor_hidden(rows))

        def _generate_draft(
            self,
            num_reqs: int,
            num_tokens_padded: int,
            attn_metadata: dict[str, Any] | None,
            slot_mappings: dict[str, torch.Tensor] | None,
            num_tokens_across_dp: torch.Tensor | None,
            cudagraph_runtime_mode: Any = None,
        ) -> None:
            from vllm.config.compilation import CUDAGraphMode

            if cudagraph_runtime_mode is None:
                cudagraph_runtime_mode = CUDAGraphMode.NONE

            last_hidden_states = self._run_model(
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )
            n_spec = self.num_speculative_steps
            num_sample = num_reqs * n_spec
            sample_hidden = last_hidden_states[self.sample_indices[:num_sample]].view(
                num_reqs, n_spec, -1
            )

            raw_logits = self.model.compute_raw_logits(sample_hidden)
            assert self.model.model.embed_tokens is not None

            use_fast = _use_fast_serving()

            # Exact LiLiCorr 2-layer lattice scoring (single-pass FP32 softcap+topk+LSE
            # when use_fast=True; skip redundant path commitment when draft_logits is active).
            reranked = rerank_draft_tokens(
                lilicorr_head=self.model.lilicorr,
                draft_logits=raw_logits,
                pass_hidden=sample_hidden,
                anchor_hidden=self.anchor_hidden[:num_reqs],
                embed_tokens=self.model.model.embed_input_ids,
                soft_cap=self.model.spec.final_logit_softcapping,
                unpadded_vocab_size=self.model.spec.unpadded_vocab_size,
                temperature=0.0,
                commit_path=(self.draft_logits is None) or (not use_fast),
                return_capped_logits=False,
            )

            if self.draft_logits is None:
                self.draft_tokens[:num_reqs] = reranked["draft_tokens"]
                return

            draft_logits_values = (
                self.draft_logits.values
                if hasattr(self.draft_logits, "values")
                else self.draft_logits
            )
            draft_logits_row_mapping = getattr(self.draft_logits, "row_mapping", None)
            cand_ids = reranked["candidate_ids"]  # [num_reqs, n_spec, K]
            cand_lp = reranked["candidate_log_probs"]  # [num_reqs, n_spec, K]
            log_start = reranked["log_start"]  # [num_reqs, K]
            log_pair = reranked["log_pair"]  # [num_reqs, n_spec - 1, K, K]
            idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
            sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)

            if use_fast:
                stoch_cfg = get_stoch_serving_config()
                eff_log_start, eff_log_pair = apply_stochastic_factor_calibration(
                    log_start=log_start,
                    log_pair=log_pair,
                    cand_log_probs=cand_lp,
                    idx_map=idx_map,
                    temperature=self.temperature,
                    start_scale=stoch_cfg["start_scale"],
                    pair_scale=stoch_cfg["pair_scale"],
                    backbone_blend=stoch_cfg["backbone_blend"],
                )
                pre_p0_tok: torch.Tensor | None = None
                if stoch_cfg["full_vocab_p0"]:
                    pre_p0_tok = sample_full_vocab_p0_and_write_draft_logits(
                        raw_logits_p0=raw_logits[:, 0, :],
                        idx_map=idx_map,
                        sample_pos=sample_pos,
                        temperature=self.temperature,
                        seeds=self.seeds,
                        draft_logits_values=draft_logits_values,
                        draft_logits_row_mapping=draft_logits_row_mapping,
                        soft_cap=self.model.spec.final_logit_softcapping,
                        unpadded_vocab_size=self.model.spec.unpadded_vocab_size,
                        p0_scale=stoch_cfg["p0_scale"],
                    )
                # Fused compact K=8 sequential sampling + sparse undo/write into
                # draft_logits_values (zero 201K-vocab loops, 100% lossless T=0/T=1).
                compact_sample_and_write_draft_logits(
                    log_start=eff_log_start,
                    log_pair=eff_log_pair,
                    cand_ids=cand_ids,
                    idx_map=idx_map,
                    sample_pos=sample_pos,
                    temperature=self.temperature,
                    seeds=self.seeds,
                    draft_tokens_out=self.draft_tokens,
                    draft_logits_values=draft_logits_values,
                    draft_logits_row_mapping=draft_logits_row_mapping,
                    prev_cand_ids=self._prev_draft_cand_ids,
                    unpadded_vocab_size=self.model.spec.unpadded_vocab_size,
                    precomputed_p0_tok=pre_p0_tok,
                    cand_log_probs=cand_lp if pre_p0_tok is not None else None,
                )
                return

            # Legacy fallback path (LILICORR_FAST_SERVING=0): sequential 201K scatter + gumbel_sample.
            k_cand = cand_ids.shape[-1]
            vocab_size = draft_logits_values.shape[-1]
            logits_dtype = draft_logits_values.dtype
            valid_rows = idx_map >= 0
            safe_idx = idx_map.clamp_min(0)
            has_sample_logits = hasattr(self, "_sample_logits")
            gumbel_sample_fn = None
            if not has_sample_logits:
                try:
                    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample as _gs

                    gumbel_sample_fn = _gs
                except Exception:
                    gumbel_sample_fn = None

            node = log_start
            for s in range(n_spec):
                step_logits = scatter_lattice_conditional_logits(
                    candidate_ids=cand_ids[:, s : s + 1, :],
                    node_potentials=node.unsqueeze(1),
                    vocab_size=vocab_size,
                    unpadded_vocab_size=self.model.spec.unpadded_vocab_size,
                ).squeeze(1).to(dtype=logits_dtype)
                if has_sample_logits:
                    sampled_tok = self._sample_logits(
                        step_logits, idx_map[:, s], sample_pos[:, s], s
                    )
                    self.draft_tokens[:num_reqs, s] = sampled_tok
                    prev_idx = (
                        (cand_ids[:, s, :] == sampled_tok.unsqueeze(-1))
                        .long()
                        .argmax(dim=-1)
                    )
                elif gumbel_sample_fn is not None:
                    gumbel_kwargs: dict[str, Any] = {
                        "apply_temperature": True,
                        "is_drafting": True,
                        "logits_cache": draft_logits_values,
                        "logits_cache_col": self._step_cols[s, :num_reqs],
                        "use_fp64": getattr(self, "use_fp64_gumbel", False),
                    }
                    if draft_logits_row_mapping is not None:
                        gumbel_kwargs["logits_cache_row_mapping"] = (
                            draft_logits_row_mapping
                        )
                    sampled_tok = gumbel_sample_fn(
                        step_logits,
                        idx_map[:, s],
                        self.temperature,
                        self.seeds,
                        sample_pos[:, s] - 1,
                        **gumbel_kwargs,
                    )
                    self.draft_tokens[:num_reqs, s] = sampled_tok
                    prev_idx = (
                        (cand_ids[:, s, :] == sampled_tok.unsqueeze(-1))
                        .long()
                        .argmax(dim=-1)
                    )
                else:
                    existing = draft_logits_values[safe_idx[:, s], s]
                    updated = torch.where(
                        valid_rows[:, s].unsqueeze(-1), step_logits, existing
                    )
                    draft_logits_values[safe_idx[:, s], s] = updated
                    prev_idx = reranked["selected_indices"][:, s]
                    self.draft_tokens[:num_reqs, s] = reranked["draft_tokens"][:, s]
                if s + 1 < n_spec:
                    node = torch.gather(
                        log_pair[:, s, :, :],
                        1,
                        prev_idx.view(-1, 1, 1).expand(-1, 1, k_cand),
                    ).squeeze(1)

    def register_vllm_lilicorr() -> None:
        """Idempotently register ``method="lilicorr"`` and ``Inkling2LiLiCorrModel`` in vLLM."""
        register_speculative_method("lilicorr", Inkling2LiLiCorrSpeculatorConfig)
        try:
            from transformers import AutoConfig

            AutoConfig.register(
                "inkling2_lilicorr", Inkling2LiLiCorrConfig, exist_ok=True
            )
        except Exception:
            pass
        try:
            from vllm.model_executor.models.registry import ModelRegistry

            ModelRegistry.register_model(
                "Inkling2LiLiCorrModel", Inkling2LiLiCorrModel
            )
            ModelRegistry.register_model(
                "LiLiCorrDraftModel", Inkling2LiLiCorrModel
            )
        except Exception:
            pass

else:

    def register_vllm_lilicorr() -> None:  # pragma: no cover
        raise RuntimeError(
            "vLLM is not installed in the current Python environment; "
            "cannot register Inkling2LiLiCorrSpeculator."
        )
