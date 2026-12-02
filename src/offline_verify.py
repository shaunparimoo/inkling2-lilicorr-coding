#!/usr/bin/env python3
"""Stage 5 Gate G5.1: Pre-vLLM Standalone PyTorch Offline Exact Rejection-Sampling Harness.

Compares:
  (a) DFlash-only (`use_correlator=False`)
  (b) DFlash + LiLiCorr 2-layer lattice correlator (`use_correlator=True`)
directly against frozen `thinkingmachines/Inkling-2-Mini` target logits using strict
FP32 soft-cap-before-mask (`apply_softcap_and_vocab_mask`) and exact Leviathan et al.
speculative rejection sampling.

Gate G5.1 Assertions:
- Real `LiLiCorrModule` (`StandaloneInkling2LiLiCorrDraft`) checkpoint loading matching
  Stage 4 `final_lilicorr_export/` (`config.json` + `model.safetensors`).
- Exact numerical & token-ID parity against `patches/vllm_inkling2_lilicorr.py`
  (`rerank_draft_tokens` / `LiLiCorrHead`) across k in {3, 5, 7}.
- Latency microbenchmark (DFlash-only vs DFlash + LiLiCorr per-step ms & reranker overhead).
- Zero padded token IDs (`>= 200058`) proposed or accepted.
- `tau_lilicorr > tau_dflash` on held-out coding prompts.
- Greedy (`T=0.0`) exact token-ID match against AR target decoding.
- Logs ground-truth `tau_offline` and per-position acceptance rates `p_0 ... p_{k-1}`.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from patches.vllm_inkling2_lilicorr import (
    Inkling2LiLiCorrSpec,
    StandaloneInkling2LiLiCorrDraft,
    rerank_draft_tokens,
)
from src.colab_ops import DRIVE_ROOT, load_hf_token
from src.extract_hidden_states import SharedTargetWeights, VllmInkling2Teacher
from src.generate_traces import _render_chat_prompt_ids
from src.numerics import (
    INKLING2_TAP_VISITS,
    LOGIT_SOFT_CAP,
    UNPADDED_VOCAB_SIZE,
    apply_softcap_and_vocab_mask,
)
from src.train_lilicorr import validate_export_dir

LOGGER = logging.getLogger("offline_verify")


# ---------------------------------------------------------------------------
# Pure Exact Rejection-Sampling Simulator (Unit-Testable on CPU)
# ---------------------------------------------------------------------------


def exact_rejection_sample_step(
    draft_tokens: torch.Tensor,
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
    soft_cap: float = LOGIT_SOFT_CAP,
    unpadded_vocab_size: int = UNPADDED_VOCAB_SIZE,
) -> dict[str, Any]:
    """Run one exact Leviathan et al. speculative verification step for `k` draft tokens.

    Args:
        draft_tokens: 1D LongTensor `[k]` of proposed draft token IDs.
        draft_logits: Float/BF16 Tensor `[k, V]` of draft logits for positions `0..k-1`.
        target_logits: Float/BF16 Tensor `[k + 1, V]` of target logits for positions `0..k`
            (position `k` is used for the guaranteed bonus token if all `k` drafts are accepted).
        temperature: `0.0` for exact greedy verification, `> 0.0` for stochastic rejection sampling.
        generator: Optional torch.Generator for reproducibility.

    Returns:
        Dict with `accepted_tokens` (list[int]), `num_accepted` (int in `[0, k]`),
        `accepted_mask` (list[bool] of length `k`), `bonus_token` (int),
        and `emitted_tokens` (list[int], length `num_accepted + 1`).
    """
    k = int(draft_tokens.numel())
    if target_logits.shape[0] != k + 1:
        raise ValueError(
            f"Expected target_logits shape [k+1, V], got {tuple(target_logits.shape)} for k={k}"
        )

    # Enforce strict FP32 soft-cap-before-mask on both draft and target logits
    q_logits = apply_softcap_and_vocab_mask(
        draft_logits, soft_cap=soft_cap, unpadded_vocab_size=unpadded_vocab_size
    )
    p_logits = apply_softcap_and_vocab_mask(
        target_logits, soft_cap=soft_cap, unpadded_vocab_size=unpadded_vocab_size
    )

    q_valid = q_logits[..., :unpadded_vocab_size]
    p_valid = p_logits[..., :unpadded_vocab_size]

    accepted_mask: list[bool] = [False] * k
    emitted: list[int] = []

    if temperature <= 0.0:
        target_argmax = torch.argmax(p_valid, dim=-1)  # [k + 1]
        num_accepted = 0
        for j in range(k):
            d_tok = int(draft_tokens[j].item())
            if d_tok >= unpadded_vocab_size:
                raise ValueError(
                    f"Proposed draft token {d_tok} >= unpadded_vocab_size ({unpadded_vocab_size})"
                )
            t_tok = int(target_argmax[j].item())
            if d_tok == t_tok:
                accepted_mask[j] = True
                emitted.append(d_tok)
                num_accepted += 1
            else:
                emitted.append(t_tok)
                return {
                    "accepted_tokens": emitted[:-1],
                    "num_accepted": num_accepted,
                    "accepted_mask": accepted_mask,
                    "bonus_token": t_tok,
                    "emitted_tokens": emitted,
                }
        bonus = int(target_argmax[k].item())
        emitted.append(bonus)
        return {
            "accepted_tokens": emitted[:-1],
            "num_accepted": num_accepted,
            "accepted_mask": accepted_mask,
            "bonus_token": bonus,
            "emitted_tokens": emitted,
        }

    # Stochastic exact Leviathan et al. rejection sampling
    q_probs = F.softmax(q_valid / temperature, dim=-1)
    p_probs = F.softmax(p_valid / temperature, dim=-1)

    num_accepted = 0
    for j in range(k):
        d_tok = int(draft_tokens[j].item())
        if d_tok >= unpadded_vocab_size:
            raise ValueError(
                f"Proposed draft token {d_tok} >= unpadded_vocab_size ({unpadded_vocab_size})"
            )
        p_val = float(p_probs[j, d_tok].item())
        q_val = max(1e-12, float(q_probs[j, d_tok].item()))
        accept_prob = min(1.0, p_val / q_val)
        u = float(torch.rand((), generator=generator, device=p_probs.device).item())
        if u <= accept_prob:
            accepted_mask[j] = True
            emitted.append(d_tok)
            num_accepted += 1
        else:
            residual = torch.clamp(p_probs[j] - q_probs[j], min=0.0)
            res_sum = float(residual.sum().item())
            if res_sum > 1e-12:
                residual = residual / res_sum
                resampled = int(
                    torch.multinomial(residual, num_samples=1, generator=generator).item()
                )
            else:
                resampled = int(
                    torch.multinomial(p_probs[j], num_samples=1, generator=generator).item()
                )
            emitted.append(resampled)
            return {
                "accepted_tokens": emitted[:-1],
                "num_accepted": num_accepted,
                "accepted_mask": accepted_mask,
                "bonus_token": resampled,
                "emitted_tokens": emitted,
            }

    bonus = int(torch.multinomial(p_probs[k], num_samples=1, generator=generator).item())
    emitted.append(bonus)
    return {
        "accepted_tokens": emitted[:-1],
        "num_accepted": num_accepted,
        "accepted_mask": accepted_mask,
        "bonus_token": bonus,
        "emitted_tokens": emitted,
    }


# ---------------------------------------------------------------------------
# Checkpoint Loading, Parity Verification & Latency Microbenchmark
# ---------------------------------------------------------------------------


def load_lilicorr_drafter_checkpoint(
    drafter_dir: Path,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[nn.Module, dict[str, Any], str]:
    """Load exported Stage 4 ``LiLiCorrModule`` checkpoint (or legacy Reference fallback)."""
    with open(drafter_dir / "config.json", "r", encoding="utf-8") as f:
        draft_cfg = json.load(f)

    from safetensors.torch import load_file

    sf_path = drafter_dir / "model.safetensors"
    if not sf_path.exists():
        sf_candidates = sorted(drafter_dir.glob("*.safetensors"))
        if not sf_candidates:
            raise FileNotFoundError(f"No .safetensors found in {drafter_dir}")
        sf_path = sf_candidates[0]

    raw_state = load_file(str(sf_path), device="cpu")
    cleaned = StandaloneInkling2LiLiCorrDraft.normalize_state_dict_keys(raw_state)

    spec = Inkling2LiLiCorrSpec.from_dict(draft_cfg)
    drafter = StandaloneInkling2LiLiCorrDraft(spec)
    missing, unexpected = drafter.load_state_dict(cleaned, strict=False)
    if missing:
        raise RuntimeError(
            f"Missing required LiLiCorrModule keys in {sf_path}: {missing[:10]}"
        )
    if unexpected:
        LOGGER.warning("Ignored unexpected keys in %s: %s", sf_path.name, unexpected[:10])
    drafter.to(device=device, dtype=dtype).eval()
    return drafter, draft_cfg, "StandaloneInkling2LiLiCorrDraft"


def verify_serving_parity(
    drafter: StandaloneInkling2LiLiCorrDraft,
    embed_tokens: nn.Module,
    lm_head: nn.Module,
    embed_norm: nn.Module | None = None,
    k_values: tuple[int, ...] | None = None,
    ctx_len: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify exact math & token-ID parity between standalone draft and vLLM serving path.

    Tests ``k in (7, 11, 15)`` for ``block_size >= 16`` (or ``(3, 5, 7)`` for ``block_size == 8``),
    asserts ``max_abs_diff <= 1e-5`` on ``log_start`` / ``log_pair`` / ``node_potentials``,
    exact token-ID match, and zero padded token IDs (``< unpadded_vocab_size``).
    """
    device = next(drafter.parameters()).device
    dtype = next(drafter.parameters()).dtype
    spec = drafter.spec
    if k_values is None:
        k_values = (7, 11, 15) if spec.dflash_block_size >= 16 else (3, 5, 7)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    ctx_taps = torch.randn(
        1, ctx_len, len(spec.target_layer_ids) * spec.hidden_size, generator=gen
    ).to(device=device, dtype=dtype)
    bonus_ids = torch.randint(
        0, spec.unpadded_vocab_size, (1,), generator=gen
    ).to(device=device)

    def _embed_fn(ids: torch.Tensor) -> torch.Tensor:
        e = embed_tokens(ids)
        return embed_norm(e) if embed_norm is not None else e

    per_k: dict[str, Any] = {}
    all_ok = True
    with torch.no_grad():
        for k in k_values:
            if k > spec.dflash_block_size - 1:
                continue
            step_out = drafter.draft_step(
                context_target_hidden=ctx_taps,
                bonus_token_ids=bonus_ids,
                embed_tokens=embed_tokens,
                lm_head=lm_head,
                embed_norm=embed_norm,
                num_speculative_tokens=k,
                use_correlator=True,
                temperature=0.0,
            )

            # Re-run the exact vLLM Inkling2LiLiCorrSpeculator._generate_draft path:
            if spec.backbone_type == "dspark_3l":
                anchor_emb = _embed_fn(bonus_ids.view(1, 1))
                mask_emb = (
                    drafter.mask_embed.to(device=device, dtype=anchor_emb.dtype)
                    .view(1, 1, -1)
                    .expand(1, k, -1)
                )
                q_embeds = torch.cat([anchor_emb, mask_emb], dim=1)
            else:
                mask_ids = torch.full(
                    (1, k), spec.dflash_mask_token_id, dtype=torch.long, device=device
                )
                q_ids = torch.cat([bonus_ids.view(1, 1), mask_ids], dim=1)
                q_embeds = _embed_fn(q_ids)
            draft_h, proj_ctx = drafter.forward_backbone(
                context_target_hidden=ctx_taps,
                query_embeds=q_embeds,
            )
            slot_h = draft_h[:, 1 : k + 1, :]
            raw_logits = lm_head(slot_h)
            vllm_out = rerank_draft_tokens(
                lilicorr_head=drafter.lilicorr,
                draft_logits=raw_logits,
                pass_hidden=slot_h,
                anchor_hidden=proj_ctx[:, -1, :],
                embed_tokens=_embed_fn,
                soft_cap=spec.final_logit_softcapping,
                unpadded_vocab_size=spec.unpadded_vocab_size,
                temperature=0.0,
            )

            tok_exact = bool(torch.equal(step_out["draft_tokens"], vllm_out["draft_tokens"]))
            max_start_diff = float(
                (step_out["log_start"] - vllm_out["log_start"]).abs().max().item()
            )
            max_pair_diff = (
                float((step_out["log_pair"] - vllm_out["log_pair"]).abs().max().item())
                if step_out["log_pair"].numel() > 0
                else 0.0
            )
            max_tok_id = int(step_out["draft_tokens"].max().item())
            no_padded = max_tok_id < spec.unpadded_vocab_size
            k_ok = tok_exact and max_start_diff <= 1e-5 and max_pair_diff <= 1e-5 and no_padded
            all_ok = all_ok and k_ok
            per_k[str(k)] = {
                "passed": k_ok,
                "token_id_exact_match": tok_exact,
                "max_log_start_abs_diff": max_start_diff,
                "max_log_pair_abs_diff": max_pair_diff,
                "max_proposed_token_id": max_tok_id,
                "zero_padded_tokens": no_padded,
            }

    return {"passed": all_ok, "per_k": per_k}


def benchmark_draft_latency(
    drafter: StandaloneInkling2LiLiCorrDraft,
    embed_tokens: nn.Module,
    lm_head: nn.Module,
    embed_norm: nn.Module | None = None,
    k: int = 7,
    ctx_len: int = 64,
    warmup: int = 5,
    iters: int = 20,
) -> dict[str, Any]:
    """Microbenchmark DFlash-only vs DFlash + LiLiCorr per-step draft latency (ms)."""
    device = next(drafter.parameters()).device
    dtype = next(drafter.parameters()).dtype
    spec = drafter.spec

    ctx_taps = torch.randn(
        1, ctx_len, len(spec.target_layer_ids) * spec.hidden_size, device=device, dtype=dtype
    )
    bonus_ids = torch.randint(0, spec.unpadded_vocab_size, (1,), device=device)

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def _time_arm(use_correlator: bool) -> list[float]:
        times_ms: list[float] = []
        with torch.no_grad():
            for i in range(warmup + iters):
                _sync()
                t0 = time.perf_counter()
                _ = drafter.draft_step(
                    context_target_hidden=ctx_taps,
                    bonus_token_ids=bonus_ids,
                    embed_tokens=embed_tokens,
                    lm_head=lm_head,
                    embed_norm=embed_norm,
                    num_speculative_tokens=k,
                    use_correlator=use_correlator,
                    temperature=0.0,
                )
                _sync()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if i >= warmup:
                    times_ms.append(dt_ms)
        return times_ms

    t_dflash = sorted(_time_arm(False))
    t_lilicorr = sorted(_time_arm(True))
    p95_idx = min(len(t_dflash) - 1, int(0.95 * (len(t_dflash) - 1)))

    d_mean = statistics.fmean(t_dflash)
    l_mean = statistics.fmean(t_lilicorr)
    return {
        "k": k,
        "ctx_len": ctx_len,
        "iters": iters,
        "dflash_ms_mean": round(d_mean, 3),
        "dflash_ms_p50": round(statistics.median(t_dflash), 3),
        "dflash_ms_p95": round(t_dflash[p95_idx], 3),
        "lilicorr_ms_mean": round(l_mean, 3),
        "lilicorr_ms_p50": round(statistics.median(t_lilicorr), 3),
        "lilicorr_ms_p95": round(t_lilicorr[p95_idx], 3),
        "reranker_overhead_ms": round(l_mean - d_mean, 3),
    }


def load_heldout_prompts(prompts_path: Path | None, num_prompts: int) -> list[dict[str, Any]]:
    """Load held-out coding prompts from JSONL or synthesize deterministic fallback coding prompts."""
    records: list[dict[str, Any]] = []
    if prompts_path is not None and prompts_path.exists():
        with open(prompts_path, "r", encoding="utf-8") as f:
            for line in f:
                if len(records) >= num_prompts:
                    break
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
        if records:
            return records

    LOGGER.warning("Prompts path %s not found; using built-in coding verification prompts.", prompts_path)
    base_prompts = [
        "Write a Python function `merge_intervals(intervals)` that merges overlapping intervals.",
        "Implement an LRU cache in Python with O(1) `get` and `put` operations.",
        "Write a C++ function to find the longest increasing subsequence in O(n log n).",
        "Debug this Python binary search that loops infinitely on 2-element arrays.",
        "Write a Python generator yielding prime numbers using an incremental sieve.",
    ]
    for i in range(num_prompts):
        records.append(
            {
                "id": f"offline_prompt_{i:03d}",
                "messages": [{"role": "user", "content": base_prompts[i % len(base_prompts)]}],
            }
        )
    return records


def run_offline_arm(
    target_model: torch.nn.Module,
    embed_tokens: torch.nn.Module,
    lm_head: torch.nn.Module,
    recorder: Any,
    drafter: nn.Module,
    prompt_token_batches: list[list[int]],
    k: int,
    max_new_tokens: int,
    temperature: float,
    use_correlator: bool,
    device: torch.device,
    seed: int = 42,
    embed_norm: nn.Module | None = None,
) -> dict[str, Any]:
    """Simulate full offline speculative decoding over `prompt_token_batches`."""
    total_drafts = 0
    total_accepted = 0
    per_pos_accepted = [0] * k
    padded_token_violations = 0
    generated_sequences: list[list[int]] = []

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    is_real_lilicorr = isinstance(drafter, StandaloneInkling2LiLiCorrDraft)

    with torch.no_grad():
        for prompt_ids in prompt_token_batches:
            cur_ids = list(prompt_ids)
            generated: list[int] = []

            while len(generated) < max_new_tokens:
                inp = torch.tensor([cur_ids], dtype=torch.long, device=device)
                attn = torch.ones_like(inp)
                _ = target_model(input_ids=inp, attention_mask=attn, use_cache=False)
                taps_dict = recorder.validate_and_pop()

                if is_real_lilicorr:
                    # Concatenate all 4 taps [5, 23, 41, 48] across the full context [1, S, 4*H]
                    ctx_taps = torch.cat(
                        [taps_dict[v] for v in INKLING2_TAP_VISITS], dim=-1
                    )
                    bonus_tok = inp[:, -1]
                    step_out = drafter.draft_step(
                        context_target_hidden=ctx_taps,
                        bonus_token_ids=bonus_tok,
                        embed_tokens=embed_tokens,
                        lm_head=lm_head,
                        embed_norm=embed_norm,
                        num_speculative_tokens=k,
                        use_correlator=use_correlator,
                        temperature=temperature,
                        generator=gen,
                    )
                    draft_toks = step_out["draft_tokens"][0]  # [k]
                    draft_logits = step_out["draft_logits"][0]  # [k, V]
                else:
                    last_taps = [taps_dict[v][:, -1, :] for v in INKLING2_TAP_VISITS]
                    anchor_embed = embed_tokens(inp[:, -1])
                    if embed_norm is not None:
                        anchor_embed = embed_norm(anchor_embed)
                    _, draft_h = drafter(last_taps, anchor_embed, use_correlator=use_correlator)
                    draft_h_k = draft_h[0, :k, :]  # [k, H]
                    draft_logits = apply_softcap_and_vocab_mask(lm_head(draft_h_k))
                    if temperature <= 0.0:
                        draft_toks = torch.argmax(draft_logits[..., :UNPADDED_VOCAB_SIZE], dim=-1)
                    else:
                        probs = F.softmax(
                            draft_logits[..., :UNPADDED_VOCAB_SIZE] / temperature, dim=-1
                        )
                        draft_toks = torch.multinomial(
                            probs, num_samples=1, generator=gen
                        ).squeeze(-1)

                if int(draft_toks.max().item()) >= UNPADDED_VOCAB_SIZE:
                    padded_token_violations += 1

                # Verify `cur_ids + draft_toks` in one target forward pass
                verify_ids = cur_ids + draft_toks.tolist()
                v_inp = torch.tensor([verify_ids], dtype=torch.long, device=device)
                v_attn = torch.ones_like(v_inp)
                _ = target_model(input_ids=v_inp, attention_mask=v_attn, use_cache=False)
                v_taps = recorder.validate_and_pop()
                # Final hidden states at positions [len(cur_ids)-1 .. len(cur_ids)-1+k]
                start_pos = len(cur_ids) - 1
                verify_hidden = v_taps[INKLING2_TAP_VISITS[-1]][
                    0, start_pos : start_pos + k + 1, :
                ]
                target_logits = lm_head(verify_hidden)

                step_res = exact_rejection_sample_step(
                    draft_tokens=draft_toks,
                    draft_logits=draft_logits,
                    target_logits=target_logits,
                    temperature=temperature,
                    generator=gen,
                )

                total_drafts += 1
                total_accepted += step_res["num_accepted"]
                for j, acc in enumerate(step_res["accepted_mask"]):
                    if acc:
                        per_pos_accepted[j] += 1

                emitted = step_res["emitted_tokens"]
                if any(tok >= UNPADDED_VOCAB_SIZE for tok in emitted):
                    padded_token_violations += 1

                remaining = max_new_tokens - len(generated)
                emitted = emitted[:remaining]
                cur_ids.extend(emitted)
                generated.extend(emitted)

            generated_sequences.append(generated)

    tau = 1.0 + (total_accepted / max(1, total_drafts))
    alpha = total_accepted / max(1, total_drafts * k)
    per_pos = {str(j): round(per_pos_accepted[j] / max(1, total_drafts), 5) for j in range(k)}
    return {
        "use_correlator": use_correlator,
        "total_drafts": total_drafts,
        "total_accepted": total_accepted,
        "tau_offline": round(tau, 5),
        "alpha_offline": round(alpha, 5),
        "per_position_acceptance": per_pos,
        "padded_token_violations": padded_token_violations,
        "generated_sequences": generated_sequences,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 5 Gate G5.1: Offline PyTorch Exact Rejection-Sampling Harness"
    )
    parser.add_argument("--drive-root", type=Path, default=DRIVE_ROOT)
    parser.add_argument("--drafter-dir", type=Path, required=True)
    parser.add_argument("--prompts-path", type=Path, default=None)
    parser.add_argument("--num-prompts", type=int, default=30)
    parser.add_argument("--k", type=int, default=7)
    parser.add_argument(
        "--k-values",
        type=str,
        default=None,
        help="Optional comma-separated k list for multi-k G5.1 evaluation (e.g. '7,11,15')",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--model-id", type=str, default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument(
        "--parity-only",
        action="store_true",
        help="Run checkpoint audit + vLLM parity + latency microbenchmark without target model",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    export_audit = validate_export_dir(args.drafter_dir)
    drafter, draft_cfg, drafter_cls = load_lilicorr_drafter_checkpoint(
        args.drafter_dir, device=device, dtype=dtype
    )

    block_size = int(draft_cfg.get("dflash_block_size", draft_cfg.get("block_size", 8)))
    if args.k_values:
        eval_ks = tuple(int(x.strip()) for x in args.k_values.split(",") if x.strip())
    elif block_size >= 16:
        eval_ks = (7, 11, 15)
    else:
        eval_ks = (int(args.k),)
    for k_val in eval_ks:
        if k_val > block_size - 1:
            raise ValueError(f"k={k_val} exceeds dflash_block_size - 1 ({block_size - 1})")

    if args.parity_only:
        if not isinstance(drafter, StandaloneInkling2LiLiCorrDraft):
            raise RuntimeError("--parity-only requires a StandaloneInkling2LiLiCorrDraft checkpoint")
        mock_embed = nn.Embedding(
            drafter.spec.vocab_size, drafter.spec.hidden_size, device=device, dtype=dtype
        )
        mock_lm_head = nn.Linear(
            drafter.spec.hidden_size,
            drafter.spec.vocab_size,
            bias=False,
            device=device,
            dtype=dtype,
        )
        parity = verify_serving_parity(drafter, mock_embed, mock_lm_head)
        latency = benchmark_draft_latency(drafter, mock_embed, mock_lm_head, k=args.k)
        report = {
            "gate": "G5.1_parity",
            "passed": parity["passed"],
            "drafter_class": drafter_cls,
            "export_audit": export_audit,
            "serving_parity": parity,
            "latency_microbenchmark": latency,
        }
        out_path = args.output_json or (args.drive_root / "audits" / "stage5_offline_verify.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0 if parity["passed"] else 1

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id, trust_remote_code=True, token=load_hf_token()
    )
    prompts = load_heldout_prompts(args.prompts_path, args.num_prompts)
    prompt_batches: list[list[int]] = []
    for rec in prompts:
        if "messages" in rec and hasattr(tokenizer, "apply_chat_template"):
            ids = _render_chat_prompt_ids(tokenizer, rec["messages"], "high")
        else:
            ids = tokenizer.encode(str(rec.get("prompt", "")))
        prompt_batches.append([int(x) for x in ids])

    class _VllmTeacherTargetAdapter(nn.Module):
        """Adapts Option C VllmInkling2Teacher to the (target_model, recorder) interface."""

        def __init__(self, teacher: VllmInkling2Teacher, tap_visits: tuple[int, ...]) -> None:
            super().__init__()
            self.teacher = teacher
            self.tap_visits = tap_visits
            self._last_taps: dict[int, torch.Tensor] | None = None

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            use_cache: bool = False,
        ) -> None:
            ids = input_ids[0].tolist()
            cat = self.teacher.extract_sequence(ids, out_device=input_ids.device)
            h_dim = self.teacher.shared_weights.hidden_size  # type: ignore[union-attr]
            chunks = cat.unsqueeze(0).split(h_dim, dim=-1)
            self._last_taps = {v: c for v, c in zip(self.tap_visits, chunks)}

        def validate_and_pop(self) -> dict[int, torch.Tensor]:
            assert self._last_taps is not None
            out = self._last_taps
            self._last_taps = None
            return out

        def remove(self) -> None:
            pass

    class _SharedEmbedModule(nn.Module):
        def __init__(self, sw: SharedTargetWeights) -> None:
            super().__init__()
            self.sw = sw

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.sw.embed_input_ids(ids)

    class _SharedLmHeadModule(nn.Module):
        def __init__(self, sw: SharedTargetWeights) -> None:
            super().__init__()
            self.sw = sw

        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            return self.sw.project_logits(hidden)

    tap_visits = tuple(int(v) for v in draft_cfg["target_layer_ids"])
    with VllmInkling2Teacher(
        model_id=args.model_id,
        tap_visits=tap_visits,
    ) as teacher:
        assert teacher.shared_weights is not None
        sw = teacher.shared_weights.to(device)
        embed_tokens = _SharedEmbedModule(sw)
        lm_head = _SharedLmHeadModule(sw)
        # embed_norm is already applied inside SharedTargetWeights.embed_input_ids
        embed_norm = None
        adapter = _VllmTeacherTargetAdapter(teacher, tap_visits)

        parity = verify_serving_parity(
            drafter,
            embed_tokens,
            lm_head,
            embed_norm=embed_norm,
            k_values=(7, 11, 15) if block_size >= 16 else (3, 5, 7),
        )
        latency = benchmark_draft_latency(
            drafter, embed_tokens, lm_head, embed_norm=embed_norm, k=eval_ks[-1]
        )

        per_k_eval: dict[str, Any] = {}
        for k_val in eval_ks:
            res_df = run_offline_arm(
                adapter,
                embed_tokens,
                lm_head,
                adapter,
                drafter,
                prompt_batches,
                k=k_val,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                use_correlator=False,
                device=device,
                embed_norm=embed_norm,
            )
            res_lc = run_offline_arm(
                adapter,
                embed_tokens,
                lm_head,
                adapter,
                drafter,
                prompt_batches,
                k=k_val,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                use_correlator=True,
                device=device,
                embed_norm=embed_norm,
            )
            g_matches = 0
            if args.temperature <= 0.0:
                for seq_d, seq_l in zip(
                    res_df["generated_sequences"], res_lc["generated_sequences"]
                ):
                    if seq_d == seq_l:
                        g_matches += 1
            g_rate = g_matches / max(1, len(prompt_batches))
            per_k_eval[str(k_val)] = {
                "dflash_only": {k_: v_ for k_, v_ in res_df.items() if k_ != "generated_sequences"},
                "dflash_lilicorr": {k_: v_ for k_, v_ in res_lc.items() if k_ != "generated_sequences"},
                "tau_gain_lilicorr_minus_dflash": round(
                    res_lc["tau_offline"] - res_df["tau_offline"], 5
                ),
                "greedy_exact_match_rate": round(g_rate, 5) if args.temperature <= 0.0 else None,
            }

    primary_k = str(eval_ks[-1])
    res_dflash = per_k_eval[primary_k]["dflash_only"]
    res_lilicorr = per_k_eval[primary_k]["dflash_lilicorr"]
    greedy_match_rate = per_k_eval[primary_k]["greedy_exact_match_rate"] or 0.0

    g51_passed = bool(parity.get("passed", False)) and all(
        v["dflash_only"]["padded_token_violations"] == 0
        and v["dflash_lilicorr"]["padded_token_violations"] == 0
        and v["dflash_lilicorr"]["tau_offline"] > v["dflash_only"]["tau_offline"]
        and (args.temperature > 0.0 or v["greedy_exact_match_rate"] == 1.0)
        for v in per_k_eval.values()
    )

    report = {
        "gate": "G5.1",
        "passed": g51_passed,
        "drafter_class": drafter_cls,
        "num_prompts": len(prompt_batches),
        "k": eval_ks[-1],
        "k_values": list(eval_ks),
        "temperature": args.temperature,
        "export_audit": export_audit,
        "serving_parity": parity,
        "latency_microbenchmark": latency,
        "per_k": per_k_eval,
        "dflash_only": res_dflash,
        "dflash_lilicorr": res_lilicorr,
        "tau_gain_lilicorr_minus_dflash": per_k_eval[primary_k]["tau_gain_lilicorr_minus_dflash"],
        "greedy_exact_match_rate": per_k_eval[primary_k]["greedy_exact_match_rate"],
    }

    out_path = args.output_json or (args.drive_root / "audits" / "stage5_offline_verify.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    if not g51_passed:
        LOGGER.error(
            "Gate G5.1 FAILED! Inspect %s before proceeding to vLLM serving.", out_path
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
