"""Unit tests for compact K=8 serving-loop optimization (CPU + optional CUDA)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from patches.vllm_inkling2_lilicorr import (
    LiLiCorrHead,
    apply_softcap_and_vocab_mask,
    compact_sample_and_write_draft_logits,
    compact_sample_and_write_draft_logits_torch,
    extract_softcapped_topk_logprobs,
    greedy_commit_lattice_path,
    rerank_draft_tokens,
    scatter_lattice_conditional_logits,
)


def test_extract_softcapped_topk_matches_reference_and_blocks_padding() -> None:
    torch.manual_seed(0)
    bsz, n_slots, vocab, unpadded, topk = 2, 11, 4096, 3900, 8
    raw = torch.randn(bsz, n_slots, vocab, dtype=torch.bfloat16) * 15.0
    # Poison padded columns with massive logits to prove soft-cap-before-mask blocks them
    raw[..., unpadded:] = 1000.0

    capped = apply_softcap_and_vocab_mask(raw, soft_cap=30.0, unpadded_vocab_size=unpadded)
    valid = capped[..., :unpadded]
    ref_vals, ref_ids = torch.topk(valid, k=topk, dim=-1)
    ref_lp = ref_vals - torch.logsumexp(valid, dim=-1, keepdim=True)

    fast_lp, fast_ids = extract_softcapped_topk_logprobs(
        raw, soft_cap=30.0, unpadded_vocab_size=unpadded, topk=topk, use_fast=True
    )

    assert torch.equal(fast_ids, ref_ids)
    assert int(fast_ids.max().item()) < unpadded
    assert torch.allclose(fast_lp, ref_lp, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("n_slots", [7, 11, 15])
@pytest.mark.parametrize("bsz", [1, 3])
def test_lilicorr_head_fast_vs_legacy_parity(n_slots: int, bsz: int) -> None:
    torch.manual_seed(123 + n_slots + bsz)
    vocab, unpadded, hidden, topk = 256, 240, 64, 8
    head = LiLiCorrHead(
        model_hidden_size=hidden,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        mlp_ratio=2.0,
        block_size=16,
        candidate_topk=topk,
        factor_dim=32,
    ).eval()
    embed = nn.Embedding(vocab, hidden)

    raw_logits = torch.randn(bsz, n_slots, vocab) * 8.0
    raw_logits[..., unpadded:] = 500.0
    pass_hidden = torch.randn(bsz, n_slots, hidden)
    anchor_hidden = torch.randn(bsz, hidden)

    old_env = os.environ.get("LILICORR_FAST_SERVING")
    try:
        os.environ["LILICORR_FAST_SERVING"] = "0"
        ref = rerank_draft_tokens(
            lilicorr_head=head,
            draft_logits=raw_logits,
            pass_hidden=pass_hidden,
            anchor_hidden=anchor_hidden,
            embed_tokens=embed,
            soft_cap=30.0,
            unpadded_vocab_size=unpadded,
            temperature=0.0,
            commit_path=True,
            return_capped_logits=True,
        )

        os.environ["LILICORR_FAST_SERVING"] = "1"
        head.prepare_inference_cache(
            n_slots=n_slots, topk=topk, device=raw_logits.device, dtype=raw_logits.dtype
        )
        fast = rerank_draft_tokens(
            lilicorr_head=head,
            draft_logits=raw_logits,
            pass_hidden=pass_hidden,
            anchor_hidden=anchor_hidden,
            embed_tokens=embed,
            soft_cap=30.0,
            unpadded_vocab_size=unpadded,
            temperature=0.0,
            commit_path=True,
            return_capped_logits=False,
        )
    finally:
        if old_env is None:
            os.environ.pop("LILICORR_FAST_SERVING", None)
        else:
            os.environ["LILICORR_FAST_SERVING"] = old_env

    assert "capped_logits" not in fast
    assert torch.equal(fast["candidate_ids"], ref["candidate_ids"])
    assert torch.equal(fast["draft_tokens"], ref["draft_tokens"])
    assert torch.allclose(fast["log_start"], ref["log_start"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(fast["log_pair"], ref["log_pair"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(
        fast["node_potentials"], ref["node_potentials"], atol=1e-5, rtol=1e-5
    )


def test_compact_k8_greedy_and_sparse_cache_invariants_multi_step() -> None:
    torch.manual_seed(7)
    max_reqs, num_reqs, n_spec, topk, vocab, unpadded = 6, 3, 11, 8, 512, 480

    draft_logits = torch.full((max_reqs, n_spec, vocab), float("-inf"), dtype=torch.float32)
    prev_cand_ids = torch.zeros((max_reqs, n_spec, topk), dtype=torch.int64)
    row_mapping = torch.tensor([2, 0, 5, 1, 4, 3], dtype=torch.int64)
    # Row 0 -> req 1, Row 1 -> inert (-1), Row 2 -> req 4
    idx_map = torch.tensor(
        [[1] * n_spec, [-1] * n_spec, [4] * n_spec], dtype=torch.int64
    )
    temperature = torch.zeros(max_reqs, dtype=torch.float32)
    seeds = torch.arange(max_reqs, dtype=torch.int64) + 100
    sample_pos = torch.arange(10, 10 + n_spec, dtype=torch.int64).unsqueeze(0).expand(num_reqs, n_spec).contiguous()
    draft_tokens = torch.zeros((max_reqs, n_spec), dtype=torch.int64)

    # Run 3 consecutive decode steps with partially overlapping candidate sets
    for step in range(3):
        log_start = torch.randn(num_reqs, topk) * 3.0
        log_pair = torch.randn(num_reqs, n_spec - 1, topk, topk) * 3.0
        # Distinct candidate IDs per slot in [0, unpadded)
        cand_ids = torch.stack(
            [
                torch.stack([torch.randperm(unpadded)[:topk] for _ in range(n_spec)])
                for _ in range(num_reqs)
            ]
        )

        ref_ids, _, ref_pots = greedy_commit_lattice_path(
            log_start=log_start, log_pair=log_pair, candidate_ids=cand_ids
        )
        ref_dense = scatter_lattice_conditional_logits(
            candidate_ids=cand_ids,
            node_potentials=ref_pots,
            vocab_size=vocab,
            unpadded_vocab_size=unpadded,
        )

        compact_sample_and_write_draft_logits(
            log_start=log_start,
            log_pair=log_pair,
            cand_ids=cand_ids,
            idx_map=idx_map,
            sample_pos=sample_pos + step,
            temperature=temperature,
            seeds=seeds,
            draft_tokens_out=draft_tokens,
            draft_logits_values=draft_logits,
            draft_logits_row_mapping=row_mapping,
            prev_cand_ids=prev_cand_ids,
            unpadded_vocab_size=unpadded,
        )

        assert torch.equal(draft_tokens[:num_reqs], ref_ids)
        # Active rows must match dense scatter bit-for-bit across all 512 vocab entries
        # (proving zero stale entries remain from previous step!)
        for b, req_id in ((0, 1), (2, 4)):
            c_row = int(row_mapping[req_id].item())
            assert torch.equal(draft_logits[c_row], ref_dense[b])
            # Padded region strictly -inf
            assert torch.isneginf(draft_logits[c_row, :, unpadded:]).all()
        # Unused cache rows remain strictly -inf
        for unused_row in (1, 2, 3, 5):
            assert torch.isneginf(draft_logits[unused_row]).all()


def test_compact_k8_stochastic_distribution_and_conditional_logits() -> None:
    torch.manual_seed(42)
    n_draws = 4000
    n_spec, topk, vocab, unpadded = 4, 8, 128, 120
    temp_val = 0.8

    base_start = torch.tensor([[2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0]])
    base_pair = torch.randn(1, n_spec - 1, topk, topk) * 1.5
    base_cids = torch.arange(topk, dtype=torch.int64).view(1, 1, topk).expand(1, n_spec, topk).contiguous()

    log_start = base_start.expand(n_draws, topk).contiguous()
    log_pair = base_pair.expand(n_draws, n_spec - 1, topk, topk).contiguous()
    cand_ids = base_cids.expand(n_draws, n_spec, topk).contiguous()
    idx_map = torch.zeros((n_draws, n_spec), dtype=torch.int64)
    temperature = torch.tensor([temp_val], dtype=torch.float32)
    draft_tokens = torch.zeros((n_draws, n_spec), dtype=torch.int64)

    gen = torch.Generator().manual_seed(999)
    pots = compact_sample_and_write_draft_logits_torch(
        log_start=log_start,
        log_pair=log_pair,
        cand_ids=cand_ids,
        idx_map=idx_map,
        temperature=temperature,
        draft_tokens_out=draft_tokens,
        draft_logits_values=None,
        unpadded_vocab_size=unpadded,
        generator=gen,
    )

    # 1. Slot 0 empirical frequencies match softmax(log_start / temp)
    expected_p0 = torch.softmax(base_start[0] / temp_val, dim=-1)
    counts0 = torch.bincount(draft_tokens[:, 0], minlength=topk).float() / n_draws
    assert (counts0 - expected_p0).abs().max().item() < 0.025

    # 2. Every slot s > 0 conditional potential matches log_pair[s-1, sampled_{s-1}, :]
    for s in range(1, n_spec):
        prev_picked = draft_tokens[:, s - 1]
        expected_pots = base_pair[0, s - 1, prev_picked, :]
        assert torch.allclose(pots[:, s, :], expected_pots, atol=1e-6)
