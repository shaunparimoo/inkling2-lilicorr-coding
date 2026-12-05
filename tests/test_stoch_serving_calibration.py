"""Unit tests for lossless stochastic serving calibration, full-vocab p0, and exact TVD oracle."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from patches.vllm_inkling2_lilicorr import (
    apply_softcap_and_vocab_mask,
    apply_stochastic_factor_calibration,
    compact_sample_and_write_draft_logits,
    compact_sample_and_write_draft_logits_torch,
    get_stoch_serving_config,
    greedy_commit_lattice_path,
    sample_full_vocab_p0_and_write_draft_logits,
    scatter_lattice_conditional_logits,
)
from src.diagnose_stoch_gap import rao_blackwell_chain_acceptance
from src.offline_verify import exact_rejection_sample_step


def test_default_stoch_serving_config_is_identity() -> None:
    keys = [
        "LILICORR_FULL_VOCAB_P0",
        "LILICORR_STOCH_P0_SCALE",
        "LILICORR_STOCH_START_SCALE",
        "LILICORR_STOCH_PAIR_SCALE",
        "LILICORR_STOCH_BACKBONE_BLEND",
    ]
    saved = {k: os.environ.pop(k, None) for k in keys}
    try:
        cfg = get_stoch_serving_config()
        assert cfg == {
            "full_vocab_p0": False,
            "p0_scale": 1.0,
            "start_scale": 1.0,
            "pair_scale": 1.0,
            "backbone_blend": 0.0,
        }
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def test_greedy_invariance_and_stoch_to_greedy_cache_reuse() -> None:
    """Greedy T=0.0 must stay bit-for-bit identical even with all stoch knobs enabled,
    including after reusing a cache row previously populated with full-vocab T=1.0 logits."""
    torch.manual_seed(11)
    max_reqs, num_reqs, n_spec, topk, vocab, unpadded = 4, 2, 7, 8, 256, 240
    draft_logits = torch.full((max_reqs, n_spec, vocab), float("-inf"), dtype=torch.float32)
    prev_cand_ids = torch.zeros((max_reqs, n_spec, topk), dtype=torch.int64)
    row_mapping = torch.tensor([2, 0, 3, 1], dtype=torch.int64)
    idx_map = torch.tensor([[0] * n_spec, [1] * n_spec], dtype=torch.int64)
    sample_pos = torch.arange(5, 5 + n_spec, dtype=torch.int64).unsqueeze(0).expand(num_reqs, n_spec).contiguous()
    seeds = torch.tensor([11, 22, 33, 44], dtype=torch.int64)
    draft_tokens = torch.zeros((max_reqs, n_spec), dtype=torch.int64)

    # Step 1: req 0 is T=1.0 (full-vocab p0 writes all 240 valid entries!), req 1 is T=0.0
    temp1 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    raw_p0 = torch.randn(num_reqs, vocab) * 4.0
    raw_p0[:, unpadded:] = 999.0  # poisoned padded columns
    log_start = torch.randn(num_reqs, topk) * 2.5
    log_pair = torch.randn(num_reqs, n_spec - 1, topk, topk) * 2.5
    cand_lp = F.log_softmax(torch.randn(num_reqs, n_spec, topk), dim=-1)
    cand_ids = torch.stack(
        [torch.stack([torch.randperm(unpadded)[:topk] for _ in range(n_spec)]) for _ in range(num_reqs)]
    )

    eff_s, eff_p = apply_stochastic_factor_calibration(
        log_start=log_start,
        log_pair=log_pair,
        cand_log_probs=cand_lp,
        idx_map=idx_map,
        temperature=temp1,
        start_scale=2.0,
        pair_scale=1.75,
        backbone_blend=0.5,
    )
    # Greedy row (b=1) must be untouched bit-for-bit
    assert torch.equal(eff_s[1], log_start[1].float())
    assert torch.equal(eff_p[1], log_pair[1].float())
    # Stochastic row (b=0) must be calibrated
    assert torch.allclose(eff_s[0], 2.0 * log_start[0] + 0.5 * cand_lp[0, 0])
    assert torch.allclose(eff_p[0], 1.75 * log_pair[0] + 0.5 * cand_lp[0, 1:, None, :])

    p0_tok = sample_full_vocab_p0_and_write_draft_logits(
        raw_logits_p0=raw_p0,
        idx_map=idx_map,
        sample_pos=sample_pos,
        temperature=temp1,
        seeds=seeds,
        draft_logits_values=draft_logits,
        draft_logits_row_mapping=row_mapping,
        soft_cap=30.0,
        unpadded_vocab_size=unpadded,
        p0_scale=1.1,
        generator=torch.Generator().manual_seed(101),
    )
    compact_sample_and_write_draft_logits(
        log_start=eff_s,
        log_pair=eff_p,
        cand_ids=cand_ids,
        idx_map=idx_map,
        sample_pos=sample_pos,
        temperature=temp1,
        seeds=seeds,
        draft_tokens_out=draft_tokens,
        draft_logits_values=draft_logits,
        draft_logits_row_mapping=row_mapping,
        prev_cand_ids=prev_cand_ids,
        unpadded_vocab_size=unpadded,
        precomputed_p0_tok=p0_tok,
        cand_log_probs=cand_lp,
    )

    # Check stochastic row (req 0 -> cache_row 2): slot 0 has full-vocab capped*1.1, padded is -inf
    c_stoch = int(row_mapping[0].item())
    expected_p0 = apply_softcap_and_vocab_mask(raw_p0[0:1], soft_cap=30.0, unpadded_vocab_size=unpadded)[0]
    expected_p0 = torch.where(torch.isfinite(expected_p0), expected_p0 * 1.1, expected_p0)
    assert torch.allclose(draft_logits[c_stoch, 0], expected_p0, atol=1e-5)
    assert torch.isneginf(draft_logits[c_stoch, :, unpadded:]).all()
    assert int(draft_tokens[0, 0].item()) < unpadded

    # Check greedy row (req 1 -> cache_row 0): bit-for-bit identical to greedy reference
    ref_ids, _, ref_pots = greedy_commit_lattice_path(
        log_start=log_start[1:2], log_pair=log_pair[1:2], candidate_ids=cand_ids[1:2]
    )
    ref_dense = scatter_lattice_conditional_logits(
        candidate_ids=cand_ids[1:2],
        node_potentials=ref_pots,
        vocab_size=vocab,
        unpadded_vocab_size=unpadded,
    )[0]
    c_greedy = int(row_mapping[1].item())
    assert torch.equal(draft_tokens[1], ref_ids[0])
    assert torch.equal(draft_logits[c_greedy], ref_dense)

    # Step 2: Switch req 0 from T=1.0 -> T=0.0 on the SAME cache row (c_stoch = 2)!
    # Must have ZERO stale full-vocab entries left at slot 0.
    temp2 = torch.zeros(max_reqs, dtype=torch.float32)
    p0_tok2 = sample_full_vocab_p0_and_write_draft_logits(
        raw_logits_p0=raw_p0,
        idx_map=idx_map,
        sample_pos=sample_pos + 1,
        temperature=temp2,
        seeds=seeds,
        draft_logits_values=draft_logits,
        draft_logits_row_mapping=row_mapping,
        soft_cap=30.0,
        unpadded_vocab_size=unpadded,
        p0_scale=1.1,
    )
    compact_sample_and_write_draft_logits(
        log_start=log_start,
        log_pair=log_pair,
        cand_ids=cand_ids,
        idx_map=idx_map,
        sample_pos=sample_pos + 1,
        temperature=temp2,
        seeds=seeds,
        draft_tokens_out=draft_tokens,
        draft_logits_values=draft_logits,
        draft_logits_row_mapping=row_mapping,
        prev_cand_ids=prev_cand_ids,
        unpadded_vocab_size=unpadded,
        precomputed_p0_tok=p0_tok2,
        cand_log_probs=cand_lp,
    )
    ref_ids0, _, ref_pots0 = greedy_commit_lattice_path(
        log_start=log_start[0:1], log_pair=log_pair[0:1], candidate_ids=cand_ids[0:1]
    )
    ref_dense0 = scatter_lattice_conditional_logits(
        candidate_ids=cand_ids[0:1],
        node_potentials=ref_pots0,
        vocab_size=vocab,
        unpadded_vocab_size=unpadded,
    )[0]
    assert torch.equal(draft_tokens[0], ref_ids0[0])
    assert torch.equal(draft_logits[c_stoch], ref_dense0)


def test_full_vocab_p0_hit_and_miss_lossless_distributions() -> None:
    """Verify full-vocab p0 draws tokens outside top-K with exact probability, falls back to
    cand_log_probs at s=1 on miss, uses log_pair at s=1 on hit, and resumes log_pair at s>=2."""
    torch.manual_seed(77)
    n_draws = 6000
    n_spec, topk, vocab, unpadded = 3, 8, 32, 24
    temp_val = 1.0

    # Construct raw_p0 where tokens 0..7 have ~65% mass and tokens 8..23 have ~35% mass
    base_raw_p0 = torch.zeros(1, vocab)
    base_raw_p0[0, :topk] = torch.linspace(1.6, 0.9, topk)
    base_raw_p0[0, topk:unpadded] = 0.0
    base_raw_p0[0, unpadded:] = 500.0  # padded poison

    base_cids = torch.arange(topk, dtype=torch.int64).view(1, 1, topk).expand(1, n_spec, topk).contiguous()
    base_start = torch.randn(1, topk) * 1.2
    base_pair = torch.randn(1, n_spec - 1, topk, topk) * 1.5
    base_clp = F.log_softmax(torch.randn(1, n_spec, topk) * 1.3, dim=-1)

    idx_map = torch.zeros((n_draws, n_spec), dtype=torch.int64)
    sample_pos = torch.ones((n_draws, n_spec), dtype=torch.int64)
    temperature = torch.tensor([temp_val], dtype=torch.float32)
    seeds = torch.tensor([123], dtype=torch.int64)
    draft_tokens = torch.zeros((n_draws, n_spec), dtype=torch.int64)

    gen = torch.Generator().manual_seed(2026)
    p0_tok = sample_full_vocab_p0_and_write_draft_logits(
        raw_logits_p0=base_raw_p0.expand(n_draws, vocab),
        idx_map=idx_map,
        sample_pos=sample_pos,
        temperature=temperature,
        seeds=seeds,
        draft_logits_values=None,
        soft_cap=30.0,
        unpadded_vocab_size=unpadded,
        p0_scale=1.0,
        generator=gen,
    )
    pots = compact_sample_and_write_draft_logits_torch(
        log_start=base_start.expand(n_draws, topk),
        log_pair=base_pair.expand(n_draws, n_spec - 1, topk, topk),
        cand_ids=base_cids.expand(n_draws, n_spec, topk),
        idx_map=idx_map,
        temperature=temperature,
        draft_tokens_out=draft_tokens,
        draft_logits_values=None,
        unpadded_vocab_size=unpadded,
        generator=gen,
        precomputed_p0_tok=p0_tok,
        cand_log_probs=base_clp.expand(n_draws, n_spec, topk),
    )

    # 1. Zero padded tokens ever sampled
    assert int(draft_tokens.max().item()) < unpadded
    # 2. p0 empirical frequencies match full-vocab softmax across ALL 24 valid tokens
    expected_p0 = F.softmax(
        apply_softcap_and_vocab_mask(base_raw_p0, soft_cap=30.0, unpadded_vocab_size=unpadded)[0, :unpadded],
        dim=-1,
    )
    emp_p0 = torch.bincount(draft_tokens[:, 0], minlength=unpadded).float() / n_draws
    assert (emp_p0 - expected_p0).abs().max().item() < 0.02

    # 3. Split into p0-hit (tok0 < topk) vs p0-miss (tok0 >= topk)
    hit_mask = draft_tokens[:, 0] < topk
    miss_mask = ~hit_mask
    assert int(hit_mask.sum().item()) > 1000
    assert int(miss_mask.sum().item()) > 1000

    # On hit: s=1 potentials must equal base_pair[0, 0, tok0]
    expected_hit_s1 = base_pair[0, 0, draft_tokens[hit_mask, 0], :]
    assert torch.allclose(pots[hit_mask, 1, :], expected_hit_s1, atol=1e-6)
    # On miss: s=1 potentials must equal base_clp[0, 1] and empirical s=1 matches softmax(base_clp[0, 1])
    expected_miss_s1 = base_clp[0, 1].expand(int(miss_mask.sum().item()), topk)
    assert torch.allclose(pots[miss_mask, 1, :], expected_miss_s1, atol=1e-6)
    emp_miss_s1 = torch.bincount(draft_tokens[miss_mask, 1], minlength=topk).float() / miss_mask.sum()
    assert (emp_miss_s1 - F.softmax(base_clp[0, 1], dim=-1)).abs().max().item() < 0.03

    # On s=2: ALWAYS uses base_pair[0, 1, tok1] for BOTH hit and miss branches!
    expected_s2 = base_pair[0, 1, draft_tokens[:, 1], :]
    assert torch.allclose(pots[:, 2, :], expected_s2, atol=1e-6)


def test_rao_blackwell_chain_acceptance_matches_monte_carlo() -> None:
    """Verify exact unbiasedness of `rao_blackwell_chain_acceptance` against Monte Carlo
    `exact_rejection_sample_step` for both sparse K=8 and full-vocab p0."""
    torch.manual_seed(314)
    n_mc = 12000
    k_slots, topk, vocab = 3, 4, 10

    # Target distributions p_0, p_1, p_2 (independent per slot for clean MC ground truth)
    tgt_logits = torch.randn(k_slots, vocab) * 1.2
    tgt_probs_base = F.softmax(tgt_logits, dim=-1)  # [k, V]

    # Draft parameters
    cand_ids_base = torch.arange(topk, dtype=torch.int64).view(1, topk).expand(k_slots, topk).contiguous()
    cand_lp_base = F.log_softmax(torch.randn(k_slots, topk), dim=-1)
    log_start_base = torch.randn(topk) * 1.4
    log_pair_base = torch.randn(k_slots - 1, topk, topk) * 1.4
    p0_full_logits = torch.randn(vocab) * 1.2
    p0_full_probs_base = F.softmax(p0_full_logits, dim=-1)

    gen = torch.Generator().manual_seed(42)
    # Draw N_MC true trajectories from target
    true_y = torch.stack(
        [torch.multinomial(tgt_probs_base[s], n_mc, replacement=True, generator=gen) for s in range(k_slots)],
        dim=1,
    )  # [n_mc, k]

    # Check BOTH sparse K=8 and full_vocab_p0
    for use_full_p0 in (False, True):
        rb = rao_blackwell_chain_acceptance(
            target_probs=tgt_probs_base.unsqueeze(0).expand(n_mc, k_slots, vocab),
            true_tokens=true_y,
            cand_ids=cand_ids_base.unsqueeze(0).expand(n_mc, k_slots, topk),
            cand_log_probs=cand_lp_base.unsqueeze(0).expand(n_mc, k_slots, topk),
            log_start=log_start_base.unsqueeze(0).expand(n_mc, topk),
            log_pair=log_pair_base.unsqueeze(0).expand(n_mc, k_slots - 1, topk, topk),
            p0_full_probs=p0_full_probs_base.unsqueeze(0).expand(n_mc, vocab) if use_full_p0 else None,
            temperature=1.0,
        )

        # Direct Monte Carlo simulation of exact Leviathan rejection sampling
        mc_acc = [0] * k_slots
        for _ in range(5000):
            if use_full_p0:
                q0 = p0_full_probs_base
                tok0 = int(torch.multinomial(q0, 1, generator=gen).item())
                prev_k = tok0 if tok0 < topk else -1
            else:
                q0 = torch.zeros(vocab)
                q0[:topk] = F.softmax(log_start_base, dim=-1)
                tok0 = int(torch.multinomial(q0, 1, generator=gen).item())
                prev_k = tok0

            # Slot 0 accept check
            if float(torch.rand((), generator=gen).item()) > min(
                1.0, float(tgt_probs_base[0, tok0].item()) / max(1e-12, float(q0[tok0].item()))
            ):
                continue
            mc_acc[0] += 1

            for s in range(1, k_slots):
                if s == 1 and use_full_p0 and prev_k < 0:
                    node = cand_lp_base[1]
                else:
                    node = log_pair_base[s - 1, prev_k]
                qs = torch.zeros(vocab)
                qs[:topk] = F.softmax(node, dim=-1)
                tok_s = int(torch.multinomial(qs, 1, generator=gen).item())
                prev_k = tok_s
                if float(torch.rand((), generator=gen).item()) > min(
                    1.0, float(tgt_probs_base[s, tok_s].item()) / max(1e-12, float(qs[tok_s].item()))
                ):
                    break
                mc_acc[s] += 1

        mc_per_pos = [x / 5000.0 for x in mc_acc]
        mc_tau = 1.0 + sum(mc_per_pos)
        assert abs(rb["tau"] - mc_tau) < 0.045, f"full_p0={use_full_p0}: rb={rb['tau']} vs mc={mc_tau}"
        for s in range(k_slots):
            assert abs(rb["per_pos"][s] - mc_per_pos[s]) < 0.025
