"""Unit tests for LC-v2 mixed short+long replay, differential Layer-1 LR, and trace generation flags."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generate_traces import check_trace_quality  # noqa: E402
from src.train_lilicorr import (  # noqa: E402
    DSpark3LLiLiCorrModule,
    LengthAwareMixedBatchSampler,
    build_optimizer_param_groups,
    parse_args,
)


def _tiny_dspark3l_cfg() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=32768,
        local_layer_ids=[0, 2],
        sliding_window_size=128,
        target_layer_ids=[5, 23, 41, 48],
        block_size=4,
        mask_token_id=7,
        projector_type="lilicorr",
        lilicorr_candidate_topk=4,
        lilicorr_hidden_size=32,
        lilicorr_factor_dim=32,
        lilicorr_num_layers=2,
        lilicorr_num_heads=4,
        lilicorr_mlp_ratio=2.0,
        lilicorr_logit_scale=8.0,
        lilicorr_vector_eps=1e-4,
    )


def test_length_aware_mixed_batch_sampler_exact_gbs_and_no_long_b2() -> None:
    # 240 primary short traces (<=8192) + 40 extra long traces (12K-32K)
    prim_lens = [1000 + (i * 29) % 7000 for i in range(240)]
    extra_lens = [14000 + (i * 450) % 18000 for i in range(40)]
    lengths = prim_lens + extra_lens
    prim_idx = list(range(240))
    extra_idx = list(range(240, 280))

    sampler = LengthAwareMixedBatchSampler(
        lengths=lengths,
        primary_indices=prim_idx,
        extra_indices=extra_idx,
        short_batch_size=2,
        global_batch_size=64,
        extra_ratio=0.25,
        long_seq_threshold=8192,
        seed=42,
    )
    assert sampler.n_extra_per_step == 16
    assert sampler.n_primary_per_step == 48
    assert sampler.num_steps_per_epoch == 5  # 240 // 48

    batches = list(sampler)
    # Walk steps accumulating exactly 64 samples per step
    step_samples = 0
    step_extra = 0
    step_short = 0
    steps_seen = 0
    for b in batches:
        b_lens = [lengths[i] for i in b]
        if any(L > 8192 for L in b_lens):
            assert len(b) == 1, f"Long sample (>8192) must run at B=1, got batch lens {b_lens}"
        else:
            assert 1 <= len(b) <= 2
            assert max(b_lens) <= 8192, "Short micro-batch must never contain >8192 sample"
        step_samples += len(b)
        step_extra += sum(1 for i in b if i >= 240)
        step_short += sum(1 for i in b if i < 240)
        if step_samples >= 64:
            assert step_samples == 64, f"Expected exact GBS=64, got {step_samples}"
            assert step_extra == 16, f"Expected exact 16 extra (25%), got {step_extra}"
            assert step_short == 48, f"Expected exact 48 primary (75%), got {step_short}"
            steps_seen += 1
            step_samples = step_extra = step_short = 0

    assert steps_seen == 5
    assert step_samples == 0


def test_differential_layer1_lr_param_groups_and_updates() -> None:
    torch.manual_seed(7)
    cfg = _tiny_dspark3l_cfg()
    drafter = DSpark3LLiLiCorrModule(cfg)

    groups = build_optimizer_param_groups(
        drafter,
        backbone_lr=4e-5,
        backbone_weight_decay=0.0,
        lilicorr_lr=1e-4,
        lilicorr_weight_decay=0.01,
        layer1_lr=2e-5,
    )
    by_name = {g["name"]: g for g in groups}
    assert set(by_name.keys()) == {"dflash_backbone", "dflash_layer1", "lilicorr_head"}
    assert by_name["dflash_backbone"]["lr"] == pytest.approx(4e-5)
    assert by_name["dflash_layer1"]["lr"] == pytest.approx(2e-5)
    assert by_name["lilicorr_head"]["lr"] == pytest.approx(1e-4)

    l1_ids = {id(p) for p in by_name["dflash_layer1"]["params"]}
    head_ids = {id(p) for p in by_name["lilicorr_head"]["params"]}
    bb_ids = {id(p) for p in by_name["dflash_backbone"]["params"]}
    assert not (l1_ids & head_ids)
    assert not (l1_ids & bb_ids)
    assert not (head_ids & bb_ids)

    for name, p in drafter.named_parameters():
        if name.startswith("layers.1."):
            assert id(p) in l1_ids, f"{name} must be in dflash_layer1"
        elif name.startswith("lilicorr."):
            assert id(p) in head_ids, f"{name} must be in lilicorr_head"
        else:
            assert id(p) in bb_ids, f"{name} must be in dflash_backbone"

    # Run a real step and verify ALL 3 groups update (none frozen)
    before = {name: p.detach().clone() for name, p in drafter.named_parameters()}
    opt = torch.optim.AdamW(groups)
    opt.zero_grad()
    bsz, seq_len, n_anchors, blk, vocab = 1, 12, 2, cfg.block_size, 32
    ctx = torch.randn(bsz, seq_len, len(cfg.target_layer_ids) * cfg.hidden_size)
    noise = torch.randn(bsz, n_anchors * blk, cfg.hidden_size)
    pos = torch.arange(seq_len + n_anchors * blk, dtype=torch.long).unsqueeze(0)
    anchor_pos = torch.tensor([[2, 6]], dtype=torch.long)
    h = drafter(noise_embedding=noise, target_hidden=ctx, position_ids=pos)
    emb = torch.nn.Embedding(vocab, cfg.hidden_size)
    c_ids = torch.randint(0, vocab, (bsz, n_anchors, blk - 1, cfg.lilicorr_candidate_topk))
    c_lp = torch.log_softmax(torch.randn(bsz, n_anchors, blk - 1, cfg.lilicorr_candidate_topk), dim=-1)
    c_logits, a_scores = drafter.score_lattice(
        candidate_token_ids=c_ids,
        candidate_log_probs=c_lp,
        pass_hidden=h.view(bsz, n_anchors, blk, cfg.hidden_size)[:, :, 1:, :],
        embed_tokens=emb,
        target_hidden=ctx,
        anchor_positions=anchor_pos,
    )
    (h.square().mean() + c_logits.square().mean() + a_scores.square().mean()).backward()
    opt.step()

    assert any(not torch.equal(p, before[n]) for n, p in drafter.named_parameters() if n.startswith("layers.0."))
    assert any(not torch.equal(p, before[n]) for n, p in drafter.named_parameters() if n.startswith("layers.1."))
    assert any(not torch.equal(p, before[n]) for n, p in drafter.named_parameters() if n.startswith("layers.2."))
    assert any(not torch.equal(p, before[n]) for n, p in drafter.named_parameters() if n.startswith("lilicorr."))


def test_sample_weighted_mixed_b1_b2_gradient_matches_full_batch() -> None:
    torch.manual_seed(99)
    x = torch.randn(6, 8)
    y = torch.randn(6, 4)

    lin_full = torch.nn.Linear(8, 4)
    lin_mix = torch.nn.Linear(8, 4)
    lin_mix.load_state_dict(lin_full.state_dict())

    # Full batch (GBS=6)
    loss_full = torch.nn.functional.mse_loss(lin_full(x), y)
    loss_full.backward()

    # Mixed micro-batches: B=2, B=1, B=2, B=1 -> total 6 samples
    gbs = 6.0
    for sl in (slice(0, 2), slice(2, 3), slice(3, 5), slice(5, 6)):
        mb_x, mb_y = x[sl], y[sl]
        bsz = mb_x.shape[0]
        mb_loss = torch.nn.functional.mse_loss(lin_mix(mb_x), mb_y) * (float(bsz) / gbs)
        mb_loss.backward()

    assert torch.allclose(lin_full.weight.grad, lin_mix.weight.grad, atol=1e-6)
    assert torch.allclose(lin_full.bias.grad, lin_mix.bias.grad, atol=1e-6)


def test_cli_flags_lc_v2_parse() -> None:
    args = parse_args(
        [
            "--extra-traces-dir",
            "/mnt/exp/traces_long_repo",
            "--extra-traces-ratio",
            "0.25",
            "--layer1-lr",
            "2e-5",
            "--backbone-lr",
            "4e-5",
            "--lilicorr-lr",
            "1e-4",
            "--long-seq-threshold",
            "8192",
        ]
    )
    assert str(args.extra_traces_dir) == "/mnt/exp/traces_long_repo"
    assert args.extra_traces_ratio == pytest.approx(0.25)
    assert args.layer1_lr == pytest.approx(2e-5)
    assert args.long_seq_threshold == 8192


def test_generate_traces_allow_unclosed_thinking_flag() -> None:
    toks = list(range(100, 300))
    txt = "<|content_thinking|> Inspecting django/db/models/query.py and analyzing QuerySet._clone edge cases."
    ok_default, reason_default, _ = check_trace_quality(toks, txt, "length", allow_unclosed_thinking=False)
    assert not ok_default and reason_default == "unclosed_thinking_truncation"

    ok_allow, reason_allow, _ = check_trace_quality(toks, txt, "length", allow_unclosed_thinking=True)
    assert ok_allow and reason_allow is None

    # Must STILL reject padded tokens >= 200058 even when allow_unclosed_thinking=True
    ok_pad, reason_pad, _ = check_trace_quality(toks + [200058], txt, "length", allow_unclosed_thinking=True)
    assert not ok_pad and reason_pad == "padded_token_id_ge_200058"
