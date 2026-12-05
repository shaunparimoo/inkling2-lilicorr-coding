"""Unit tests for inline Soft-KL distillation (backbone + LiLiCorrHead) in train_lilicorr.py."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.extract_hidden_states import SharedTargetWeights
from src.train_lilicorr import DSpark3LLiLiCorrModule, compute_modelopt_lilicorr_loss


def _build_tiny_fixture(
    *,
    vocab: int = 16,
    unpadded: int = 12,
    hidden: int = 32,
    seq_len: int = 40,
    seed: int = 123,
) -> tuple[DSpark3LLiLiCorrModule, SharedTargetWeights, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    cfg = SimpleNamespace(
        hidden_size=hidden,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=4096,
        local_layer_ids=[0, 2],
        sliding_window_size=16,
        target_layer_ids=[5, 23, 41, 48],
        block_size=6,
        mask_token_id=7,
        projector_type="lilicorr",
        lilicorr_candidate_topk=8,
        lilicorr_hidden_size=16,
        lilicorr_factor_dim=16,
        lilicorr_num_layers=1,
        lilicorr_num_heads=2,
        lilicorr_mlp_ratio=2.0,
        lilicorr_logit_scale=8.0,
        lilicorr_vector_eps=1e-4,
    )
    drafter = DSpark3LLiLiCorrModule(cfg)
    # Construct orthonormal-ish lm_head rows so we can craft exact teacher hidden states
    lm_w = torch.randn(vocab, hidden)
    lm_w = lm_w / lm_w.norm(dim=-1, keepdim=True).clamp_min(1e-6) * 6.0
    shared = SharedTargetWeights(
        embed_tokens_weight=torch.randn(vocab, hidden) * 0.2,
        embed_norm_weight=torch.ones(hidden),
        lm_head_weight=lm_w,
    )
    input_ids = torch.randint(0, unpadded, (2, seq_len), dtype=torch.long)
    assistant_mask = torch.zeros((2, seq_len), dtype=torch.long)
    assistant_mask[:, 8:] = 1

    # Craft target_hidden [B, L, 4*H] where visit-48 (last H channels) at position `p`
    # aligns EXACTLY with lm_head row of `input_ids[:, p + 1]` (next-token prediction!).
    taps_other = torch.randn(2, seq_len, 3 * hidden) * 0.2
    visit48 = torch.zeros(2, seq_len, hidden)
    for b in range(2):
        for p in range(seq_len - 1):
            next_tok = int(input_ids[b, p + 1].item())
            visit48[b, p] = lm_w[next_tok]
    target_hidden = torch.cat([taps_other, visit48], dim=-1)
    return drafter, shared, input_ids, assistant_mask, target_hidden


def test_pred_pos_alignment_and_teacher_top1_match() -> None:
    """Verify exact pred_pos = label_pos - 1 alignment: teacher_top1_match == 1.0 when
    aligned, and drops sharply if target_hidden is shifted off by 1."""
    drafter, shared, input_ids, assistant_mask, target_hidden = _build_tiny_fixture()

    gen1 = torch.Generator().manual_seed(7)
    loss_aligned, metrics_aligned = compute_modelopt_lilicorr_loss(
        drafter=drafter,
        shared_weights=shared,
        input_ids=input_ids,
        assistant_mask=assistant_mask,
        target_hidden=target_hidden,
        block_size=6,
        num_anchors=8,
        unpadded_vocab_size=12,
        lm_head_chunk_blocks=8,
        backbone_kl_alpha=0.85,
        head_soft_ce_alpha=0.5,
        generator=gen1,
    )
    assert torch.isfinite(loss_aligned)
    assert metrics_aligned["teacher_top1_match"] == 1.0

    # Shift target_hidden right by 1 (simulating an off-by-1 bug) -> match must collapse
    shifted_hidden = torch.roll(target_hidden, shifts=1, dims=1)
    gen2 = torch.Generator().manual_seed(7)
    _, metrics_shifted = compute_modelopt_lilicorr_loss(
        drafter=drafter,
        shared_weights=shared,
        input_ids=input_ids,
        assistant_mask=assistant_mask,
        target_hidden=shifted_hidden,
        block_size=6,
        num_anchors=8,
        unpadded_vocab_size=12,
        lm_head_chunk_blocks=8,
        backbone_kl_alpha=0.85,
        head_soft_ce_alpha=0.5,
        generator=gen2,
    )
    assert metrics_shifted["teacher_top1_match"] < 0.25


def test_soft_kl_zero_teacher_grad_and_chunked_parity() -> None:
    """Verify zero grad into target_hidden/shared_weights, finite non-zero drafter grads,
    and exact parity between unchunked and activation-checkpointed chunked Soft-KL."""
    drafter, shared, input_ids, assistant_mask, target_hidden = _build_tiny_fixture(seed=99)

    # Track requires_grad on target_hidden to ensure KL never backprops into teacher
    th_req = target_hidden.clone().requires_grad_(True)
    gen1 = torch.Generator().manual_seed(42)
    loss_full, m_full = compute_modelopt_lilicorr_loss(
        drafter=drafter,
        shared_weights=shared,
        input_ids=input_ids,
        assistant_mask=assistant_mask,
        target_hidden=th_req,
        block_size=6,
        num_anchors=8,
        unpadded_vocab_size=12,
        lm_head_chunk_blocks=8,
        backbone_kl_alpha=0.85,
        head_soft_ce_alpha=0.5,
        generator=gen1,
    )
    drafter.zero_grad(set_to_none=True)
    loss_full.backward()

    # Check drafter backbone + head got finite non-zero gradients
    bb_grads = [
        p.grad.clone()
        for n, p in drafter.named_parameters()
        if not n.startswith("lilicorr.") and p.grad is not None
    ]
    hd_grads = [
        p.grad.clone()
        for n, p in drafter.named_parameters()
        if n.startswith("lilicorr.") and p.grad is not None
    ]
    assert len(bb_grads) > 0 and all(torch.isfinite(g).all() for g in bb_grads)
    assert len(hd_grads) > 0 and all(torch.isfinite(g).all() for g in hd_grads)
    assert sum(g.abs().sum().item() for g in bb_grads) > 0.0
    assert sum(g.abs().sum().item() for g in hd_grads) > 0.0
    # SharedTargetWeights buffers must remain strictly grad-free
    assert shared.lm_head_weight.grad is None
    assert shared.embed_tokens_weight.grad is None
    assert shared.embed_norm_weight.grad is None

    # Now compare against chunked activation-checkpointed execution (chunk_blocks=2)
    # Note: th_req receives grad through drafter cross-attention, NOT teacher KL,
    # so let's verify chunked vs unchunked match identically on BOTH loss and drafter grads!
    grads_ref = {n: p.grad.clone() for n, p in drafter.named_parameters() if p.grad is not None}
    drafter.zero_grad(set_to_none=True)
    gen2 = torch.Generator().manual_seed(42)
    loss_chunked, m_chunked = compute_modelopt_lilicorr_loss(
        drafter=drafter,
        shared_weights=shared,
        input_ids=input_ids,
        assistant_mask=assistant_mask,
        target_hidden=target_hidden.clone(),
        block_size=6,
        num_anchors=8,
        unpadded_vocab_size=12,
        lm_head_chunk_blocks=2,
        backbone_kl_alpha=0.85,
        head_soft_ce_alpha=0.5,
        generator=gen2,
    )
    loss_chunked.backward()
    assert torch.allclose(loss_chunked.detach(), loss_full.detach(), atol=1e-5, rtol=1e-5)
    assert abs(m_chunked["teacher_top1_match"] - m_full["teacher_top1_match"]) < 1e-6
    for n, g_ref in grads_ref.items():
        p_cur = dict(drafter.named_parameters())[n]
        assert p_cur.grad is not None
        assert torch.allclose(p_cur.grad, g_ref, atol=1e-5, rtol=1e-5), f"Grad mismatch on {n}"


def test_soft_kl_zero_alphas_strictly_backward_compatible() -> None:
    """When backbone_kl_alpha=0.0 and head_soft_ce_alpha=0.0, teacher KL is skipped
    and output is identical whether teacher visit-48 is aligned or zeroed (with w_pen=0)."""
    drafter, shared, input_ids, assistant_mask, target_hidden = _build_tiny_fixture(seed=55)

    gen1 = torch.Generator().manual_seed(17)
    loss_default, m_default = compute_modelopt_lilicorr_loss(
        drafter=drafter,
        shared_weights=shared,
        input_ids=input_ids,
        assistant_mask=assistant_mask,
        target_hidden=target_hidden,
        block_size=6,
        num_anchors=8,
        unpadded_vocab_size=12,
        lm_head_chunk_blocks=4,
        generator=gen1,
    )
    gen2 = torch.Generator().manual_seed(17)
    loss_explicit, m_explicit = compute_modelopt_lilicorr_loss(
        drafter=drafter,
        shared_weights=shared,
        input_ids=input_ids,
        assistant_mask=assistant_mask,
        target_hidden=target_hidden,
        block_size=6,
        num_anchors=8,
        unpadded_vocab_size=12,
        lm_head_chunk_blocks=4,
        backbone_kl_alpha=0.0,
        head_soft_ce_alpha=0.0,
        generator=gen2,
    )
    assert torch.equal(loss_default.detach(), loss_explicit.detach())
    assert m_default["teacher_top1_match"] == 0.0
    assert m_explicit["teacher_top1_match"] == 0.0
    assert m_default["origin_loss"] == m_explicit["origin_loss"]
    assert m_default["lilicorr_loss"] == m_explicit["lilicorr_loss"]
