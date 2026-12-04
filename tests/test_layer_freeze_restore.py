"""Unit tests for surgical layer restore (`--restore-layers-from-dspark`) and freeze (`--freeze-layers`)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train_lilicorr import (  # noqa: E402
    DSpark3LLiLiCorrModule,
    _clean_draft_state_dict,
    build_optimizer_param_groups,
    freeze_layer_parameters,
    load_init_weights_from_checkpoint,
    parse_args,
    parse_layer_index_list,
    restore_dspark_layers_from_mtp,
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
        max_position_embeddings=4096,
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


def test_parse_layer_index_list() -> None:
    assert parse_layer_index_list("") == []
    assert parse_layer_index_list(None) == []
    assert parse_layer_index_list("1") == [1]
    assert parse_layer_index_list("2, 0, 2") == [0, 2]
    with pytest.raises(ValueError):
        parse_layer_index_list("-1")


def test_cli_flags_freeze_and_restore_layers() -> None:
    args = parse_args(["--freeze-layers", "1", "--restore-layers-from-dspark", "1", "--restore-dspark-mtp", "/tmp/mtp.safetensors"])
    assert args.freeze_layers == "1"
    assert args.restore_layers_from_dspark == "1"
    assert args.restore_dspark_mtp == "/tmp/mtp.safetensors"


def test_restore_and_freeze_layer1_bit_for_bit_across_optimizer_step(tmp_path: Path) -> None:
    torch.manual_seed(1234)
    cfg = _tiny_dspark3l_cfg()

    # 1. Build synthetic bundled mtp.safetensors (BF16, matching real Inkling-2-Mini mtp.safetensors)
    mtp_ref = DSpark3LLiLiCorrModule(cfg)
    mtp_state_bf16: dict[str, torch.Tensor] = {}
    for name, p in mtp_ref.named_parameters():
        if name.startswith("lilicorr."):
            continue
        if name == "anchor_dflare_norm.weight":
            mtp_state_bf16["markov_head.dflare_norm.weight"] = p.detach().to(torch.bfloat16).clone()
        else:
            mtp_state_bf16[name] = p.detach().to(torch.bfloat16).clone()
    mtp_path = tmp_path / "mtp.safetensors"
    save_file(mtp_state_bf16, str(mtp_path))

    # 2. Build perturbed 79K-like checkpoint (different weights everywhere including layers.1.*)
    torch.manual_seed(5678)
    ckpt_model = DSpark3LLiLiCorrModule(cfg)
    with torch.no_grad():
        for name, p in ckpt_model.named_parameters():
            p.add_(0.25)
    ckpt_dir = tmp_path / "ckpt_79k"
    ckpt_dir.mkdir()
    ckpt_state_bf16 = {k: v.detach().to(torch.bfloat16).clone() for k, v in ckpt_model.named_parameters()}
    save_file(ckpt_state_bf16, str(ckpt_dir / "model.safetensors"))

    # 3. Instantiate fresh FP32 master drafter, freeze layer 1, build optimizer, init-from 79K, restore layer 1
    drafter = DSpark3LLiLiCorrModule(cfg)
    frozen_cnt, trainable_cnt = freeze_layer_parameters(drafter, [1])
    assert frozen_cnt > 0 and trainable_cnt > 0

    param_groups = build_optimizer_param_groups(
        drafter,
        backbone_lr=4e-5,
        backbone_weight_decay=0.01,
        lilicorr_lr=1.2e-4,
        lilicorr_weight_decay=0.01,
    )
    opt_param_ids = {id(p) for g in param_groups for p in g["params"]}
    for name, p in drafter.named_parameters():
        if name.startswith("layers.1."):
            assert p.requires_grad is False, f"{name} should be frozen"
            assert id(p) not in opt_param_ids, f"{name} must not be in optimizer groups"
        else:
            assert p.requires_grad is True, f"{name} should remain trainable"
            assert id(p) in opt_param_ids, f"{name} must be in optimizer groups"

    load_init_weights_from_checkpoint(drafter, ckpt_dir, device="cpu")
    resolved, n_restored = restore_dspark_layers_from_mtp(drafter, mtp_path, [1], device="cpu")
    assert resolved == mtp_path
    assert n_restored == sum(1 for k in mtp_state_bf16 if k.startswith("layers.1."))

    # Verify layers.1.* matches mtp.safetensors bit-for-bit, while layers.0/2 and lilicorr match ckpt_79k
    for name, p in drafter.named_parameters():
        if name.startswith("layers.1."):
            assert torch.equal(p.detach().to(torch.bfloat16), mtp_state_bf16[name]), f"Mismatch on {name}"
            assert not torch.equal(p.detach().to(torch.bfloat16), ckpt_state_bf16[name])
        else:
            assert torch.equal(p.detach().to(torch.bfloat16), ckpt_state_bf16[name]), f"Unexpected overwrite on {name}"

    before_step = {name: p.detach().clone() for name, p in drafter.named_parameters()}

    # 4. Run a real forward + backward + AdamW step
    optimizer = torch.optim.AdamW(param_groups)
    optimizer.zero_grad()

    bsz, seq_len, n_anchors, blk, vocab = 1, 12, 2, cfg.block_size, 32
    ctx_hidden = torch.randn(bsz, seq_len, len(cfg.target_layer_ids) * cfg.hidden_size)
    noise_embed = torch.randn(bsz, n_anchors * blk, cfg.hidden_size)
    position_ids = torch.arange(seq_len + n_anchors * blk, dtype=torch.long).unsqueeze(0)
    anchor_pos = torch.tensor([[2, 6]], dtype=torch.long)

    draft_hidden = drafter(
        noise_embedding=noise_embed,
        target_hidden=ctx_hidden,
        position_ids=position_ids,
    )
    assert draft_hidden.shape == (bsz, n_anchors * blk, cfg.hidden_size)

    # Also exercise LiLiCorrHead parameters in the same backward graph
    embed_tokens = torch.nn.Embedding(vocab, cfg.hidden_size)
    cand_ids = torch.randint(0, vocab, (bsz, n_anchors, blk - 1, cfg.lilicorr_candidate_topk))
    cand_log_probs = torch.log_softmax(
        torch.randn(bsz, n_anchors, blk - 1, cfg.lilicorr_candidate_topk), dim=-1
    )
    pass_hidden = draft_hidden.view(bsz, n_anchors, blk, cfg.hidden_size)[:, :, 1:, :]
    corr_logits, anchor_scores = drafter.score_lattice(
        candidate_token_ids=cand_ids,
        candidate_log_probs=cand_log_probs,
        pass_hidden=pass_hidden,
        embed_tokens=embed_tokens,
        target_hidden=ctx_hidden,
        anchor_positions=anchor_pos,
    )
    loss = draft_hidden.square().mean() + corr_logits.square().mean() + anchor_scores.square().mean()
    loss.backward()
    optimizer.step()

    # 5. Assert layers.1.* unchanged bit-for-bit, while layers.0.*, layers.2.*, and lilicorr.* updated
    updated_counts = {"layers.0": 0, "layers.2": 0, "lilicorr": 0}
    for name, p in drafter.named_parameters():
        if name.startswith("layers.1."):
            assert p.grad is None, f"Frozen layer param {name} unexpectedly received a gradient"
            assert torch.equal(p.detach(), before_step[name]), f"Frozen layer param {name} changed after step!"
            assert torch.equal(p.detach().to(torch.bfloat16), mtp_state_bf16[name]), f"Frozen {name} drifted from mtp!"
        else:
            changed = not torch.equal(p.detach(), before_step[name])
            if name.startswith("layers.0.") and changed:
                updated_counts["layers.0"] += 1
            elif name.startswith("layers.2.") and changed:
                updated_counts["layers.2"] += 1
            elif name.startswith("lilicorr.") and changed:
                updated_counts["lilicorr"] += 1

    assert updated_counts["layers.0"] > 0, "Expected layers.0.* to update after optimizer step"
    assert updated_counts["layers.2"] > 0, "Expected layers.2.* to update after optimizer step"
    assert updated_counts["lilicorr"] > 0, "Expected lilicorr.* to update after optimizer step"

    # 6. Verify BF16 export matches mtp.safetensors bit-for-bit on layers.1.*
    exported_bf16 = _clean_draft_state_dict(drafter, dtype=torch.bfloat16)
    for k, v in mtp_state_bf16.items():
        if k.startswith("layers.1."):
            assert torch.equal(exported_bf16[k], v), f"Exported BF16 {k} does not match mtp.safetensors bit-for-bit!"
