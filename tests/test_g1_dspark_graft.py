from __future__ import annotations

import json
from pathlib import Path

import pytest

try:
    import torch
    import torch.utils  # noqa: F401

    HAS_REAL_TORCH = hasattr(torch, "Tensor") and hasattr(torch, "nn")
except Exception:
    HAS_REAL_TORCH = False


def test_g1_k_values_and_gsm8k_parity_gate() -> None:
    from src.benchmark_vllm import VALID_LILICORR_K_VALUES
    from src.compare_runs import compute_gsm8k_answer_parity, render_comparison_markdown

    assert VALID_LILICORR_K_VALUES == (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)

    recs_a = [
        {"suite": "ood_control", "task_id": "gsm8k/0", "regime": "greedy", "content_text": "So #### 42"},
        {"suite": "ood_control", "task_id": "gsm8k/1", "regime": "greedy", "content_text": r"Answer is \boxed{1,250}"},
    ]
    recs_c = [
        {"suite": "ood_control", "task_id": "gsm8k/0", "regime": "greedy", "content_text": "Final answer: 42"},
        {"suite": "ood_control", "task_id": "gsm8k/1", "regime": "greedy", "content_text": "Total = 1250"},
    ]
    g = compute_gsm8k_answer_parity(recs_a, recs_c)
    assert g["num_paired"] == 2
    assert g["num_matches"] == 2
    assert g["passed"] is True

    md = render_comparison_markdown(
        {"passed": True, "gpu_names": {"run_a": "NVIDIA B200"}, "compute_capabilities": {"run_a": "10.0"}},
        [],
        {"Run C vs Run A": {"exact_match_rate": 0.016, "num_exact_matches": 5, "num_paired": 314}},
        {"passed": True, "violations": 0},
        True,
        gsm8k_parity={"Run C vs Run A": g},
        token_accounting={"Run C": (True, 0.001)},
    )
    assert "GSM8K Answer Parity (Run C vs Run A)" in md
    assert "info — NVFP4 batch-verify drift" in md
    assert "Token Accounting (`<= 2%`, Run C):** PASS" in md


def test_g1_yaml_config_and_patch_symbols() -> None:
    import yaml

    repo = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((repo / "configs" / "lilicorr_inkling2_dspark3l_b16.yaml").read_text(encoding="utf-8"))
    assert cfg["drafter"]["backbone_type"] == "dspark_3l"
    assert cfg["drafter"]["num_draft_layers"] == 3
    assert cfg["drafter"]["num_attention_heads"] == 24
    assert cfg["drafter"]["num_key_value_heads"] == 8
    assert cfg["drafter"]["intermediate_size"] == 9216
    assert cfg["drafter"]["local_layer_ids"] == [0, 2]
    assert cfg["drafter"]["sliding_window_size"] == 1024
    assert cfg["drafter"]["dflash_block_size"] == 16
    assert cfg["loss"]["dflash_loss_decay_factor"] == 6.5

    patch_txt = (repo / "patches" / "vllm_inkling2_lilicorr.py").read_text(encoding="utf-8")
    assert "class _VLLMDSpark3LDecoder" in patch_txt
    assert "compute_anchor_hidden" in patch_txt
    assert "('.k_proj_ctx.', '.kv_proj_ctx.', 0)" in patch_txt or '(".k_proj_ctx.", ".kv_proj_ctx.", 0)' in patch_txt


@pytest.mark.skipif(not HAS_REAL_TORCH, reason="real PyTorch not installed in local test environment")
def test_dspark3l_train_standalone_parity_freeze_and_mtp_warmstart(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    from patches.vllm_inkling2_lilicorr import Inkling2LiLiCorrSpec, StandaloneInkling2LiLiCorrDraft
    from src.extract_hidden_states import SharedTargetWeights
    from src.train_lilicorr import (
        DSpark3LLiLiCorrModule,
        _build_draft_attention_mask,
        build_drafter_module,
        build_export_config,
        build_optimizer_param_groups,
        compute_modelopt_lilicorr_loss,
        freeze_backbone_parameters,
        load_dspark_mtp_weights,
        validate_export_dir,
    )

    # Small geometry for fast CPU verification while testing exact SWA + block_size=16 + mtp mapping
    cfg = {
        "target_model": {
            "model_name_or_path": "thinkingmachines/Inkling-2-Mini",
            "hidden_size": 64,
            "vocab_size": 256,
            "unpadded_vocab_size": 240,
            "final_logit_softcapping": 30.0,
            "target_layer_ids": [5, 23, 41, 48],
        },
        "drafter": {
            "backbone_type": "dspark_3l",
            "num_draft_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 128,
            "local_layer_ids": [0, 2],
            "sliding_window_size": 12,
            "dflash_block_size": 16,
            "num_speculative_tokens": 15,
            "dflash_mask_token_id": 200007,
            "projector_type": "lilicorr",
            "dflash_architecture_config": {
                "projector_type": "lilicorr",
                "lilicorr_candidate_topk": 4,
                "lilicorr_hidden_size": 32,
                "lilicorr_factor_dim": 32,
                "lilicorr_num_layers": 2,
                "lilicorr_num_heads": 4,
            },
        },
    }
    mod = build_drafter_module(cfg)
    assert isinstance(mod, DSpark3LLiLiCorrModule)

    # Build a synthetic mtp.safetensors matching Inkling-2-Mini schema and test load_dspark_mtp_weights
    mtp_tensors = {}
    for k, v in mod.state_dict().items():
        if k.startswith("lilicorr.") or "rotary_emb" in k:
            continue
        if k == "anchor_dflare_norm.weight":
            mtp_tensors["markov_head.dflare_norm.weight"] = torch.randn_like(v) * 0.1 + 1.0
        else:
            mtp_tensors[k] = torch.randn_like(v) * 0.1
    # Add unused markov_head weights that should be cleanly skipped
    mtp_tensors["markov_head.markov_w1.weight"] = torch.zeros(256, 8)
    mtp_tensors["markov_head.rnn_proj.weight"] = torch.zeros(24, 144)
    mtp_path = tmp_path / "mtp.safetensors"
    save_file(mtp_tensors, str(mtp_path))

    loaded = load_dspark_mtp_weights(mod, mtp_path, device="cpu")
    assert loaded == mtp_path
    assert torch.allclose(mod.anchor_dflare_norm.weight, mtp_tensors["markov_head.dflare_norm.weight"])

    # Verify StandaloneInkling2LiLiCorrDraft parity on ctx_len=24 (> SWA=12) and block_size=16!
    exp_cfg = build_export_config(cfg)
    standalone = StandaloneInkling2LiLiCorrDraft(Inkling2LiLiCorrSpec.from_dict(exp_cfg)).eval()
    sd_clean = {k: v.detach().clone() for k, v in mod.state_dict().items() if "rotary_emb" not in k}
    missing, unexpected = standalone.load_state_dict(sd_clean, strict=False)
    assert not missing and not unexpected

    mod.eval()
    ctx_len = 24
    bs = 16
    t_hid = torch.randn(1, ctx_len + bs, 4 * 64)
    anc_emb = torch.randn(1, 1, 64)
    noise_emb = torch.cat([anc_emb, mod.mask_embed.view(1, 1, -1).expand(1, bs - 1, -1)], dim=1)
    anc_pos = torch.tensor([[ctx_len]])
    keep = torch.tensor([[True]])
    full_pos = torch.cat([torch.arange(ctx_len + bs).unsqueeze(0), torch.arange(ctx_len, ctx_len + bs).unsqueeze(0)], dim=1)
    g_mask = _build_draft_attention_mask(ctx_len + bs, anc_pos, keep, bs, torch.float32, torch.device("cpu"))
    l_mask = _build_draft_attention_mask(ctx_len + bs, anc_pos, keep, bs, torch.float32, torch.device("cpu"), sliding_window_size=12)

    with torch.no_grad():
        tr_out = mod(
            noise_embedding=noise_emb,
            target_hidden=t_hid,
            position_ids=full_pos,
            attention_mask=g_mask,
            local_attention_mask=l_mask,
        )
        st_out, st_proj = standalone.forward_backbone(
            context_target_hidden=t_hid[:, :ctx_len, :],
            query_embeds=noise_emb,
        )
        tr_anc, _ = mod.build_anchor_rows(target_hidden=t_hid, anchor_positions=anc_pos)
    assert float((tr_out - st_out).abs().max().item()) < 1e-4
    assert float((tr_anc.view(1, -1) - st_proj[:, -1, :]).abs().max().item()) < 1e-5

    # Verify Phase 1 freeze_backbone + loss backward trains ONLY LiLiCorrHead!
    mod.train()
    frozen_n, train_n = freeze_backbone_parameters(mod)
    assert frozen_n > 0 and train_n > 0
    groups = build_optimizer_param_groups(mod, backbone_lr=7.5e-5, lilcorr_lr=4e-4) if False else build_optimizer_param_groups(
        mod, backbone_lr=7.5e-5, lilicorr_lr=4.0e-4
    )
    assert len(groups) == 1 and groups[0]["name"] == "lilicorr_head" and groups[0]["lr"] == pytest.approx(4.0e-4)

    sw = SharedTargetWeights(
        embed_tokens_weight=torch.randn(256, 64) * 0.02,
        embed_norm_weight=torch.ones(64),
        lm_head_weight=torch.randn(256, 64) * 0.02,
    )
    ids = torch.randint(0, 240, (1, 48))
    amask = torch.zeros(1, 48, dtype=torch.bool)
    amask[:, 16:] = True
    thid = torch.randn(1, 48, 4 * 64) * 0.1
    loss, metrics = compute_modelopt_lilicorr_loss(
        drafter=mod,
        shared_weights=sw,
        input_ids=ids,
        assistant_mask=amask,
        target_hidden=thid,
        block_size=16,
        num_anchors=4,
        decay_factor=6.5,
        unpadded_vocab_size=240,
        lm_head_chunk_blocks=4,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert mod.fuse_weight.grad is None
    assert mod.lilicorr.token_proj.weight.grad is not None

    # Verify export validation schema for full Inkling-2-Mini dspark_3l block_size=16
    full_cfg = {
        "target_model": {"hidden_size": 2304, "vocab_size": 201024, "unpadded_vocab_size": 200058, "final_logit_softcapping": 30.0, "target_layer_ids": [5, 23, 41, 48]},
        "drafter": {"backbone_type": "dspark_3l", "num_draft_layers": 3, "local_layer_ids": [0, 2], "sliding_window_size": 1024, "dflash_block_size": 16, "dflash_mask_token_id": 200007},
    }
    exp_dir = tmp_path / "export"
    exp_dir.mkdir()
    (exp_dir / "config.json").write_text(json.dumps(build_export_config(full_cfg)), encoding="utf-8")
    save_file(
        {
            "fuse_weight": torch.zeros(4, 4, dtype=torch.bfloat16),
            "mask_embed": torch.zeros(4, dtype=torch.bfloat16),
            "anchor_dflare_norm.weight": torch.ones(4, dtype=torch.bfloat16),
            "norm.weight": torch.ones(4, dtype=torch.bfloat16),
            "layers.0.dflare_norm.weight": torch.ones(4, dtype=torch.bfloat16),
            "layers.0.self_attn.k_proj_ctx.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
            "layers.0.self_attn.v_proj_ctx.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
            "layers.0.self_attn.k_norm_ctx.weight": torch.ones(4, dtype=torch.bfloat16),
            "lilicorr.token_proj.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
        },
        str(exp_dir / "model.safetensors"),
    )
    audit = validate_export_dir(exp_dir)
    assert audit["backbone_type"] == "dspark_3l"
    assert audit["dflash_block_size"] == 16
    assert audit["config_verified"] is True
