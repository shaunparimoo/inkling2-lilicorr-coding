"""Unit tests for Stage 4a recipe: trace generation, 90/10 mix, caches, YAML, and trainer mechanics."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

try:
    import torch
    from torch.utils.checkpoint import checkpoint as _torch_ckpt  # noqa: F401

    HAS_TORCH = hasattr(torch, "__version__")
except (ImportError, ModuleNotFoundError):
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# 1. Stage 4a Trace Generator Defaults, DSpark Config & Truncation Policy
# ---------------------------------------------------------------------------


def test_generate_traces_vllm_kwargs_and_dspark() -> None:
    from src.generate_traces import (
        LOSSLESS_DSPARK_SPECULATIVE_CONFIG,
        build_vllm_engine_kwargs,
        parse_args,
    )

    ar_args = parse_args([])
    ar_kwargs = build_vllm_engine_kwargs(ar_args)
    assert "gpu_memory_utilization" not in ar_kwargs
    assert "speculative_config" not in ar_kwargs
    assert ar_kwargs["max_model_len"] == 16384
    assert ar_kwargs["max_num_seqs"] == 128
    assert ar_kwargs["max_num_batched_tokens"] == 2048
    assert ar_kwargs["kv_cache_dtype"] == "auto"
    assert ar_kwargs["limit_mm_per_prompt"] == {"image": 0}

    dsp_args = parse_args(["--use-dspark", "--gpu-memory-utilization", "0.92"])
    dsp_kwargs = build_vllm_engine_kwargs(dsp_args)
    assert dsp_kwargs["gpu_memory_utilization"] == pytest.approx(0.92)
    assert dsp_kwargs["speculative_config"] == LOSSLESS_DSPARK_SPECULATIVE_CONFIG
    assert dsp_kwargs["speculative_config"]["method"] == "dspark"
    assert dsp_kwargs["speculative_config"]["num_speculative_tokens"] == 7
    assert dsp_kwargs["speculative_config"]["draft_sample_method"] == "probabilistic"
    assert dsp_kwargs["speculative_config"]["enable_adaptive_verification"] is False


def test_trace_truncation_policy_and_pilot_diagnostics() -> None:
    from src.generate_traces import check_trace_quality, summarize_pilot_diagnostics

    # 1. finish_reason == "length" WITH <|content_text|> (token 200004) -> KEEP
    ok_trunc, reason_trunc, diag_trunc = check_trace_quality(
        completion_token_ids=[200008, 100, 101, 200004, 200, 201, 202],
        completion_text="<|content_thinking|>plan<|content_text|>def solve(): return 42",
        finish_reason="length",
        content_thinking_id=200008,
        content_text_id=200004,
    )
    assert ok_trunc is True
    assert reason_trunc is None
    assert diag_trunc["reached_content_text"] is True
    assert diag_trunc["unclosed_thinking_truncation"] is False

    # 2. finish_reason == "length" WITHOUT <|content_text|> -> DROP unclosed_thinking_truncation
    ok_unclosed, reason_unclosed, diag_unclosed = check_trace_quality(
        completion_token_ids=[200008, 100, 101, 102, 103, 104],
        completion_text="<|content_thinking|>still thinking forever...",
        finish_reason="length",
        content_thinking_id=200008,
        content_text_id=200004,
    )
    assert ok_unclosed is False
    assert reason_unclosed == "unclosed_thinking_truncation"
    assert diag_unclosed["reached_content_text"] is False
    assert diag_unclosed["unclosed_thinking_truncation"] is True

    # 3. Pilot summary PASS case
    good_diags = [
        {
            "finish_reason": "stop",
            "thinking_to_text_transition": True,
            "reached_content_text": True,
            "unclosed_thinking_truncation": False,
            "has_padded_token": False,
            "source": "opencodereasoning2",
        }
        for _ in range(90)
    ] + [
        {
            "finish_reason": "length",
            "thinking_to_text_transition": True,
            "reached_content_text": True,
            "unclosed_thinking_truncation": False,
            "has_padded_token": False,
            "source": "nemotron_v2_code",
        }
        for _ in range(5)
    ] + [
        {
            "finish_reason": "length",
            "thinking_to_text_transition": False,
            "reached_content_text": False,
            "unclosed_thinking_truncation": True,
            "has_padded_token": False,
            "source": "nemotron_v2_code",
        }
        for _ in range(5)
    ]
    summary = summarize_pilot_diagnostics(
        good_diags,
        Counter({"unclosed_thinking_truncation": 5}),
        "high",
        elapsed_s=100.0,
        total_gen_tokens=250_000,
        use_dspark=True,
    )
    assert summary["passed"] is True
    assert summary["eos_rate"] == pytest.approx(0.90)
    assert summary["thinking_to_text_transition_rate"] == pytest.approx(0.95)
    assert summary["unclosed_thinking_drop_rate"] == pytest.approx(0.05)
    assert summary["net_tok_per_sec"] == pytest.approx(2500.0)
    assert summary["use_dspark"] is True
    assert summary["recommendation"] == "PROCEED_STAGE_3"

    # 4. Pilot summary >15% unclosed thinking at high -> SWITCH_TO_REASONING_EFFORT_MEDIUM
    bad_diags = good_diags[:80] + [good_diags[-1]] * 20
    bad_summary = summarize_pilot_diagnostics(bad_diags, Counter({"unclosed_thinking_truncation": 20}), "high")
    assert bad_summary["passed"] is False
    assert bad_summary["recommendation"] == "SWITCH_TO_REASONING_EFFORT_MEDIUM"


# ---------------------------------------------------------------------------
# 2. Stage 1b 90/10 Stratified Prompt Mixer
# ---------------------------------------------------------------------------


def test_mix_general_prompts_stratified_prefixes_and_dry_run(tmp_path: Path) -> None:
    from src.curate_prompts import build_contamination_index
    from src.mix_general_prompts import (
        build_coding_exact_hashes,
        build_stratified_90_10_mix,
        filter_general_candidates,
        main as mix_main,
        verify_prefix_mix,
    )

    coding = [
        {
            "id": f"code_{i}",
            "source": "nemotron_v2_code",
            "lang": "python",
            "num_turns": 1,
            "messages": [{"role": "user", "content": f"Implement data structure problem #{i} in Python with O(log n) ops."}],
        }
        for i in range(540)
    ]
    chat = [
        {
            "id": f"chat_{i}",
            "source": "nemotron_v2_chat",
            "lang": "general",
            "num_turns": 1,
            "messages": [{"role": "user", "content": f"Explain everyday physics phenomenon #{i} clearly."}],
        }
        for i in range(30)
    ]
    math_recs = [
        {
            "id": f"math_{i}",
            "source": "nemotron_v2_math",
            "lang": "math",
            "num_turns": 1,
            "messages": [{"role": "user", "content": f"Prove algebraic identity #{i} for all positive integers n."}],
        }
        for i in range(30)
    ]

    mixed1 = build_stratified_90_10_mix(coding, chat, math_recs, seed=42)
    mixed2 = build_stratified_90_10_mix(coding, chat, math_recs, seed=42)
    assert [r["id"] for r in mixed1] == [r["id"] for r in mixed2]
    assert len(mixed1) == 600

    prefixes = verify_prefix_mix(mixed1, prefixes=(200, 500))
    assert prefixes["prefix_200"] == {
        "total": 200,
        "coding": 180,
        "chat": 10,
        "math": 10,
        "coding_ratio": 0.9,
        "general_ratio": 0.1,
    }
    assert prefixes["prefix_500"] == {
        "total": 500,
        "coding": 450,
        "chat": 25,
        "math": 25,
        "coding_ratio": 0.9,
        "general_ratio": 0.1,
    }

    # Filter drops coding exact dup + eval contamination
    coding_hashes = build_coding_exact_hashes(coding[:5])
    eval_idx = build_contamination_index(["Prove the Riemann hypothesis for primes using zeta zeros in detail."])
    candidates = [
        coding[0],  # exact dup with coding
        {
            "id": "contaminated_1",
            "source": "nemotron_v2_math",
            "messages": [{"role": "user", "content": "Prove the Riemann hypothesis for primes using zeta zeros in detail."}],
        },
        chat[0],
    ]
    clean, drop_stats = filter_general_candidates(candidates, coding_hashes, eval_idx, None, target_count=10)
    assert [r["id"] for r in clean] == ["chat_0"]
    assert drop_stats["dropped_coding_exact_dup"] == 1
    assert drop_stats.get("eval_exact_hash", 0) == 1

    # Full CLI --dry-run
    coding_path = tmp_path / "data" / "coding_prompts_100k.jsonl"
    coding_path.parent.mkdir(parents=True, exist_ok=True)
    with coding_path.open("w", encoding="utf-8") as fh:
        for rec in coding[:180]:
            fh.write(json.dumps(rec) + "\n")

    rc = mix_main(["--drive-root", str(tmp_path), "--dry-run"])
    assert rc == 0
    out_jsonl = tmp_path / "data" / "coding_prompts_90_10.jsonl"
    out_audit = tmp_path / "audits" / "stage1_90_10_mix_audit.json"
    assert out_jsonl.is_file()
    assert out_audit.is_file()
    audit = json.loads(out_audit.read_text(encoding="utf-8"))
    assert audit["passed"] is True
    assert audit["post_audit_verification"]["residual_non_user_messages"] == 0
    assert audit["prefix_mix_verification"]["prefix_200"]["coding_ratio"] == 0.9


# ---------------------------------------------------------------------------
# 3. Persistent Cache Root & YAML Config Contract
# ---------------------------------------------------------------------------


def test_configure_arch_caches_env_override_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.colab_ops import configure_arch_caches

    custom_root = tmp_path / "persistent_cache"
    monkeypatch.setenv("LILICORR_CACHE_ROOT", str(custom_root))
    env_map = configure_arch_caches(tmp_path / "work")
    assert env_map["TRITON_CACHE_DIR"].startswith(str(custom_root / "lilicorr_"))
    assert Path(env_map["TRITON_CACHE_DIR"]).is_dir()
    assert Path(env_map["FLASHINFER_WORKSPACE_BASE"]).is_dir()

    # If LILICORR_CACHE_ROOT already ends with <gpu_arch>, do not double-nest
    arch_suffix = Path(env_map["TRITON_CACHE_DIR"]).parent.name.split("lilicorr_", 1)[-1]
    explicit_arch_dir = tmp_path / f"custom_{arch_suffix}"
    monkeypatch.setenv("LILICORR_CACHE_ROOT", str(explicit_arch_dir))
    env_map2 = configure_arch_caches(tmp_path / "work")
    assert Path(env_map2["TRITON_CACHE_DIR"]) == explicit_arch_dir / "triton"


def test_yaml_stage4a_recipe_contract() -> None:
    yaml = pytest.importorskip("yaml")
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "lilicorr_inkling2_mini.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    assert cfg["data"]["max_seq_len"] == 8192
    assert cfg["data"]["teacher_max_model_len"] == 16384
    assert cfg["data"]["window_mode"] == "prefix_tail_50_50"
    assert cfg["loss"]["anchor_positions_per_seq"] == 512
    assert cfg["loss"]["lm_head_chunk_blocks"] == 512
    assert cfg["optimizer"]["lr"] == pytest.approx(6.0e-4)
    assert cfg["optimizer"]["weight_decay"] == pytest.approx(0.0)
    assert cfg["optimizer"]["lilicorr_lr"] == pytest.approx(1.5e-4)
    assert cfg["optimizer"]["lilicorr_weight_decay"] == pytest.approx(0.01)
    assert cfg["training"]["global_batch_size"] == 64
    assert cfg["training"]["micro_batch_size"] == 1
    assert cfg["training"]["grad_accum"] == 64
    assert cfg["training"]["grad_checkpoint"] is False


def test_nebius_run_gate05_script_contracts() -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "nebius_run.sh"
    text = script_path.read_text(encoding="utf-8")

    assert 'glob("step-*")' in text
    assert 'glob("step_*")' not in text
    assert 'LILICORR_LOCAL_WORK="${DRYRUN_ROOT}/work"' in text
    assert "--epochs 3" in text
    assert "--traces-subdir traces_gate05_ar" in text
    assert "--traces-subdir traces_gate05_dspark" in text


def test_nebius_run_gate2_train_speedup_and_ab_contracts() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_text = (repo_root / "scripts" / "nebius_run.sh").read_text(encoding="utf-8")

    # train-25k must lock Lever 1 (cb=512), Lever 2 OFF (B=1, grad_accum=64), Lever 3 (dynamo=64)
    train25k_block = script_text.split("  train-25k)", 1)[1].split("    ;;", 1)[0]
    assert "--lm-head-chunk-blocks 512" in train25k_block
    assert "--dynamo-cache-limit 64" in train25k_block
    assert "--micro-batch-size 1" in train25k_block
    assert "--grad-accum 64" in train25k_block

    # gate2-train-ab subcommand + help entry
    assert "  gate2-train-ab)" in script_text
    ab_block = script_text.split("  gate2-train-ab)", 1)[1].split("    ;;", 1)[0]
    assert 'DRYRUN_ROOT="${LILICORR_LOCAL_WORK}/gate2_train_ab"' in ab_block
    assert "--lm-head-chunk-blocks 64" in ab_block
    assert "--dynamo-cache-limit 8" in ab_block
    assert "--lm-head-chunk-blocks 512" in ab_block
    assert "--dynamo-cache-limit 64" in ab_block
    assert "--grad-accum 16" in ab_block
    assert "--dry-run-steps 5" in ab_block
    assert "gate2_train_speed_ab.json" in ab_block
    assert "gate2-train-ab    Run ~2-min pre-train-25k speed A/B" in script_text

    # Trainer source contracts (non-torch check so local CI always verifies them)
    trainer_text = (repo_root / "src" / "train_lilicorr.py").read_text(encoding="utf-8")
    assert "def resolve_lm_head_chunk_blocks(" in trainer_text
    assert "def configure_dynamo_cache_limits(" in trainer_text
    assert '"--dynamo-cache-limit"' in trainer_text
    assert "F.log_softmax(logits_chunk, dim=-1)" in trainer_text
    assert "F.nll_loss(" in trainer_text
    assert "pad_to_multiple_of: int = DEFAULT_BLOCK_SIZE" in trainer_text


# ---------------------------------------------------------------------------
# 4. PyTorch Stage 4a Trainer Tests (Chunked lm_head, 50/50 Window, Split AdamW, Resume)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed in local test environment")
def test_chunked_lm_head_matches_unchunked_loss_and_grads() -> None:
    from src.extract_hidden_states import SharedTargetWeights
    from src.train_lilicorr import (
        StandaloneLiLiCorrModule,
        build_dflash_qwen3_config,
        compute_modelopt_lilicorr_loss,
    )

    cfg = {
        "target_model": {
            "hidden_size": 32,
            "vocab_size": 128,
            "unpadded_vocab_size": 120,
            "target_layer_ids": [5, 23, 41, 48],
            "final_logit_softcapping": 30.0,
        },
        "drafter": {
            "num_draft_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 64,
            "dflash_block_size": 8,
            "dflash_mask_token_id": 119,
            "dflash_architecture_config": {
                "projector_type": "lilicorr",
                "lilicorr_candidate_topk": 4,
                "lilicorr_hidden_size": 32,
                "lilicorr_factor_dim": 16,
                "lilicorr_num_layers": 1,
                "lilicorr_num_heads": 4,
                "lilicorr_mlp_ratio": 2.0,
                "lilicorr_logit_scale": 8.0,
                "lilicorr_vector_eps": 1e-4,
            },
        },
    }
    torch.manual_seed(123)
    dflash_cfg = build_dflash_qwen3_config(cfg)
    drafter_a = StandaloneLiLiCorrModule(dflash_cfg)
    drafter_b = StandaloneLiLiCorrModule(dflash_cfg)
    drafter_b.load_state_dict(drafter_a.state_dict())

    shared = SharedTargetWeights(
        embed_tokens_weight=torch.randn(128, 32) * 0.1,
        embed_norm_weight=torch.ones(32),
        lm_head_weight=torch.randn(128, 32) * 0.1,
    )
    input_ids = torch.randint(0, 118, (1, 48))
    assistant_mask = torch.zeros((1, 48), dtype=torch.bool)
    assistant_mask[:, 8:] = True
    target_hidden = torch.randn(1, 48, 4 * 32) * 0.1

    gen_a = torch.Generator().manual_seed(77)
    loss_unchunked, _ = compute_modelopt_lilicorr_loss(
        drafter=drafter_a,
        shared_weights=shared,
        input_ids=input_ids,
        assistant_mask=assistant_mask,
        target_hidden=target_hidden,
        block_size=8,
        mask_token_id=119,
        num_anchors=16,
        unpadded_vocab_size=120,
        lm_head_chunk_blocks=0,
        generator=gen_a,
    )
    loss_unchunked.backward()

    gen_b = torch.Generator().manual_seed(77)
    loss_chunked, _ = compute_modelopt_lilicorr_loss(
        drafter=drafter_b,
        shared_weights=shared,
        input_ids=input_ids,
        assistant_mask=assistant_mask,
        target_hidden=target_hidden,
        block_size=8,
        mask_token_id=119,
        num_anchors=16,
        unpadded_vocab_size=120,
        lm_head_chunk_blocks=4,
        generator=gen_b,
    )
    loss_chunked.backward()

    assert torch.allclose(loss_unchunked, loss_chunked, atol=1e-5, rtol=1e-5)
    for (na, pa), (nb, pb) in zip(drafter_a.named_parameters(), drafter_b.named_parameters()):
        assert na == nb
        assert pa.grad is not None and pb.grad is not None
        assert torch.allclose(pa.grad, pb.grad, atol=1e-5, rtol=1e-5), f"Grad mismatch on {na}"


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed in local test environment")
def test_slice_sample_window_tail_alignment_and_prompt_masking() -> None:
    from src.extract_hidden_states import slice_hidden_window
    from src.train_lilicorr import slice_sample_window

    # Prompt = 60 tokens, completion = 60 tokens -> total 120 tokens, max_seq_len = 80
    # Tail window is [40:120], overlapping the last 20 tokens of the prompt!
    sample = {
        "prompt_token_ids": list(range(1000, 1060)),
        "completion_token_ids": list(range(2000, 2060)),
    }
    tail = slice_sample_window(sample, max_seq_len=80, window_mode="tail", teacher_max_model_len=16384)
    assert tail["window_start"] == 40
    assert tail["window_end"] == 120
    assert tail["window_mode"] == "tail"
    assert len(tail["window_ids"]) == 80
    assert tail["window_ids"][0] == 1040
    assert tail["window_ids"][20] == 2000
    assert len(tail["teacher_ids"]) == 120
    # First 20 tokens in tail window are prompt -> False; remaining 60 are assistant -> True
    assert tail["window_mask"][:20].any().item() is False
    assert tail["window_mask"][20:].all().item() is True

    # Aligns 1:1 with slice_hidden_window
    fake_full_hidden = torch.arange(120 * 4, dtype=torch.float32).view(120, 4)
    sliced_h = slice_hidden_window(fake_full_hidden, start=tail["window_start"], end=tail["window_end"])
    assert sliced_h.shape == (80, 4)
    assert torch.equal(sliced_h[0], fake_full_hidden[40])
    assert torch.equal(sliced_h[-1], fake_full_hidden[119])


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed in local test environment")
def test_split_adamw_param_groups_and_grad_ckpt_and_resume_helpers(tmp_path: Path) -> None:
    from src.train_lilicorr import (
        StandaloneLiLiCorrModule,
        build_dflash_qwen3_config,
        build_optimizer_param_groups,
        enable_dflash_gradient_checkpointing,
        find_latest_checkpoint,
        load_init_weights_from_checkpoint,
        save_draft_only_checkpoint,
        skip_resumed_batches,
    )

    cfg = {
        "target_model": {"hidden_size": 32, "vocab_size": 128, "unpadded_vocab_size": 120, "target_layer_ids": [5, 23, 41, 48]},
        "drafter": {
            "num_draft_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 64,
            "dflash_block_size": 8,
            "dflash_mask_token_id": 119,
            "dflash_architecture_config": {
                "projector_type": "lilicorr",
                "lilicorr_candidate_topk": 4,
                "lilicorr_hidden_size": 32,
                "lilicorr_factor_dim": 16,
                "lilicorr_num_layers": 1,
                "lilicorr_num_heads": 4,
            },
        },
    }
    drafter = StandaloneLiLiCorrModule(build_dflash_qwen3_config(cfg))
    groups = build_optimizer_param_groups(drafter)
    assert len(groups) == 2
    by_name = {g["name"]: g for g in groups}
    assert by_name["dflash_backbone"]["lr"] == pytest.approx(6.0e-4)
    assert by_name["dflash_backbone"]["weight_decay"] == pytest.approx(0.0)
    assert by_name["lilicorr_head"]["lr"] == pytest.approx(1.5e-4)
    assert by_name["lilicorr_head"]["weight_decay"] == pytest.approx(0.01)

    # 0 duplicate params, 0 missed params
    all_param_ids = [id(p) for p in drafter.parameters() if p.requires_grad]
    grouped_ids = [id(p) for g in groups for p in g["params"]]
    assert len(grouped_ids) == len(set(grouped_ids)) == len(all_param_ids)
    assert set(grouped_ids) == set(all_param_ids)

    # Gradient checkpointing hook
    n_layers = enable_dflash_gradient_checkpointing(drafter)
    assert n_layers == 2
    assert drafter.gradient_checkpointing is True

    # Mid-epoch checkpoint save + find + init-from
    opt = torch.optim.AdamW(groups)
    local_ckpts = tmp_path / "local_ckpts"
    drive_ckpts = tmp_path / "drive_ckpts"
    saved = save_draft_only_checkpoint(
        drafter=drafter,
        optimizer=opt,
        scheduler=None,
        global_step=5,
        epoch=0,
        samples_seen=320,
        local_ckpt_root=local_ckpts,
        drive_ckpt_root=drive_ckpts,
        samples_seen_in_epoch=320,
        batch_idx_in_epoch=320,
    )
    assert saved.name == "step-00005"
    state_json = json.loads((saved / "trainer_state.json").read_text(encoding="utf-8"))
    assert state_json["global_step"] == 5
    assert state_json["samples_seen_in_epoch"] == 320
    assert state_json["batch_idx_in_epoch"] == 320
    found = find_latest_checkpoint(drive_ckpts, local_ckpts)
    assert found is not None and found.name == saved.name

    drafter2 = StandaloneLiLiCorrModule(build_dflash_qwen3_config(cfg))
    load_init_weights_from_checkpoint(drafter2, saved, device="cpu")
    for k, v in drafter.state_dict().items():
        if "rotary_emb" not in k:
            assert torch.equal(v, drafter2.state_dict()[k])

    # skip_resumed_batches
    assert list(skip_resumed_batches(range(10), 4)) == [4, 5, 6, 7, 8, 9]


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed in local test environment")
def test_resolve_lm_head_chunk_blocks_precedence_and_dynamo_limits() -> None:
    from src.train_lilicorr import (
        configure_dynamo_cache_limits,
        parse_args,
        resolve_lm_head_chunk_blocks,
    )

    # CLI > YAML > default (512)
    assert resolve_lm_head_chunk_blocks(256, {"loss": {"lm_head_chunk_blocks": 128}}) == 256
    assert resolve_lm_head_chunk_blocks(0, {"loss": {"lm_head_chunk_blocks": 128}}) == 0
    assert resolve_lm_head_chunk_blocks(None, {"loss": {"lm_head_chunk_blocks": 128}}) == 128
    assert resolve_lm_head_chunk_blocks(None, {"loss": {}}) == 512
    assert resolve_lm_head_chunk_blocks(None, None) == 512

    parsed_default = parse_args([])
    assert parsed_default.lm_head_chunk_blocks is None
    assert parsed_default.dynamo_cache_limit == 64

    # Dynamo cache limits helper
    dynamo_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
    prev_limit = getattr(dynamo_cfg, "cache_size_limit", None)
    prev_accum = getattr(dynamo_cfg, "accumulated_cache_size_limit", None)
    try:
        lim, acc = configure_dynamo_cache_limits(64)
        assert (lim, acc) == (64, 128)
        if dynamo_cfg is not None:
            assert dynamo_cfg.cache_size_limit == 64
            if hasattr(dynamo_cfg, "accumulated_cache_size_limit"):
                assert dynamo_cfg.accumulated_cache_size_limit == 128
    finally:
        if dynamo_cfg is not None:
            if prev_limit is not None:
                dynamo_cfg.cache_size_limit = prev_limit
            if prev_accum is not None and hasattr(dynamo_cfg, "accumulated_cache_size_limit"):
                dynamo_cfg.accumulated_cache_size_limit = prev_accum


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed in local test environment")
def test_gate2_chunk_blocks_64_vs_512_and_single_log_softmax_parity() -> None:
    import torch.nn.functional as F

    from src.extract_hidden_states import SharedTargetWeights
    from src.train_lilicorr import (
        StandaloneLiLiCorrModule,
        build_dflash_qwen3_config,
        compute_modelopt_lilicorr_loss,
    )

    # 1. Exact parity between single log_softmax reuse and reference F.cross_entropy + logsumexp
    torch.manual_seed(42)
    logits_ref = torch.randn(1, 8, 7, 120, requires_grad=True)
    logits_new = logits_ref.detach().clone().requires_grad_(True)
    targets = torch.randint(0, 120, (1, 8, 7))
    weights = torch.rand(1, 8, 7)
    topk = 4

    ce_ref = F.cross_entropy(logits_ref.reshape(-1, 120), targets.reshape(-1), reduction="none")
    ce_sum_ref = (ce_ref * weights.reshape(-1)).sum()
    with torch.no_grad():
        _, cids_ref = torch.topk(logits_ref.detach(), k=topk, dim=-1)
    cand_lp_ref = torch.gather(logits_ref, -1, cids_ref) - torch.logsumexp(logits_ref, dim=-1, keepdim=True)
    loss_ref = ce_sum_ref + cand_lp_ref.sum()
    loss_ref.backward()

    log_probs = F.log_softmax(logits_new, dim=-1)
    ce_new = F.nll_loss(log_probs.reshape(-1, 120), targets.reshape(-1), reduction="none")
    ce_sum_new = (ce_new * weights.reshape(-1)).sum()
    with torch.no_grad():
        _, cids_new = torch.topk(log_probs.detach(), k=topk, dim=-1)
    cand_lp_new = torch.gather(log_probs, -1, cids_new)
    loss_new = ce_sum_new + cand_lp_new.sum()
    loss_new.backward()

    assert torch.equal(cids_ref, cids_new)
    assert torch.allclose(ce_sum_ref, ce_sum_new, atol=1e-5, rtol=1e-5)
    assert torch.allclose(cand_lp_ref, cand_lp_new, atol=1e-5, rtol=1e-5)
    assert logits_ref.grad is not None and logits_new.grad is not None
    assert torch.allclose(logits_ref.grad, logits_new.grad, atol=1e-4, rtol=1e-4)

    # 2. End-to-end chunk_blocks=64 (checkpointed) vs chunk_blocks=512 (unchunked) on n_blocks=72
    cfg = {
        "target_model": {
            "hidden_size": 32,
            "vocab_size": 128,
            "unpadded_vocab_size": 120,
            "target_layer_ids": [5, 23, 41, 48],
            "final_logit_softcapping": 30.0,
        },
        "drafter": {
            "num_draft_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 64,
            "dflash_block_size": 8,
            "dflash_mask_token_id": 119,
            "dflash_architecture_config": {
                "projector_type": "lilicorr",
                "lilicorr_candidate_topk": 4,
                "lilicorr_hidden_size": 32,
                "lilicorr_factor_dim": 16,
                "lilicorr_num_layers": 1,
                "lilicorr_num_heads": 4,
                "lilicorr_mlp_ratio": 2.0,
                "lilicorr_logit_scale": 8.0,
                "lilicorr_vector_eps": 1e-4,
            },
        },
    }
    torch.manual_seed(321)
    dflash_cfg = build_dflash_qwen3_config(cfg)
    drafter_64 = StandaloneLiLiCorrModule(dflash_cfg)
    drafter_512 = StandaloneLiLiCorrModule(dflash_cfg)
    drafter_512.load_state_dict(drafter_64.state_dict())

    shared = SharedTargetWeights(
        embed_tokens_weight=torch.randn(128, 32) * 0.1,
        embed_norm_weight=torch.ones(32),
        lm_head_weight=torch.randn(128, 32) * 0.1,
    )
    input_ids = torch.randint(0, 118, (1, 96))
    assistant_mask = torch.zeros((1, 96), dtype=torch.bool)
    assistant_mask[:, 8:] = True
    target_hidden = torch.randn(1, 96, 4 * 32) * 0.1

    loss_64, _ = compute_modelopt_lilicorr_loss(
        drafter=drafter_64,
        shared_weights=shared,
        input_ids=input_ids,
        assistant_mask=assistant_mask,
        target_hidden=target_hidden,
        block_size=8,
        mask_token_id=119,
        num_anchors=72,
        unpadded_vocab_size=120,
        lm_head_chunk_blocks=64,
        generator=torch.Generator().manual_seed(99),
    )
    loss_64.backward()

    loss_512, _ = compute_modelopt_lilicorr_loss(
        drafter=drafter_512,
        shared_weights=shared,
        input_ids=input_ids,
        assistant_mask=assistant_mask,
        target_hidden=target_hidden,
        block_size=8,
        mask_token_id=119,
        num_anchors=72,
        unpadded_vocab_size=120,
        lm_head_chunk_blocks=512,
        generator=torch.Generator().manual_seed(99),
    )
    loss_512.backward()

    assert torch.allclose(loss_64, loss_512, atol=1e-5, rtol=1e-5)
    for (n64, p64), (n512, p512) in zip(drafter_64.named_parameters(), drafter_512.named_parameters()):
        assert n64 == n512
        assert p64.grad is not None and p512.grad is not None
        assert torch.allclose(p64.grad, p512.grad, atol=1e-4, rtol=1e-4), f"Grad mismatch on {n64}"
