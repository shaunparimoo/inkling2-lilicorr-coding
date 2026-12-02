from __future__ import annotations

from pathlib import Path

import pytest

try:
    import torch
    import torch.utils  # noqa: F401

    HAS_REAL_TORCH = hasattr(torch, "Tensor") and hasattr(torch, "nn")
except Exception:
    HAS_REAL_TORCH = False


def test_step_cols_broadcast_in_vllm_patch() -> None:
    patch_path = Path(__file__).resolve().parents[1] / "patches" / "vllm_inkling2_lilicorr.py"
    text = patch_path.read_text(encoding="utf-8")
    assert ".expand(self.num_speculative_steps, self.max_num_reqs)" in text
    assert "self._step_cols[s, :num_reqs]" in text
    assert "if force_triton or current_platform.is_device_capability_family(120):" in text


def test_parse_suite_caps_and_stochastic_reps() -> None:
    from src.benchmark_vllm import parse_args, parse_suite_caps

    assert parse_suite_caps(None) == {}
    assert parse_suite_caps("") == {}
    assert parse_suite_caps("mbpp_plus=100, ood_control=50") == {
        "mbpp_plus": 100,
        "ood_control": 50,
    }
    args = parse_args(
        [
            "--arm",
            "run_a_ar",
            "--suite-caps",
            "mbpp_plus=100,ood_control=50",
            "--stochastic-reps",
            "1",
        ]
    )
    assert args.suite_caps == "mbpp_plus=100,ood_control=50"
    assert args.stochastic_reps == 1


@pytest.mark.skipif(not HAS_REAL_TORCH, reason="real PyTorch not installed in local test environment")
def test_slice_sample_window_forces_tail_when_prefix_has_no_valid_anchors() -> None:
    from src.train_lilicorr import sample_dflash_anchors, slice_sample_window

    # Prompt covers 122 tokens out of 128 prefix -> 0 valid anchors at block_size=8 in prefix!
    max_seq_len = 128
    block_size = 8
    prompt_ids = list(range(100, 100 + 122))
    comp_ids = list(range(500, 500 + 80))
    sample = {
        "prompt_token_ids": prompt_ids,
        "completion_token_ids": comp_ids,
    }

    sliced = slice_sample_window(
        sample,
        max_seq_len=max_seq_len,
        window_mode="prefix",
        block_size=block_size,
        teacher_max_model_len=512,
    )
    assert sliced["window_mode"] == "tail_forced"
    assert sliced["window_start"] == len(prompt_ids) + len(comp_ids) - max_seq_len
    assert sliced["window_end"] == len(prompt_ids) + len(comp_ids)
    anchors, keep = sample_dflash_anchors(
        sliced["window_mask"].unsqueeze(0).float(), block_size=block_size, num_anchors=64
    )
    assert anchors.shape[1] > 0 and bool(keep.any().item())

    # Conversely, when prompt is short enough that prefix HAS valid anchors, prefix stays prefix
    short_prompt_sample = {
        "prompt_token_ids": list(range(100, 140)),
        "completion_token_ids": list(range(500, 700)),
    }
    sliced_ok = slice_sample_window(
        short_prompt_sample,
        max_seq_len=max_seq_len,
        window_mode="prefix",
        block_size=block_size,
        teacher_max_model_len=512,
    )
    assert sliced_ok["window_mode"] == "prefix"
    assert sliced_ok["window_start"] == 0
    assert sliced_ok["window_end"] == max_seq_len


@pytest.mark.skipif(not HAS_REAL_TORCH, reason="real PyTorch not installed in local test environment")
def test_async_drive_syncer_saves_atomically_and_propagates_errors(tmp_path: Path) -> None:
    from src.train_lilicorr import AsyncDriveSyncer, save_draft_only_checkpoint

    model = torch.nn.Linear(8, 8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    local_root = tmp_path / "local_ckpts"
    drive_root = tmp_path / "drive_ckpts"
    local_root.mkdir()
    drive_root.mkdir()

    syncer = AsyncDriveSyncer()
    dest = save_draft_only_checkpoint(
        drafter=model,
        optimizer=opt,
        scheduler=None,
        global_step=50,
        epoch=1,
        samples_seen=3200,
        local_ckpt_root=local_root,
        drive_ckpt_root=drive_root,
        keep_latest=2,
        async_syncer=syncer,
    )
    synced = syncer.wait()
    assert synced == dest
    assert (dest / "drafter.safetensors").is_file()
    assert (dest / "trainer_state.json").is_file()
    assert syncer.last_sync_utc != ""

    syncer.submit(
        local_dir=tmp_path / "does_not_exist",
        drive_parent=drive_root,
        name="step-00999",
        max_bytes=1024 * 1024,
        keep_latest=2,
        local_ckpt_root=local_root,
        size_bytes=10,
    )
    with pytest.raises(RuntimeError, match="Async Drive checkpoint sync failed"):
        syncer.wait()


@pytest.mark.skipif(not HAS_REAL_TORCH, reason="real PyTorch not installed in local test environment")
def test_train_lilicorr_b200_cli_flags() -> None:
    from src.train_lilicorr import parse_args

    defaults = parse_args([])
    assert defaults.teacher_max_num_seqs == 1
    assert defaults.teacher_max_num_batched_tokens == 2048
    assert defaults.no_async_ckpt is False

    b200 = parse_args(
        [
            "--micro-batch-size",
            "2",
            "--grad-accum",
            "32",
            "--teacher-max-num-seqs",
            "2",
            "--teacher-max-num-batched-tokens",
            "4096",
            "--no-async-ckpt",
        ]
    )
    assert b200.micro_batch_size == 2
    assert b200.grad_accum == 32
    assert b200.teacher_max_num_seqs == 2
    assert b200.teacher_max_num_batched_tokens == 4096
    assert b200.no_async_ckpt is True
