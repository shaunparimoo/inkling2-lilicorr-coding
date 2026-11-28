"""Unit tests for src/colab_ops.py: heartbeats, watchdog, atomic Drive sync, tokens, and SKU guard."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from src import colab_ops
from src.colab_ops import (
    SoftStopWatchdog,
    assert_runtime_sku,
    atomic_sync_dir_to_drive,
    atomic_sync_file_to_drive,
    compute_dir_size_bytes,
    load_hf_token,
    write_heartbeat,
)


def test_write_heartbeat_atomic_json_and_utc_timestamp(tmp_path: Path) -> None:
    hb_path = tmp_path / "logs" / "heartbeat.json"
    write_heartbeat(hb_path, {"stage": "stage4", "step": 42, "loss": 1.23})

    assert hb_path.is_file()
    data = json.loads(hb_path.read_text(encoding="utf-8"))
    assert data["stage"] == "stage4"
    assert data["step"] == 42
    assert data["loss"] == 1.23
    assert "timestamp_utc" in data
    assert data["timestamp_utc"].endswith("+00:00") or data["timestamp_utc"].endswith("Z")

    # No leftover temp files in directory
    leftovers = [p.name for p in hb_path.parent.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_soft_stop_watchdog(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError):
        SoftStopWatchdog(max_hours=0.0)
    with pytest.raises(ValueError):
        SoftStopWatchdog(max_hours=-1.0)

    now = [1000.0]
    monkeypatch.setattr(colab_ops.time, "monotonic", lambda: now[0])

    wd = SoftStopWatchdog(max_hours=20.0)
    assert wd.elapsed_hours() == pytest.approx(0.0)
    assert wd.should_stop() is False

    now[0] += 19.5 * 3600.0
    assert wd.elapsed_hours() == pytest.approx(19.5)
    assert wd.should_stop() is False

    now[0] += 0.5 * 3600.0
    assert wd.elapsed_hours() == pytest.approx(20.0)
    assert wd.should_stop() is True


def test_compute_dir_size_bytes(tmp_path: Path) -> None:
    d = tmp_path / "data"
    sub = d / "nested"
    sub.mkdir(parents=True)
    (d / "a.bin").write_bytes(b"a" * 100)
    (sub / "b.bin").write_bytes(b"b" * 250)

    assert compute_dir_size_bytes(d) == 350

    with pytest.raises(FileNotFoundError):
        compute_dir_size_bytes(tmp_path / "does_not_exist")


def test_atomic_sync_dir_to_drive_sha256_max_bytes_and_rotation(tmp_path: Path) -> None:
    drive_parent = tmp_path / "drive_ckpts"

    # Helper to create a small checkpoint dir
    def make_ckpt(name: str, payload: bytes) -> Path:
        p = tmp_path / "local" / name
        p.mkdir(parents=True, exist_ok=True)
        (p / "weights.bin").write_bytes(payload)
        (p / "meta.json").write_text(json.dumps({"name": name}), encoding="utf-8")
        return p

    # 1. Enforce max_bytes guard (must raise ValueError and leave drive untouched)
    oversized = make_ckpt("ckpt_big", b"x" * 2048)
    with pytest.raises(ValueError, match="max_bytes"):
        atomic_sync_dir_to_drive(oversized, drive_parent, "ckpt_big", max_bytes=1024)
    assert not (drive_parent / "ckpt_big").exists()

    # 2. Sync 3 checkpoints sequentially with keep_latest=2
    for idx, ckpt_name in enumerate(["ckpt_001", "ckpt_002", "ckpt_003"]):
        src = make_ckpt(ckpt_name, f"payload_{idx}".encode("utf-8"))
        dest = atomic_sync_dir_to_drive(
            src, drive_parent, ckpt_name, max_bytes=10_000, keep_latest=2
        )
        assert dest.is_dir()
        sums_file = dest / "SHA256SUMS"
        assert sums_file.is_file()
        sums_text = sums_file.read_text(encoding="utf-8")
        assert "weights.bin" in sums_text
        assert "meta.json" in sums_text
        # Bump mtime cleanly so rotation order is deterministic across fast filesystems
        t = time.time() + idx * 10
        os.utime(dest, (t, t))

    # 3. Verify rotation kept strictly the 2 newest dirs and left zero .staging_* / .old_* dirs
    entries = sorted(p.name for p in drive_parent.iterdir())
    assert entries == ["ckpt_002", "ckpt_003"]
    assert not any(p.name.startswith(".staging_") or p.name.startswith(".old_") for p in drive_parent.iterdir())


def test_atomic_sync_file_to_drive(tmp_path: Path) -> None:
    src = tmp_path / "local" / "shard_0000.parquet"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"parquet-zstd-payload-1234567890")

    dest = tmp_path / "drive" / "traces" / "shard_0000.parquet"
    out = atomic_sync_file_to_drive(src, dest)

    assert out == dest
    assert dest.read_bytes() == src.read_bytes()
    assert [p.name for p in dest.parent.iterdir()] == ["shard_0000.parquet"]

    with pytest.raises(FileNotFoundError):
        atomic_sync_file_to_drive(tmp_path / "missing.bin", dest)


def test_load_hf_token(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TEST_HF_TOKEN_VAR", "  dummy_token_for_unit_test_only  ")
    tok = load_hf_token("TEST_HF_TOKEN_VAR", drive_root=tmp_path)
    assert tok == "dummy_token_for_unit_test_only"

    monkeypatch.delenv("TEST_HF_TOKEN_VAR", raising=False)
    with pytest.raises(RuntimeError, match="Missing Hugging Face token"):
        load_hf_token("TEST_HF_TOKEN_VAR", drive_root=tmp_path)


def test_load_hf_token_drive_file_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("TEST_HF_TOKEN_FALLBACK", raising=False)
    token_file = tmp_path / ".hf_token"
    token_file.write_text("  unit_test_drive_fallback_token \n", encoding="utf-8")

    # 1. Falls back to drive_root / ".hf_token" when env var is unset
    tok = load_hf_token("TEST_HF_TOKEN_FALLBACK", drive_root=tmp_path)
    assert tok == "unit_test_drive_fallback_token"
    assert os.environ["TEST_HF_TOKEN_FALLBACK"] == "unit_test_drive_fallback_token"

    # 2. Env var takes precedence over .hf_token file
    monkeypatch.setenv("TEST_HF_TOKEN_FALLBACK", "env_override_token")
    assert load_hf_token("TEST_HF_TOKEN_FALLBACK", drive_root=tmp_path) == "env_override_token"

    # 3. Empty/whitespace-only .hf_token file is ignored and raises RuntimeError
    monkeypatch.delenv("TEST_HF_TOKEN_FALLBACK", raising=False)
    token_file.write_text("   \n\t  ", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Missing Hugging Face token"):
        load_hf_token("TEST_HF_TOKEN_FALLBACK", drive_root=tmp_path)


def test_assert_runtime_sku_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        import torch

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    except ImportError:
        pass
    assert assert_runtime_sku("CPU") == "CPU"
    with pytest.raises(RuntimeError, match="WRONG RUNTIME SKU"):
        assert_runtime_sku("H100")


def test_resolve_language_model_parts_inkling2_loop() -> None:
    import types

    from src.stage0_inspect import _drop_vision_tower, _resolve_language_model_parts

    text_model = types.SimpleNamespace(
        layers=[types.SimpleNamespace(idx=i) for i in range(24)],
        norm=types.SimpleNamespace(name="Inkling2LoopRMSNorm"),
    )
    outer_model = types.SimpleNamespace(
        language_model=text_model,
        vision_tower=types.SimpleNamespace(name="vision_tower"),
    )
    lm_head_mock = types.SimpleNamespace(in_features=2304, out_features=200058)
    mock_model = types.SimpleNamespace(
        model=outer_model,
        lm_head=lm_head_mock,
        logit_softcap=types.SimpleNamespace(softcap=30.0),
    )

    lm, layers, norm, lm_head = _resolve_language_model_parts(mock_model)
    assert lm is text_model
    assert layers is text_model.layers
    assert len(layers) == 24
    assert norm is text_model.norm
    assert lm_head is lm_head_mock
    assert lm_head.out_features == 200058

    dropped = _drop_vision_tower(mock_model)
    assert "model.vision_tower" in dropped
    assert not hasattr(mock_model.model, "vision_tower")

    # Verify train_lilicorr resolver matches identical nesting when torch is real
    try:
        from src.train_lilicorr import _resolve_language_model_parts as train_resolve

        t_lm, t_layers, t_norm, t_head = train_resolve(mock_model)
        assert t_lm is text_model
        assert t_layers is text_model.layers
        assert t_norm is text_model.norm
        assert t_head is lm_head_mock
    except ImportError:
        pass


def test_numerics_unpadded_and_padded_vocab_logits() -> None:
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "isneginf"):
        pytest.skip("real PyTorch not installed in local test environment")
    import torch.nn as nn

    from src.numerics import (
        UNPADDED_VOCAB_SIZE,
        VOCAB_SIZE,
        apply_softcap_and_vocab_mask,
        chunked_lm_head_softcap_kl,
    )

    # Unpadded HF lm_head (200,058 out_features)
    logits_unpadded = torch.randn(2, UNPADDED_VOCAB_SIZE)
    out_unpadded = apply_softcap_and_vocab_mask(logits_unpadded)
    assert out_unpadded.shape == (2, UNPADDED_VOCAB_SIZE)
    assert torch.isfinite(out_unpadded).all()

    # Padded vocab (201,024 out_features)
    logits_padded = torch.randn(2, VOCAB_SIZE)
    out_padded = apply_softcap_and_vocab_mask(logits_padded)
    assert out_padded.shape == (2, VOCAB_SIZE)
    assert torch.isfinite(out_padded[:, :UNPADDED_VOCAB_SIZE]).all()
    assert torch.isneginf(out_padded[:, UNPADDED_VOCAB_SIZE:]).all()

    # chunked_lm_head_softcap_kl with unpadded 200,058 head
    head = nn.Linear(8, UNPADDED_VOCAB_SIZE, bias=False)
    h = torch.randn(4, 8, requires_grad=True)
    kl = chunked_lm_head_softcap_kl(h, h.detach(), head, chunk_size=2)
    assert kl.ndim == 0 and torch.isfinite(kl) and kl.item() == pytest.approx(0.0, abs=1e-5)


def test_spot_preemption_monitor_handles_sigterm() -> None:
    import signal

    mon = colab_ops.SpotPreemptionMonitor().install()
    try:
        assert mon.preempted is False
        assert mon.received_signal is None
        os.kill(os.getpid(), signal.SIGTERM)
        assert mon.preempted is True
        assert mon.received_signal == signal.SIGTERM
    finally:
        mon.uninstall()
