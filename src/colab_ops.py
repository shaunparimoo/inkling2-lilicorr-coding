"""Colab Pro+ & MCP-safe runtime, storage, heartbeat, and vLLM lifecycle operations."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DRIVE_ROOT = Path(os.environ.get("LILICORR_EXP_ROOT", "/content/drive/MyDrive/inkling2_lilicorr_exp"))
LOCAL_WORK = Path(os.environ.get("LILICORR_LOCAL_WORK", "/content/work"))
LOCAL_LOGS = Path(os.environ.get("LILICORR_LOCAL_LOGS", "/content/logs"))

_SHA256SUMS_NAME = "SHA256SUMS"


class SpotPreemptionMonitor:
    """Signal-safe preemption monitor for Nebius/cloud spot instances (SIGTERM/SIGINT).

    Sets ``self.preempted = True`` upon receiving a termination signal so long-running
    trace generation or training loops can flush their current shard/checkpoint cleanly
    within the cloud provider's grace window.
    """

    def __init__(self) -> None:
        self.preempted: bool = False
        self.received_signal: int | None = None
        self._prev_handlers: dict[int, Any] = {}

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        self.preempted = True
        self.received_signal = signum

    def install(self) -> "SpotPreemptionMonitor":
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                self._prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._handle_signal)
            except (ValueError, OSError):
                # Non-main thread or unsupported platform signal
                pass
        return self

    def uninstall(self) -> None:
        for sig, prev in self._prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
        self._prev_handlers.clear()


def assert_runtime_sku(expected_sku: str) -> str:
    """Assert that the current runtime matches ``expected_sku`` and return the detected SKU.

    Checks ``torch.cuda.get_device_name(0)`` when CUDA is available; otherwise treats
    the runtime as ``"CPU"``. Raises ``RuntimeError`` if ``expected_sku`` is not a
    substring of the detected device name.
    """
    gpu_name = "CPU"
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        gpu_name = "CPU"

    if expected_sku not in gpu_name:
        raise RuntimeError(
            f"WRONG RUNTIME SKU! Expected '{expected_sku}', got '{gpu_name}'."
        )
    return gpu_name


def configure_arch_caches(work_root: Path = LOCAL_WORK) -> dict[str, str]:
    """Configure GPU-architecture-isolated kernel caches and non-flooding env vars.

    Cache root preference order:
      1. ``LILICORR_CACHE_ROOT`` env var (if set and non-empty). Appends
         ``lilicorr_<gpu_arch>`` unless the path already ends with ``<gpu_arch>``.
      2. Persistent local boot NVMe cache ``/home/ubuntu/.cache/lilicorr_<gpu_arch>``
         when ``/home/ubuntu`` exists and is writable (survives Nebius VM stop/start
         and avoids cold Triton/FlashInfer JIT rebuilds).
      3. Fallback ``<work_root>/cache_<gpu_arch>/``.

    Isolates Triton, TorchInductor, vLLM, and FlashInfer caches per GPU architecture
    to prevent cross-architecture binary poisoning when switching between ``sm_90``
    (H100) and ``sm_120`` (RTX PRO 6000 G4).
    """
    work_root = Path(work_root)
    gpu_arch = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            gpu_arch = f"sm_{major}{minor}"
    except ImportError:
        gpu_arch = "cpu"

    cache_base: Path | None = None
    env_cache_root = os.environ.get("LILICORR_CACHE_ROOT", "").strip()
    if env_cache_root:
        override = Path(env_cache_root)
        cache_base = override if override.name.endswith(gpu_arch) else (override / f"lilicorr_{gpu_arch}")
    else:
        ubuntu_home = Path("/home/ubuntu")
        if ubuntu_home.is_dir() and os.access(str(ubuntu_home), os.W_OK | os.X_OK):
            candidate = ubuntu_home / ".cache" / f"lilicorr_{gpu_arch}"
            try:
                candidate.mkdir(parents=True, exist_ok=True)
                cache_base = candidate
            except OSError:
                cache_base = None

    if cache_base is None:
        cache_base = work_root / f"cache_{gpu_arch}"

    triton_dir = cache_base / "triton"
    inductor_dir = cache_base / "inductor"
    vllm_dir = cache_base / "vllm"
    flashinfer_dir = cache_base / "flashinfer"

    for d in (triton_dir, inductor_dir, vllm_dir, flashinfer_dir):
        d.mkdir(parents=True, exist_ok=True)

    env_updates = {
        "TRITON_CACHE_DIR": str(triton_dir),
        "TORCHINDUCTOR_CACHE_DIR": str(inductor_dir),
        "VLLM_CACHE_ROOT": str(vllm_dir),
        "FLASHINFER_WORKSPACE_BASE": str(flashinfer_dir),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TQDM_DISABLE": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "PYTHONUNBUFFERED": "1",
    }
    os.environ.update(env_updates)
    return env_updates


def load_hf_token(secret_name: str = "HF_TOKEN", drive_root: Path = DRIVE_ROOT) -> str:
    """Load the Hugging Face token safely across local, Colab Pro+, and colab-mcp.

    Never hardcodes credentials. Lookup order:
      1. ``os.environ.get(secret_name)``
      2. Private Drive file ``Path(drive_root) / ".hf_token"`` (if present and non-empty).
         Required under ``colab-mcp``, where ``google.colab.userdata.get(...)`` raises
         ``TimeoutException`` because Colab Secrets require interactive UI.
      3. ``google.colab.userdata.get(secret_name)`` (catching all exceptions including
         ``TimeoutException``).

    Raises ``RuntimeError`` if no non-empty token is found.
    """
    token = os.environ.get(secret_name)
    if token and token.strip():
        token = token.strip()
        os.environ[secret_name] = token
        return token

    token = None
    token_file = Path(drive_root) / ".hf_token"
    try:
        if token_file.is_file():
            file_token = token_file.read_text(encoding="utf-8").strip()
            if file_token:
                token = file_token
    except OSError:
        token = None

    if not token:
        try:
            from google.colab import userdata  # type: ignore[import-not-found]

            raw = userdata.get(secret_name)
            if raw and str(raw).strip():
                token = str(raw).strip()
        except Exception:
            token = None

    if not token:
        raise RuntimeError(
            f"Missing Hugging Face token '{secret_name}'. Export {secret_name} in the "
            f"environment, place it in '{token_file}', or configure Google Colab "
            f"Secrets ('{secret_name}')."
        )

    os.environ[secret_name] = token
    return token


def write_heartbeat(path: str | Path, payload: dict[str, Any]) -> None:
    """Atomically write a JSON heartbeat file with an injected UTC ISO timestamp."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    record = dict(payload)
    record["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    encoded = json.dumps(record, indent=2, sort_keys=True) + "\n"

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class SoftStopWatchdog:
    """Monotonic-clock soft-stop watchdog (default 20.0h for 24h Colab Pro+ sessions)."""

    def __init__(self, max_hours: float = 20.0) -> None:
        if max_hours <= 0:
            raise ValueError(f"max_hours must be positive, got {max_hours}")
        self.max_hours = float(max_hours)
        self._start_monotonic = time.monotonic()

    def elapsed_hours(self) -> float:
        """Return elapsed wall-clock hours since watchdog creation."""
        return (time.monotonic() - self._start_monotonic) / 3600.0

    def should_stop(self) -> bool:
        """Return True once elapsed hours reaches or exceeds ``max_hours``."""
        return self.elapsed_hours() >= self.max_hours


def compute_dir_size_bytes(path: Path) -> int:
    """Recursively compute total byte size of all regular files under ``path``."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    total = 0
    for entry in root.rglob("*"):
        if entry.is_file() and not entry.is_symlink():
            total += entry.stat().st_size
    return total


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_sha256sums(directory: Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    files = sorted(
        p
        for p in directory.rglob("*")
        if p.is_file() and not p.is_symlink() and p.name != _SHA256SUMS_NAME
    )
    lines: list[str] = []
    for file_path in files:
        rel = file_path.relative_to(directory).as_posix()
        digest = _sha256_file(file_path)
        checksums[rel] = digest
        lines.append(f"{digest}  {rel}\n")
    sums_path = directory / _SHA256SUMS_NAME
    sums_path.write_text("".join(lines), encoding="utf-8")
    return checksums


def _verify_sha256sums(directory: Path) -> None:
    sums_path = directory / _SHA256SUMS_NAME
    if not sums_path.is_file():
        raise RuntimeError(f"Missing {_SHA256SUMS_NAME} in {directory}")
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected_hash, rel_path = line.split("  ", 1)
        target = directory / rel_path
        if not target.is_file():
            raise RuntimeError(f"Missing file during SHA256 verification: {target}")
        actual_hash = _sha256_file(target)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"SHA256 mismatch for {target}: expected {expected_hash}, got {actual_hash}"
            )


def atomic_sync_dir_to_drive(
    local_dir: Path,
    drive_parent: Path,
    name: str,
    max_bytes: int | None = None,
    keep_latest: int | None = None,
) -> Path:
    """Atomically sync ``local_dir`` to ``drive_parent / name`` with SHA256 verification.

    1. Enforces ``max_bytes`` guard (e.g., 10 GiB to catch accidental target-weight saves).
    2. Writes ``SHA256SUMS`` inside ``local_dir``.
    3. Copies into ``drive_parent / f".staging_{name}"``.
    4. Verifies SHA256 checksums on every copied file in staging.
    5. Atomically promotes staging to ``drive_parent / name``.
    6. Optionally rotates ``drive_parent``, keeping only the ``keep_latest`` newest dirs.
    """
    local_dir = Path(local_dir)
    drive_parent = Path(drive_parent)
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Local directory does not exist: {local_dir}")

    size_bytes = compute_dir_size_bytes(local_dir)
    if max_bytes is not None and size_bytes >= max_bytes:
        raise ValueError(
            f"Refusing to sync '{local_dir}': size {size_bytes} bytes >= "
            f"max_bytes limit {max_bytes} bytes (possible accidental target weight save)."
        )

    _write_sha256sums(local_dir)
    drive_parent.mkdir(parents=True, exist_ok=True)

    staging_dir = drive_parent / f".staging_{name}"
    dest_dir = drive_parent / name
    backup_dir = drive_parent / f".old_{name}"

    if staging_dir.exists():
        shutil.rmtree(staging_dir)

    shutil.copytree(local_dir, staging_dir)
    _verify_sha256sums(staging_dir)

    if backup_dir.exists():
        shutil.rmtree(backup_dir)

    if dest_dir.exists():
        os.replace(dest_dir, backup_dir)
    try:
        os.replace(staging_dir, dest_dir)
    except Exception:
        if backup_dir.exists() and not dest_dir.exists():
            os.replace(backup_dir, dest_dir)
        raise
    finally:
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)

    if keep_latest is not None and keep_latest > 0:
        promoted_dirs = [
            p
            for p in drive_parent.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        ]
        promoted_dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        # Always preserve the newly promoted directory
        kept = [dest_dir]
        for candidate in promoted_dirs:
            if candidate == dest_dir:
                continue
            if len(kept) < keep_latest:
                kept.append(candidate)
            else:
                shutil.rmtree(candidate, ignore_errors=True)

    return dest_dir


def atomic_sync_file_to_drive(local_file: Path, drive_file: Path) -> Path:
    """Atomically sync a single file to Drive via ``.tmp`` copy + SHA256 verify + ``os.replace``."""
    local_file = Path(local_file)
    drive_file = Path(drive_file)
    if not local_file.is_file():
        raise FileNotFoundError(f"Local file does not exist: {local_file}")

    expected_hash = _sha256_file(local_file)
    drive_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = drive_file.parent / f".{drive_file.name}.tmp"

    try:
        shutil.copy2(local_file, tmp_file)
        actual_hash = _sha256_file(tmp_file)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"SHA256 mismatch syncing {local_file} -> {drive_file}: "
                f"expected {expected_hash}, got {actual_hash}"
            )
        os.replace(tmp_file, drive_file)
    except Exception:
        if tmp_file.exists():
            tmp_file.unlink(missing_ok=True)
        raise

    return drive_file


def get_gpu_memory_used_mib() -> int:
    """Query used GPU memory in MiB via ``nvidia-smi``; returns 0 gracefully if no GPU."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return 0

    if result.returncode != 0:
        return 0

    values: list[int] = []
    for line in result.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            values.append(int(float(stripped)))
        except ValueError:
            continue
    return max(values) if values else 0


def _tail_lines(path: Path, n: int = 40) -> str:
    if not path.is_file():
        return "<log file missing>"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])


def start_vllm_server(
    cmd: list[str],
    log_path: Path,
    pid_path: Path,
    health_url: str = "http://127.0.0.1:8000/health",
    timeout_s: int = 420,
) -> int:
    """Start a non-blocking ``vllm serve`` process group and poll ``health_url`` until ready.

    Writes the process group ID (``pgid``) to ``pid_path`` and fast-fails with the last
    40 lines of ``log_path`` if the server exits prematurely or exceeds ``timeout_s``.
    """
    log_path = Path(log_path)
    pid_path = Path(pid_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path.parent.mkdir(parents=True, exist_ok=True)

    log_fh = log_path.open("w", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except Exception:
        log_fh.close()
        raise

    # Child owns the duplicated file descriptor; close parent handle cleanly.
    log_fh.close()

    pgid = os.getpgid(proc.pid)
    pid_path.write_text(f"{pgid}\n", encoding="utf-8")

    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = _tail_lines(log_path, 40)
            raise RuntimeError(
                f"vLLM server exited early with code {rc}.\n"
                f"Last 40 lines of {log_path}:\n{tail}"
            )
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    return pgid
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(1.0)

    # Timed out: terminate process group and raise with log tail.
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    tail = _tail_lines(log_path, 40)
    raise TimeoutError(
        f"vLLM server did not become healthy at {health_url} within {timeout_s}s.\n"
        f"Last 40 lines of {log_path}:\n{tail}"
    )


def _pgid_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def stop_vllm_server(
    pid_path: Path,
    max_vram_mib: int = 500,
    grace_s: float = 15.0,
) -> None:
    """Terminate the vLLM process group (SIGTERM -> SIGKILL) and verify GPU VRAM teardown."""
    pid_path = Path(pid_path)
    if pid_path.is_file():
        raw = pid_path.read_text(encoding="utf-8").strip()
        if raw:
            pgid = int(raw)
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass

            deadline = time.monotonic() + float(grace_s)
            while time.monotonic() < deadline and _pgid_alive(pgid):
                time.sleep(0.5)

            if _pgid_alive(pgid):
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                time.sleep(0.5)
        pid_path.unlink(missing_ok=True)

    vram_deadline = time.monotonic() + 30.0
    while True:
        used_mib = get_gpu_memory_used_mib()
        if used_mib < max_vram_mib:
            return
        if time.monotonic() >= vram_deadline:
            raise RuntimeError(
                f"GPU VRAM remained at {used_mib} MiB (>= {max_vram_mib} MiB) "
                "after stopping vLLM server."
            )
        time.sleep(1.0)
