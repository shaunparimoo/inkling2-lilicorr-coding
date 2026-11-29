#!/usr/bin/env python3
"""Idempotent, reversible vLLM 0.34.1+ patcher for Inkling-2-Mini LiLiCorr serving.

Installs ``patches/vllm_inkling2_lilicorr.py`` into the installed ``vllm`` package,
registers ``method="lilicorr"`` in ``vllm/config/speculative.py`` and
``vllm/v1/worker/gpu/spec_decode/speculator_config.py``, and registers
``Inkling2LiLiCorrModel`` in ``vllm/model_executor/models/registry.py`` so every
vLLM API / worker subprocess resolves ``method="lilicorr"`` automatically.

Usage:
    python3 patches/apply_vllm_lilicorr_patch.py --apply [--vllm-root /path/to/vllm]
    python3 patches/apply_vllm_lilicorr_patch.py --check [--vllm-root /path/to/vllm]
    python3 patches/apply_vllm_lilicorr_patch.py --revert [--vllm-root /path/to/vllm]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

PATCH_MARKER = "# [INKLING2_LILICORR_PATCH_V4]"
LILICORR_CONFIG_QUALNAME = (
    "vllm.v1.worker.gpu.spec_decode.lilicorr_inkling2_config."
    "Inkling2LiLiCorrSpeculatorConfig"
)
MANIFEST_NAME = ".inkling2_lilicorr_patch_manifest.json"
SOURCE_MODULE = Path(__file__).resolve().parent / "vllm_inkling2_lilicorr.py"
SOURCE_CONFIG_MODULE = (
    Path(__file__).resolve().parent / "vllm_inkling2_lilicorr_config.py"
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_vllm_root(explicit_root: Path | None = None) -> Path:
    """Resolve the installed ``vllm`` package root directory."""
    if explicit_root is not None:
        root = explicit_root.resolve()
        if not (root / "config" / "speculative.py").exists():
            raise FileNotFoundError(
                f"Invalid --vllm-root {root}: missing config/speculative.py"
            )
        return root

    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(
            "Could not auto-detect installed `vllm` package. Pass --vllm-root explicitly."
        )
    root = Path(next(iter(spec.submodule_search_locations))).resolve()
    if not (root / "config" / "speculative.py").exists():
        raise FileNotFoundError(
            f"Detected vllm at {root}, but config/speculative.py is missing."
        )
    return root


def _backup_file(path: Path, backup_dir: Path, vllm_root: Path) -> Path:
    rel = path.relative_to(vllm_root)
    dst = backup_dir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(path, dst)
    return dst


def _patch_speculative_config(path: Path) -> bool:
    """Ensure ``method="lilicorr"`` is accepted by ``vllm/config/speculative.py``.

    On vLLM 0.34.1+ (which has ``registered_speculative_methods`` and
    ``get_custom_speculator_config_class``), ``SpeculativeConfig._validate_method``
    and ``SpeculativeConfig.__post_init__`` natively accept custom methods
    registered via ``register_speculative_method("lilicorr", ...)`` and map
    ``custom_method="lilicorr"`` -> ``method=base_method ("dflash")``. We leave
    ``DFlashModelTypes`` untouched so custom registration never collides with
    built-in method sets, and append an idempotent registration guard at the
    bottom of ``speculative.py`` as a belt-and-suspenders check.

    On legacy vLLM layouts without ``registered_speculative_methods``, we fall
    back to extending ``DFlashModelTypes`` / ``SpeculativeMethod``.
    """
    text = path.read_text(encoding="utf-8")
    if PATCH_MARKER in text:
        return False

    if (
        "registered_speculative_methods" in text
        and "get_custom_speculator_config_class" in text
    ):
        snippet = f"""

{PATCH_MARKER}
def _ensure_inkling2_lilicorr_registered() -> None:
    if "lilicorr" in registered_speculative_methods():
        return
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        register_speculative_method,
    )

    register_speculative_method("lilicorr", {LILICORR_CONFIG_QUALNAME!r})


_ensure_inkling2_lilicorr_registered()
"""
        path.write_text(text + snippet, encoding="utf-8")
        return True

    target = 'DFlashModelTypes = Literal["dflash"]'
    replacement = (
        f'DFlashModelTypes = Literal["dflash", "lilicorr"]  {PATCH_MARKER}'
    )
    if target in text:
        text = text.replace(target, replacement, 1)
    else:
        anchor = "SpeculativeMethod = Literal["
        if anchor not in text:
            raise RuntimeError(
                f"Could not find registered_speculative_methods, DFlashModelTypes, "
                f"or SpeculativeMethod in {path}"
            )
        text = text.replace(
            anchor,
            f'{anchor}\n    "lilicorr",  {PATCH_MARKER}',
            1,
        )
    path.write_text(text, encoding="utf-8")
    return True


def _patch_speculator_config(path: Path) -> bool:
    """Register ``lilicorr`` in ``vllm/v1/worker/gpu/spec_decode/speculator_config.py``.

    Imports ONLY the cycle-free ``lilicorr_inkling2_config`` module (which has
    zero ``vllm.config`` runtime imports), avoiding the circular import during
    ``vllm.config.speculative`` initialization.
    """
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    if PATCH_MARKER in text:
        return False

    snippet = f"""

{PATCH_MARKER}
def _register_inkling2_lilicorr_method() -> None:
    import logging

    try:
        if "lilicorr" in registered_speculative_methods():
            return
        if "_CUSTOM_CONFIGS" in globals():
            _CUSTOM_CONFIGS["lilicorr"] = {LILICORR_CONFIG_QUALNAME!r}
        else:
            register_speculative_method("lilicorr", {LILICORR_CONFIG_QUALNAME!r})
    except Exception:
        logging.getLogger(__name__).exception(
            "Failed to register Inkling2 LiLiCorr speculative method."
        )


_register_inkling2_lilicorr_method()
"""
    path.write_text(text + snippet, encoding="utf-8")
    return True


def _patch_model_registry(path: Path) -> bool:
    """Register ``Inkling2LiLiCorrModel`` lazily in ``vllm/model_executor/models/registry.py``.

    Calls ``ModelRegistry.register_model`` with lazy ``module:ClassName`` strings
    (since ``ModelRegistry`` is already instantiated before the end of
    ``registry.py``; mutating ``_SPECULATIVE_DECODING_MODELS`` after construction
    has no effect).
    """
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    if PATCH_MARKER in text:
        return False

    snippet = f"""

{PATCH_MARKER}
def _register_inkling2_lilicorr_models() -> None:
    import logging

    try:
        ModelRegistry.register_model(
            "Inkling2LiLiCorrModel",
            "vllm.v1.worker.gpu.spec_decode.lilicorr_inkling2:Inkling2LiLiCorrModel",
        )
        ModelRegistry.register_model(
            "DFlashInkling2LiLiCorrModel",
            "vllm.v1.worker.gpu.spec_decode.lilicorr_inkling2:Inkling2LiLiCorrModel",
        )
        ModelRegistry.register_model(
            "LiLiCorrDraftModel",
            "vllm.v1.worker.gpu.spec_decode.lilicorr_inkling2:Inkling2LiLiCorrModel",
        )
    except Exception:
        logging.getLogger(__name__).exception(
            "Failed to register Inkling2LiLiCorrModel in vLLM ModelRegistry."
        )


_register_inkling2_lilicorr_models()
"""
    path.write_text(text + snippet, encoding="utf-8")
    return True


def apply_patch(vllm_root: Path) -> dict[str, Any]:
    """Apply the LiLiCorr patch idempotently with backups and a verification manifest.

    If an older patch version (e.g. V1) is currently installed, cleanly reverts
    it to pristine backups before applying the current patch version.
    """
    if not SOURCE_MODULE.exists():
        raise FileNotFoundError(f"Missing source module: {SOURCE_MODULE}")
    if not SOURCE_CONFIG_MODULE.exists():
        raise FileNotFoundError(f"Missing source config module: {SOURCE_CONFIG_MODULE}")

    manifest_path = vllm_root / MANIFEST_NAME
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
        if existing.get("patch_marker") != PATCH_MARKER:
            revert_patch(vllm_root)

    backup_dir = vllm_root / ".inkling2_lilicorr_backups"

    spec_decode_dir = vllm_root / "v1" / "worker" / "gpu" / "spec_decode"
    spec_decode_dir.mkdir(parents=True, exist_ok=True)
    installed_config_module = spec_decode_dir / "lilicorr_inkling2_config.py"
    installed_module = spec_decode_dir / "lilicorr_inkling2.py"
    shutil.copy2(SOURCE_CONFIG_MODULE, installed_config_module)
    shutil.copy2(SOURCE_MODULE, installed_module)

    targets = [
        (vllm_root / "config" / "speculative.py", _patch_speculative_config),
        (spec_decode_dir / "speculator_config.py", _patch_speculator_config),
        (vllm_root / "model_executor" / "models" / "registry.py", _patch_model_registry),
    ]

    patched_files: list[dict[str, str]] = []
    for target_path, patch_fn in targets:
        if not target_path.exists():
            continue
        backup_path = _backup_file(target_path, backup_dir, vllm_root)
        patch_fn(target_path)
        patched_files.append(
            {
                "rel_path": str(target_path.relative_to(vllm_root)),
                "backup_rel_path": str(backup_path.relative_to(vllm_root)),
                "sha256": _sha256(target_path),
            }
        )

    manifest = {
        "patch_marker": PATCH_MARKER,
        "vllm_root": str(vllm_root),
        "installed_files": [
            {
                "rel_path": str(installed_config_module.relative_to(vllm_root)),
                "sha256": _sha256(installed_config_module),
            },
            {
                "rel_path": str(installed_module.relative_to(vllm_root)),
                "sha256": _sha256(installed_module),
            },
        ],
        "patched_files": patched_files,
        "backup_dir": str(backup_dir.relative_to(vllm_root)),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def check_patch(vllm_root: Path) -> dict[str, Any]:
    """Verify the LiLiCorr patch is active and matches its manifest."""
    manifest_path = vllm_root / MANIFEST_NAME
    if not manifest_path.exists():
        return {
            "active": False,
            "vllm_root": str(vllm_root),
            "reason": f"Missing patch manifest {manifest_path}",
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []

    for item in manifest.get("installed_files", []):
        p = vllm_root / item["rel_path"]
        if not p.exists():
            errors.append(f"Missing installed file: {item['rel_path']}")
        elif _sha256(p) != item["sha256"]:
            errors.append(f"SHA256 mismatch for installed file: {item['rel_path']}")

    for item in manifest.get("patched_files", []):
        p = vllm_root / item["rel_path"]
        if not p.exists():
            errors.append(f"Missing patched file: {item['rel_path']}")
            continue
        content = p.read_text(encoding="utf-8")
        if PATCH_MARKER not in content:
            errors.append(f"Patch marker missing in {item['rel_path']}")
        elif _sha256(p) != item["sha256"]:
            errors.append(f"SHA256 mismatch for patched file: {item['rel_path']}")

    return {
        "active": len(errors) == 0,
        "vllm_root": str(vllm_root),
        "errors": errors,
        "installed_count": len(manifest.get("installed_files", [])),
        "patched_count": len(manifest.get("patched_files", [])),
    }


def revert_patch(vllm_root: Path) -> dict[str, Any]:
    """Cleanly restore all backed-up vLLM files and remove installed LiLiCorr files."""
    manifest_path = vllm_root / MANIFEST_NAME
    if not manifest_path.exists():
        return {
            "reverted": True,
            "vllm_root": str(vllm_root),
            "note": "No patch manifest found (already clean).",
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    restored: list[str] = []
    removed: list[str] = []

    for item in manifest.get("patched_files", []):
        target = vllm_root / item["rel_path"]
        backup = vllm_root / item["backup_rel_path"]
        if backup.exists():
            shutil.copy2(backup, target)
            restored.append(item["rel_path"])

    for item in manifest.get("installed_files", []):
        target = vllm_root / item["rel_path"]
        if target.exists():
            target.unlink()
            removed.append(item["rel_path"])

    backup_dir = vllm_root / manifest.get("backup_dir", ".inkling2_lilicorr_backups")
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    manifest_path.unlink(missing_ok=True)

    return {
        "reverted": True,
        "vllm_root": str(vllm_root),
        "restored": restored,
        "removed": removed,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Idempotent, reversible vLLM LiLiCorr serving patcher"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--apply", action="store_true", help="Apply vLLM LiLiCorr patch")
    group.add_argument("--check", action="store_true", help="Verify patch is active")
    group.add_argument("--revert", action="store_true", help="Revert patch and restore backups")
    parser.add_argument(
        "--vllm-root",
        type=Path,
        default=None,
        help="Path to installed vllm package root (auto-detected if omitted)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        vllm_root = detect_vllm_root(args.vllm_root)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        return 1

    if args.apply:
        res = apply_patch(vllm_root)
        check = check_patch(vllm_root)
        print(json.dumps({"action": "apply", "manifest": res, "check": check}, indent=2))
        return 0 if check["active"] else 1
    if args.check:
        res = check_patch(vllm_root)
        print(json.dumps({"action": "check", **res}, indent=2))
        return 0 if res["active"] else 1
    if args.revert:
        res = revert_patch(vllm_root)
        print(json.dumps({"action": "revert", **res}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
