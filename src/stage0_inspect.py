#!/usr/bin/env python3
"""Stage 0 environment, architecture, vLLM, tap-parity, VRAM, and resume audit.

Implements runnable verification checks for Gates G0.1-G0.5 in
`docs/refined_experiment_plan.md`:
  - G0.1 (env): CUDA arch fatbin check (sm_90 + sm_120), Drive free space >= 50 GB,
    HF_TOKEN auth + gated Nemotron-v2 access, Inkling-2-Mini config/tokenizer/template
    inspection, Model-Optimizer & vLLM source inspection.
  - G0.2 (vllm): vLLM Inkling2/DSpark/DFlashSpeculator source probe + live AR vs
    DSpark smoke test (probabilistic drafting, CUDA graphs vs eager, VRAM teardown).
  - G0.3 (taps): HF LoopedVisitTapRecorder [5, 23, 41, 48] shape, right-padding
    invariance, and cosine similarity >= 0.999 vs reference/vLLM taps.
  - G0.4 (vram): 10-step HF BF16 teacher throughput & peak VRAM probe with
    anchor-slicing + C=1024 chunked lm_head -> OPTION_A_H100 / OPTION_A_G4 / OPTION_C_RING_BUFFER.
  - G0.5 (resume): End-to-end kill-and-resume test for Parquet+zstd trace shard
    and draft-only checkpoint atomic Drive sync + SHA256 verification.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as `python src/stage0_inspect.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.colab_ops import (
    DRIVE_ROOT,
    LOCAL_LOGS,
    LOCAL_WORK,
    assert_runtime_sku,
    atomic_sync_dir_to_drive,
    atomic_sync_file_to_drive,
    compute_dir_size_bytes,
    configure_arch_caches,
    get_gpu_memory_used_mib,
    load_hf_token,
    start_vllm_server,
    stop_vllm_server,
)
try:
    from src.numerics import (
        HIDDEN_SIZE,
        INKLING2_TAP_VISITS,
        LOGIT_SOFT_CAP,
        UNPADDED_VOCAB_SIZE,
        VOCAB_SIZE,
        LoopedVisitTapRecorder,
        apply_softcap_and_vocab_mask,
        assert_right_padded,
        chunked_lm_head_softcap_kl,
    )
except ImportError:  # Allows --mode resume / --help on environments without torch installed
    VOCAB_SIZE = 201024
    UNPADDED_VOCAB_SIZE = 200058
    LOGIT_SOFT_CAP = 30.0
    HIDDEN_SIZE = 2304
    INKLING2_TAP_VISITS = (5, 23, 41, 48)
    LoopedVisitTapRecorder = None  # type: ignore[assignment]
    apply_softcap_and_vocab_mask = None  # type: ignore[assignment]
    assert_right_padded = None  # type: ignore[assignment]
    chunked_lm_head_softcap_kl = None  # type: ignore[assignment]

SPECIAL_TOKEN_NAMES = (
    "<|message_system|>",
    "<|message_user|>",
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_invoke_tool_json|>",
    "<|end_message|>",
)

SMOKE_PROMPTS = (
    "Write a Python function `two_sum(nums, target)` that returns indices of two numbers adding to target.",
    "Implement binary search in C++ with O(log n) complexity and handle empty arrays.",
    "Write a Python function to check if a directed graph has a cycle using Kahn's algorithm.",
    "Fix this Python bug: `def fib(n): return fib(n-1) + fib(n-2)` so it runs in O(n) time.",
    "Write a Python function `merge_intervals(intervals)` that merges overlapping intervals.",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _detect_multiturn_thinking_strip(template_text: str) -> dict[str, Any]:
    """Heuristically inspect chat_template.jinja for multi-turn thinking stripping."""
    has_thinking_token = "<|content_thinking|>" in template_text
    has_text_token = "<|content_text|>" in template_text
    has_reasoning_effort = "reasoning_effort" in template_text
    # Look for Jinja conditionals checking loop.last / last_user_idx around thinking/reasoning
    strip_patterns = [
        r"loop\.last",
        r"last_query_index",
        r"last_user",
        r"index0\s*>\s*",
        r"reasoning_content",
    ]
    matched = [p for p in strip_patterns if re.search(p, template_text)]
    likely_strips_prior_thinking = bool(
        has_thinking_token
        and any(p in matched for p in (r"loop\.last", r"last_query_index", r"last_user", r"index0\s*>\s*"))
    )
    return {
        "has_content_thinking_token": has_thinking_token,
        "has_content_text_token": has_text_token,
        "has_reasoning_effort_var": has_reasoning_effort,
        "matched_history_patterns": matched,
        "strips_prior_thinking_in_multiturn": likely_strips_prior_thinking,
    }


def _inspect_inkling2_hf_files(model_id: str, hf_token: str | None) -> dict[str, Any]:
    """Download and inspect Inkling-2-Mini config, tokenizer, template, and mtp header."""
    result: dict[str, Any] = {"model_id": model_id, "status": "ok"}
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        return {"model_id": model_id, "status": "error", "error": f"huggingface_hub unavailable: {exc}"}

    def _fetch_json(filename: str) -> dict[str, Any] | None:
        try:
            local = hf_hub_download(repo_id=model_id, filename=filename, token=hf_token)
            with open(local, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            result.setdefault("warnings", []).append(f"Could not fetch {filename}: {exc}")
            return None

    cfg = _fetch_json("config.json")
    if cfg is not None:
        text_cfg = cfg.get("text_config", cfg)
        result["config_nesting"] = "text_config" if "text_config" in cfg else "top_level"
        result["architectures"] = cfg.get("architectures", [])
        result["vision_config_present"] = any(k in cfg for k in ("vision_config", "visual_config"))
        result["hidden_size"] = text_cfg.get("hidden_size")
        result["vocab_size"] = text_cfg.get("vocab_size")
        result["unpadded_vocab_size"] = text_cfg.get("unpadded_vocab_size")
        result["final_logit_softcapping"] = text_cfg.get("final_logit_softcapping")
        result["loop_config"] = text_cfg.get("loop_config") or cfg.get("loop_config")
        result["num_hidden_layers"] = text_cfg.get("num_hidden_layers")
        result["quantization_config_keys"] = (
            sorted(cfg["quantization_config"].keys()) if isinstance(cfg.get("quantization_config"), dict) else []
        )

    gen_cfg = _fetch_json("generation_config.json")
    if gen_cfg is not None:
        result["generation_config"] = gen_cfg

    tok_cfg = _fetch_json("tokenizer_config.json")
    special_ids: dict[str, int | None] = {name: None for name in SPECIAL_TOKEN_NAMES}
    if tok_cfg is not None:
        added_decoder = tok_cfg.get("added_tokens_decoder", {})
        if isinstance(added_decoder, dict):
            for tid_str, meta in added_decoder.items():
                content = meta.get("content") if isinstance(meta, dict) else None
                if content in special_ids:
                    special_ids[content] = int(tid_str)
        result["eos_token"] = tok_cfg.get("eos_token")
        result["pad_token"] = tok_cfg.get("pad_token")

    # Fallback: resolve special token IDs via AutoTokenizer if any missing
    if any(v is None for v in special_ids.values()):
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(model_id, token=hf_token, trust_remote_code=True)
            for name in SPECIAL_TOKEN_NAMES:
                if special_ids[name] is None:
                    tid = tok.convert_tokens_to_ids(name)
                    if isinstance(tid, int) and tid != tok.unk_token_id:
                        special_ids[name] = tid
        except Exception as exc:
            result.setdefault("warnings", []).append(f"AutoTokenizer fallback failed: {exc}")
    result["special_token_ids"] = special_ids

    # Inspect chat_template.jinja (or embedded chat_template in tokenizer_config.json)
    template_text: str | None = None
    try:
        tpl_path = hf_hub_download(repo_id=model_id, filename="chat_template.jinja", token=hf_token)
        template_text = Path(tpl_path).read_text(encoding="utf-8")
        result["chat_template_source"] = "chat_template.jinja"
    except Exception:
        if tok_cfg and isinstance(tok_cfg.get("chat_template"), str):
            template_text = tok_cfg["chat_template"]
            result["chat_template_source"] = "tokenizer_config.json"

    if template_text is not None:
        result["chat_template_analysis"] = _detect_multiturn_thinking_strip(template_text)
    else:
        result.setdefault("warnings", []).append("chat_template.jinja not found")

    # Inspect mtp.safetensors header keys/shapes (read header only if downloaded)
    try:
        mtp_path = hf_hub_download(repo_id=model_id, filename="mtp.safetensors", token=hf_token)
        with open(mtp_path, "rb") as f:
            header_len = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(header_len).decode("utf-8"))
        tensor_shapes = {
            k: {"dtype": v.get("dtype"), "shape": v.get("shape")}
            for k, v in header.items()
            if k != "__metadata__" and isinstance(v, dict)
        }
        result["mtp_safetensors"] = {
            "num_tensors": len(tensor_shapes),
            "sample_keys": sorted(tensor_shapes.keys())[:20],
            "metadata": header.get("__metadata__", {}),
        }
    except Exception as exc:
        result.setdefault("warnings", []).append(f"mtp.safetensors inspection skipped: {exc}")

    return result


def _inspect_modelopt_repo(modelopt_dir: Path) -> dict[str, Any]:
    """Inspect cloned NVIDIA/Model-Optimizer for LiLiCorr recipes and loader hooks."""
    info: dict[str, Any] = {"modelopt_dir": str(modelopt_dir), "exists": modelopt_dir.exists()}
    if not modelopt_dir.exists():
        info["status"] = "missing"
        return info

    lilicorr_yaml = modelopt_dir / "modelopt_recipes/general/speculative_decoding/lilicorr.yaml"
    dflash_yaml = modelopt_dir / "modelopt_recipes/general/speculative_decoding/dflash.yaml"
    spec_config_py = modelopt_dir / "modelopt/torch/speculative/config.py"

    info["lilicorr_yaml_exists"] = lil_exists = lil_exists_flag = lilicorr_yaml.exists()
    info["dflash_yaml_exists"] = dflash_yaml.exists()
    info["spec_config_py_exists"] = spec_config_py.exists()

    if lil_exists_flag:
        info["lilicorr_yaml_preview"] = lilicorr_yaml.read_text(encoding="utf-8")[:4000]

    # Search for any launcher YAMLs referencing lilicorr
    launcher_matches = [str(p.relative_to(modelopt_dir)) for p in modelopt_dir.rglob("*lilicorr*.yaml")]
    info["lilicorr_yaml_matches"] = sorted(launcher_matches)

    # Check AutoModelForCausalLM vs AutoModelForMultimodalLM in speculative training scripts
    spec_dir = modelopt_dir / "modelopt/torch/speculative"
    causal_lm_refs: list[str] = []
    multimodal_lm_refs: list[str] = []
    if spec_dir.exists():
        for py_file in spec_dir.rglob("*.py"):
            try:
                src = py_file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = str(py_file.relative_to(modelopt_dir))
            if "AutoModelForCausalLM" in src:
                causal_lm_refs.append(rel)
            if "AutoModelForMultimodalLM" in src or "AutoModelForVision2Seq" in src:
                multimodal_lm_refs.append(rel)
    info["auto_model_causal_lm_refs"] = sorted(causal_lm_refs)[:20]
    info["auto_model_multimodal_refs"] = sorted(multimodal_lm_refs)[:20]
    info["status"] = "ok"
    return info


def _probe_vllm_sources() -> dict[str, Any]:
    """Inspect installed vLLM modules for Inkling2, DSpark, and DFlashSpeculator."""
    probe: dict[str, Any] = {"status": "ok"}
    try:
        import vllm

        probe["vllm_version"] = getattr(vllm, "__version__", "unknown")
    except Exception as exc:
        return {"status": "unavailable", "error": str(exc)}

    # 1. SpeculativeConfig method strings
    try:
        spec_mod = importlib.import_module("vllm.config.speculative")
        src = inspect.getsource(spec_mod)
        probe["speculative_config_has_lilicorr"] = '"lilicorr"' in src or "'lilicorr'" in src
        probe["speculative_config_has_dflash"] = '"dflash"' in src or "'dflash'" in src
        probe["speculative_config_has_dspark"] = '"dspark"' in src or "'dspark'" in src
        probe["recommended_method_string"] = "lilicorr" if probe["speculative_config_has_lilicorr"] else "dflash"
    except Exception as exc:
        probe["speculative_config_error"] = str(exc)

    # 2. DFlashSpeculator soft-cap / compute_logits check
    for mod_name in (
        "vllm.v1.worker.gpu.spec_decode.dflash.speculator",
        "vllm.v1.spec_decode.dflash",
    ):
        try:
            mod = importlib.import_module(mod_name)
            src = inspect.getsource(mod)
            probe["dflash_speculator_module"] = mod_name
            probe["dflash_calls_compute_logits"] = "compute_logits" in src
            probe["dflash_calls_raw_lm_head"] = "lm_head" in src
            probe["dflash_mentions_softcap"] = "softcap" in src.lower() or "tanh" in src
            probe["dflash_mentions_lilicorr"] = "lilicorr" in src.lower()
            break
        except Exception:
            continue

    # 3. Inkling2ForConditionalGeneration & Inkling2DSparkModel
    for mod_name in (
        "vllm.model_executor.models.inkling2",
        "vllm.models.inkling2",
    ):
        try:
            mod = importlib.import_module(mod_name)
            src = inspect.getsource(mod)
            probe["inkling2_module"] = mod_name
            probe["has_Inkling2ForConditionalGeneration"] = hasattr(mod, "Inkling2ForConditionalGeneration")
            probe["has_Inkling2DSparkModel"] = hasattr(mod, "Inkling2DSparkModel")
            probe["inkling2_supports_eagle3"] = "SupportsEagle3" in src
            probe["inkling2_mentions_aux_hidden"] = "aux_hidden_state_layers" in src
            break
        except Exception:
            continue

    return probe


def run_env_check(
    drive_root: Path,
    model_id: str,
    modelopt_dir: Path,
    expected_sku: str | None = None,
) -> dict[str, Any]:
    """Gate G0.1 + live environment, HF auth, Inkling-2-Mini, and ModelOpt audit."""
    report: dict[str, Any] = {"gate": "G0.1", "timestamp_utc": _utc_now()}

    if expected_sku:
        report["runtime_sku"] = assert_runtime_sku(expected_sku)

    caches = configure_arch_caches(LOCAL_WORK)
    report["arch_caches"] = caches

    # PyTorch / CUDA multi-arch check
    try:
        import torch

        report["torch_version"] = torch.__version__
        report["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            archs = sorted(set(torch.cuda.get_arch_list()))
            report["gpu_name"] = torch.cuda.get_device_name(0)
            report["compute_capability"] = f"sm_{major}{minor}"
            report["compiled_archs"] = archs
            report["has_sm90_and_sm120"] = {"sm_90", "sm_120"}.issubset(set(archs))
        else:
            report["has_sm90_and_sm120"] = False
    except Exception as exc:
        report["torch_error"] = str(exc)
        report["has_sm90_and_sm120"] = False

    # Drive free space >= 50 GB
    check_path = drive_root if drive_root.exists() else drive_root.parent
    if not check_path.exists():
        check_path = Path("/")
    usage = shutil.disk_usage(check_path)
    free_gb = usage.free / (1024**3)
    report["drive_root"] = str(drive_root)
    report["drive_free_gb"] = round(free_gb, 2)
    report["drive_free_ok_50gb"] = free_gb >= 50.0

    # HF_TOKEN & gated Nemotron-v2 access
    hf_token: str | None = None
    try:
        hf_token = load_hf_token("HF_TOKEN")
        report["hf_token_present"] = bool(hf_token)
    except Exception as exc:
        report["hf_token_present"] = False
        report["hf_token_error"] = str(exc)

    if hf_token:
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=hf_token)
            who = api.whoami()
            report["hf_user"] = who.get("name", "authenticated")
            # Check gated dataset access without downloading full split
            ds_info = api.dataset_info("nvidia/Nemotron-Post-Training-Dataset-v2", token=hf_token)
            report["nemotron_v2_gated_access"] = True
            report["nemotron_v2_sha"] = getattr(ds_info, "sha", None)
        except Exception as exc:
            report["nemotron_v2_gated_access"] = False
            report["nemotron_v2_error"] = str(exc)
    else:
        report["nemotron_v2_gated_access"] = False

    report["inkling2_hf_inspection"] = _inspect_inkling2_hf_files(model_id, hf_token)
    report["modelopt_inspection"] = _inspect_modelopt_repo(modelopt_dir)
    report["vllm_source_probe"] = _probe_vllm_sources()

    report["passed"] = bool(
        report.get("drive_free_ok_50gb", False)
        and report.get("hf_token_present", False)
        and (not report.get("cuda_available", False) or report.get("has_sm90_and_sm120", False))
    )
    return report


def _http_post_json(url: str, payload: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_text(url: str, timeout_s: float = 15.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8")


def _parse_spec_tau_from_prometheus(metrics_text: str) -> dict[str, float]:
    drafts = 0.0
    accepted = 0.0
    for line in metrics_text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if line.startswith("vllm:spec_decode_num_drafts_total"):
            drafts += float(line.split()[-1])
        elif line.startswith("vllm:spec_decode_num_accepted_tokens_total"):
            accepted += float(line.split()[-1])
    tau = 1.0 + (accepted / drafts) if drafts > 0 else 1.0
    return {"drafts": drafts, "accepted": accepted, "tau": round(tau, 4)}


def run_vllm_check(model_id: str, port: int = 8000, startup_timeout_s: int = 600) -> dict[str, Any]:
    """Gate G0.2: vLLM source probe + live AR & DSpark smoke test + CUDA graph check."""
    report: dict[str, Any] = {
        "gate": "G0.2",
        "timestamp_utc": _utc_now(),
        "startup_timeout_s": startup_timeout_s,
        "source_probe": _probe_vllm_sources(),
    }

    try:
        import torch

        if not torch.cuda.is_available():
            report["skipped_live_serve"] = True
            report["reason"] = "No CUDA GPU available"
            report["passed"] = False
            return report
    except Exception as exc:
        report["skipped_live_serve"] = True
        report["reason"] = f"torch import failed: {exc}"
        report["passed"] = False
        return report

    LOCAL_LOGS.mkdir(parents=True, exist_ok=True)
    base_url = f"http://127.0.0.1:{port}"
    common_flags = [
        "vllm",
        "serve",
        model_id,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--limit-mm-per-prompt",
        '{"image": 0}',
        "--reasoning-parser",
        "inkling",
        "--max-model-len",
        "8192",
        "--gpu-memory-utilization",
        "0.85",
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--kv-cache-dtype",
        "auto",
        "--disable-log-requests",
        "--seed",
        "42",
    ]

    def _run_smoke_arm(name: str, extra_flags: list[str]) -> dict[str, Any]:
        log_path = LOCAL_LOGS / f"stage0_vllm_{name}.log"
        pid_path = LOCAL_LOGS / f"stage0_vllm_{name}.pid"
        cmd = common_flags + extra_flags
        arm_res: dict[str, Any] = {"arm": name, "cmd": cmd}
        try:
            start_vllm_server(
                cmd,
                log_path=log_path,
                pid_path=pid_path,
                health_url=f"{base_url}/health",
                timeout_s=startup_timeout_s,
            )
            pre_metrics = _http_get_text(f"{base_url}/metrics")
            t0 = time.monotonic()
            total_tokens = 0
            for prompt in SMOKE_PROMPTS:
                resp = _http_post_json(
                    f"{base_url}/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 1.0,
                        "max_tokens": 256,
                        "seed": 42,
                    },
                )
                usage = resp.get("usage", {})
                total_tokens += int(usage.get("completion_tokens", 0))
            elapsed = max(1e-6, time.monotonic() - t0)
            post_metrics = _http_get_text(f"{base_url}/metrics")
            log_text = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.exists() else ""

            pre_spec = _parse_spec_tau_from_prometheus(pre_metrics)
            post_spec = _parse_spec_tau_from_prometheus(post_metrics)
            d_drafts = post_spec["drafts"] - pre_spec["drafts"]
            d_acc = post_spec["accepted"] - pre_spec["accepted"]
            tau = 1.0 + (d_acc / d_drafts) if d_drafts > 0 else 1.0

            arm_res.update(
                {
                    "status": "ok",
                    "total_completion_tokens": total_tokens,
                    "elapsed_s": round(elapsed, 2),
                    "aggregate_tps": round(total_tokens / elapsed, 2),
                    "tau": round(tau, 4),
                    "cudagraph_captured": "Graph capturing finished" in log_text or "CUDA graph" in log_text,
                    "gpu_mem_used_mib": get_gpu_memory_used_mib(),
                }
            )
        except Exception as exc:
            arm_res["status"] = "error"
            arm_res["error"] = str(exc)
        finally:
            try:
                stop_vllm_server(pid_path, max_vram_mib=500, grace_s=15.0)
                arm_res["post_teardown_vram_mib"] = get_gpu_memory_used_mib()
            except Exception as exc:
                arm_res["teardown_error"] = str(exc)
        return arm_res

    dspark_cfg = json.dumps(
        {
            "method": "dspark",
            "num_speculative_tokens": 7,
            "draft_sample_method": "probabilistic",
            "enable_adaptive_verification": False,
        }
    )

    report["ar_piecewise"] = _run_smoke_arm(
        "ar_piecewise",
        ["--compilation-config", '{"cudagraph_mode": "PIECEWISE"}'],
    )
    report["ar_full_and_piecewise"] = _run_smoke_arm(
        "ar_full_and_piecewise",
        ["--compilation-config", '{"cudagraph_mode": "FULL_AND_PIECEWISE"}'],
    )
    report["dspark_piecewise"] = _run_smoke_arm(
        "dspark_piecewise",
        [
            "--compilation-config",
            '{"cudagraph_mode": "PIECEWISE"}',
            "--speculative-config",
            dspark_cfg,
        ],
    )
    report["dspark_full_and_piecewise"] = _run_smoke_arm(
        "dspark_full_and_piecewise",
        [
            "--compilation-config",
            '{"cudagraph_mode": "FULL_AND_PIECEWISE"}',
            "--speculative-config",
            dspark_cfg,
        ],
    )
    report["dspark_eager"] = _run_smoke_arm(
        "dspark_eager",
        ["--enforce-eager", "--speculative-config", dspark_cfg],
    )

    ap = report["ar_piecewise"]
    afp = report["ar_full_and_piecewise"]
    dp = report["dspark_piecewise"]
    dfp = report["dspark_full_and_piecewise"]
    de = report["dspark_eager"]
    full_ok = (
        dfp.get("status") == "ok"
        and dfp.get("tau", 0.0) > 2.0
        and dfp.get("post_teardown_vram_mib", 999999) < 500
    )
    best_cg = dfp if (full_ok and dfp.get("aggregate_tps", 0.0) >= dp.get("aggregate_tps", 0.0)) else dp
    report["recommended_cudagraph_mode"] = (
        "FULL_AND_PIECEWISE"
        if (full_ok and dfp.get("aggregate_tps", 0.0) >= dp.get("aggregate_tps", 0.0))
        else "PIECEWISE"
    )
    cudagraph_faster = (
        best_cg.get("status") == "ok"
        and de.get("status") == "ok"
        and best_cg.get("aggregate_tps", 0.0) > de.get("aggregate_tps", 0.0)
    )
    tau_ok = best_cg.get("status") == "ok" and best_cg.get("tau", 0.0) > 2.0
    teardown_ok = best_cg.get("post_teardown_vram_mib", 999999) < 500
    ar_ok = afp.get("status") == "ok" or ap.get("status") == "ok"
    if afp.get("status") == "ok" and dfp.get("status") == "ok" and afp.get("aggregate_tps", 0.0) > 0:
        report["dspark_vs_ar_full_and_piecewise_speedup"] = round(
            dfp["aggregate_tps"] / afp["aggregate_tps"], 3
        )
    report["cudagraph_faster_than_eager"] = cudagraph_faster
    report["passed"] = bool(tau_ok and teardown_ok and ar_ok)
    report["serving_sku_recommendation"] = "G4_LOCKED" if report["passed"] else "H100_FALLBACK"
    return report


def _from_pretrained_bf16(loader_cls: Any, model_id: str, **kwargs: Any) -> Any:
    """Call `from_pretrained(..., dtype=torch.bfloat16)` with fallback for older transformers."""
    import torch

    try:
        return loader_cls.from_pretrained(model_id, dtype=torch.bfloat16, **kwargs)
    except TypeError:
        return loader_cls.from_pretrained(model_id, torch_dtype=torch.bfloat16, **kwargs)


def _drop_vision_tower(model: Any) -> list[str]:
    """Delete vision encoder modules from `model` and `model.model` to reclaim VRAM."""
    dropped: list[str] = []
    vision_attrs = ("vision_tower", "visual", "vision_model", "multi_modal_projector")
    for prefix, container in (("", model), ("model.", getattr(model, "model", None))):
        if container is None:
            continue
        for attr in vision_attrs:
            if hasattr(container, attr):
                delattr(container, attr)
                dropped.append(f"{prefix}{attr}")
    return dropped


def _load_hf_teacher_bf16(model_id: str, hf_token: str | None) -> tuple[Any, Any]:
    """Load Inkling-2-Mini in BF16 with vision tower removed and use_cache=False."""
    import torch
    from transformers import AutoTokenizer

    loader_cls = None
    try:
        from transformers import AutoModelForMultimodalLM

        loader_cls = AutoModelForMultimodalLM
    except ImportError:
        from transformers import AutoModelForCausalLM

        loader_cls = AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token, trust_remote_code=True)
    model = _from_pretrained_bf16(
        loader_cls,
        model_id,
        token=hf_token,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    _drop_vision_tower(model)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if hasattr(model, "activation_checkpointing_disable"):
        model.activation_checkpointing_disable()
    elif hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    torch.cuda.empty_cache()
    return model, tokenizer


def _resolve_language_model_parts(model: Any) -> tuple[Any, Any, Any, Any]:
    """Locate (language_model, decoder_layers, final_norm, lm_head) on HF Inkling-2-Mini.

    Live transformers 5.24.1 `Inkling2LoopForConditionalGeneration` nests the text
    backbone at `model.model.language_model.{layers, norm}` with `model.lm_head`
    (already unpadded to 200,058 out_features). Keeps fallbacks for flat/mock models.
    """
    candidates: list[Any] = []
    outer_model = getattr(model, "model", None)
    if outer_model is not None:
        if getattr(outer_model, "language_model", None) is not None:
            candidates.append(outer_model.language_model)
        candidates.append(outer_model)
    if getattr(model, "language_model", None) is not None:
        lm_direct = model.language_model
        if getattr(lm_direct, "model", None) is not None:
            candidates.append(lm_direct.model)
        candidates.append(lm_direct)
    candidates.append(model)

    lm = None
    layers = None
    norm = None
    for cand in candidates:
        c_layers = getattr(cand, "layers", None)
        c_norm = getattr(cand, "norm", None)
        if c_layers is not None and c_norm is not None:
            lm = cand
            layers = c_layers
            norm = c_norm
            break

    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and outer_model is not None:
        lm_head = getattr(outer_model, "lm_head", None)
    if lm_head is None and lm is not None:
        lm_head = getattr(lm, "lm_head", None)
    if lm_head is None and hasattr(model, "get_output_embeddings"):
        lm_head = model.get_output_embeddings()

    if lm is None or layers is None or norm is None or lm_head is None:
        raise AttributeError(
            f"Could not resolve Inkling-2-Mini submodules: layers={layers is not None}, "
            f"norm={norm is not None}, lm_head={lm_head is not None}"
        )
    return lm, layers, norm, lm_head


def _check_hf_quantization_and_logit_sanity(
    model: Any,
    layers: Any,
    lm_head: Any,
    sample_hidden: Any,
) -> dict[str, Any]:
    """Detect skipped HF `modelopt` NVFP4 quantization, packed raw weights, or garbage logits."""
    import torch
    import torch.nn.functional as F

    cfg = getattr(model, "config", None)
    qcfg = getattr(cfg, "quantization_config", None) if cfg is not None else None
    if qcfg is None and cfg is not None and getattr(cfg, "text_config", None) is not None:
        qcfg = getattr(cfg.text_config, "quantization_config", None)
    quant_method = None
    if isinstance(qcfg, dict):
        quant_method = qcfg.get("quant_method")
    elif qcfg is not None:
        quant_method = getattr(qcfg, "quant_method", None)

    packed_quant_dtypes = {torch.uint8, torch.int8}
    for fp8_name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz"):
        dt = getattr(torch, fp8_name, None)
        if dt is not None:
            packed_quant_dtypes.add(dt)

    packed_param_names: list[str] = []
    nonfinite_param_names: list[str] = []
    for name, tensor in list(layers.named_parameters()) + list(layers.named_buffers()):
        if tensor.dtype in packed_quant_dtypes:
            packed_param_names.append(f"{name}:{tensor.dtype}")
        elif tensor.is_floating_point() and not torch.isfinite(tensor).all():
            nonfinite_param_names.append(name)

    with torch.no_grad():
        lm_weight = getattr(lm_head, "weight", None)
        if lm_weight is not None:
            sample_hidden = sample_hidden.to(device=lm_weight.device, dtype=lm_weight.dtype)
        raw_logits = lm_head(sample_hidden)
        soft_logits = apply_softcap_and_vocab_mask(
            raw_logits,
            soft_cap=LOGIT_SOFT_CAP,
            unpadded_vocab_size=UNPADDED_VOCAB_SIZE,
        )
        valid_vocab = min(soft_logits.shape[-1], UNPADDED_VOCAB_SIZE)
        valid_logits = soft_logits[..., :valid_vocab].reshape(-1, valid_vocab)
        logits_finite = bool(torch.isfinite(valid_logits).all().item())
        if logits_finite:
            logits_std = float(valid_logits.std().item())
            logits_range = float((valid_logits.max() - valid_logits.min()).item())
            log_probs = F.log_softmax(valid_logits, dim=-1)
            probs = log_probs.exp()
            mean_entropy = float((-(probs * log_probs).sum(dim=-1)).mean().item())
        else:
            logits_std = float("nan")
            logits_range = float("nan")
            mean_entropy = float("nan")

    reasons: list[str] = []
    if quant_method == "modelopt":
        reasons.append("config quantization_config.quant_method=='modelopt' (skipped by HF transformers)")
    if packed_param_names:
        reasons.append(f"detected {len(packed_param_names)} packed/low-bit tensors in decoder layers")
    if nonfinite_param_names:
        reasons.append(f"detected {len(nonfinite_param_names)} non-finite parameters")
    if not logits_finite:
        reasons.append("non-finite (NaN/Inf) logits produced by HF forward pass")
    elif logits_std < 1e-3 or logits_range < 1e-2:
        reasons.append(f"collapsed/constant logits (std={logits_std:.6f}, range={logits_range:.6f})")
    elif mean_entropy > 10.5:
        reasons.append(f"near-uniform/garbage logits (mean_entropy={mean_entropy:.3f} > 10.5)")

    hf_teacher_faithful = len(reasons) == 0
    return {
        "quant_method": quant_method,
        "lm_head_out_features": int(raw_logits.shape[-1]),
        "packed_quant_tensor_count": len(packed_param_names),
        "packed_quant_tensor_samples": packed_param_names[:10],
        "nonfinite_param_count": len(nonfinite_param_names),
        "logits_finite": logits_finite,
        "logits_std": round(logits_std, 6) if logits_finite else None,
        "logits_range": round(logits_range, 6) if logits_finite else None,
        "logits_mean_entropy": round(mean_entropy, 4) if logits_finite else None,
        "hf_teacher_faithful": hf_teacher_faithful,
        "issues": reasons,
        "recommendation": None if hf_teacher_faithful else "OPTION_C_VLLM_NVFP4_EXTRACTION",
    }


def run_taps_check(
    model_id: str,
    reference_taps_path: Path | None = None,
) -> dict[str, Any]:
    """Gate G0.3: Verify LoopedVisitTapRecorder [5, 23, 41, 48] + cosine >= 0.999."""
    report: dict[str, Any] = {
        "gate": "G0.3",
        "timestamp_utc": _utc_now(),
        "expected_visits": list(INKLING2_TAP_VISITS),
    }

    try:
        import torch
        import torch.nn.functional as F
    except Exception as exc:
        report["status"] = "error"
        report["error"] = f"torch unavailable: {exc}"
        report["passed"] = False
        return report

    if not torch.cuda.is_available():
        report["status"] = "skipped"
        report["reason"] = "CUDA GPU required to load Inkling-2-Mini"
        report["passed"] = False
        return report

    hf_token = None
    try:
        hf_token = load_hf_token("HF_TOKEN")
    except Exception:
        pass

    model, tokenizer = _load_hf_teacher_bf16(model_id, hf_token)
    lm, layers, norm, lm_head = _resolve_language_model_parts(model)

    prompt = (
        "Write a clean Python implementation of Dijkstra's shortest path algorithm using heapq, "
        "including type annotations, edge-case checks, and time complexity analysis."
    )
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
    input_ids = enc["input_ids"].to("cuda:0")
    if input_ids.shape[1] < 128:
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        # Repeat tokens to reach exact 128 length without padding for clean unpadded reference
        reps = (128 + input_ids.shape[1] - 1) // input_ids.shape[1]
        input_ids = input_ids.repeat(1, reps)[:, :128]
    attn_mask = torch.ones_like(input_ids)
    assert_right_padded(attn_mask)

    with LoopedVisitTapRecorder(lm, layers, norm, tap_visits=INKLING2_TAP_VISITS) as recorder:
        with torch.no_grad():
            _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        taps = recorder.validate_and_pop()

    tap_shapes = {str(k): list(v.shape) for k, v in taps.items()}
    report["tap_shapes"] = tap_shapes
    shapes_ok = all(list(v.shape) == [1, 128, HIDDEN_SIZE] for v in taps.values())
    report["shapes_ok"] = shapes_ok

    # Explicit HF weight/logit sanity check (detects skipped modelopt NVFP4 quantization)
    quant_sanity = _check_hf_quantization_and_logit_sanity(
        model, layers, lm_head, taps[INKLING2_TAP_VISITS[-1]][:, -16:, :]
    )
    report["hf_quant_sanity"] = quant_sanity
    if not quant_sanity["hf_teacher_faithful"]:
        report["recommendation"] = "OPTION_C_VLLM_NVFP4_EXTRACTION"

    # Right-padding invariance check (append 16 right-pad tokens)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    padded_ids = torch.cat([input_ids, torch.full((1, 16), pad_id, device=input_ids.device, dtype=input_ids.dtype)], dim=1)
    padded_mask = torch.cat([attn_mask, torch.zeros((1, 16), device=attn_mask.device, dtype=attn_mask.dtype)], dim=1)
    assert_right_padded(padded_mask)
    with LoopedVisitTapRecorder(lm, layers, norm, tap_visits=INKLING2_TAP_VISITS) as recorder:
        with torch.no_grad():
            _ = model(input_ids=padded_ids, attention_mask=padded_mask, use_cache=False)
        padded_taps = recorder.validate_and_pop()

    pad_diffs = {
        str(k): float((taps[k].float() - padded_taps[k][:, :128, :].float()).abs().max().item())
        for k in INKLING2_TAP_VISITS
    }
    report["right_padding_max_abs_diff"] = pad_diffs
    right_pad_ok = all(d < 1e-2 for d in pad_diffs.values())
    report["right_padding_ok"] = right_pad_ok

    # Compare against reference taps (vLLM) if provided
    cosine_results: dict[str, dict[str, float]] = {}
    ref_ok = True
    if reference_taps_path is not None and reference_taps_path.exists():
        ref_taps = torch.load(reference_taps_path, map_location="cpu")
        for visit in INKLING2_TAP_VISITS:
            ref_t = ref_taps.get(visit, ref_taps.get(str(visit)))
            if ref_t is None:
                ref_ok = False
                cosine_results[str(visit)] = {"error": -1.0}
                continue
            a = taps[visit].detach().float().cpu().reshape(-1)
            b = ref_t.detach().float().cpu().reshape(-1)
            cos = float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
            mad = float((a - b).abs().max().item())
            cosine_results[str(visit)] = {"cosine_similarity": round(cos, 6), "max_abs_diff": round(mad, 6)}
            if cos < 0.999:
                ref_ok = False
        report["reference_comparison"] = cosine_results
        report["reference_parity_ok"] = ref_ok
    else:
        report["reference_comparison"] = "no_reference_taps_provided"
        report["reference_parity_ok"] = None

    del model
    torch.cuda.empty_cache()

    report["passed"] = bool(
        shapes_ok
        and right_pad_ok
        and quant_sanity["hf_teacher_faithful"]
        and (ref_ok if reference_taps_path else True)
    )
    return report


def run_vram_check(
    model_id: str,
    steps: int = 10,
    seq_len: int = 4096,
    anchor_positions: int = 512,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Gate G0.4: 10-step HF BF16 teacher VRAM + throughput probe with chunked lm_head."""
    report: dict[str, Any] = {
        "gate": "G0.4",
        "timestamp_utc": _utc_now(),
        "steps": steps,
        "seq_len": seq_len,
        "anchor_positions": anchor_positions,
        "chunk_size": chunk_size,
    }

    try:
        import torch
    except Exception as exc:
        report["status"] = "error"
        report["error"] = str(exc)
        report["passed"] = False
        return report

    if not torch.cuda.is_available():
        report["status"] = "skipped"
        report["reason"] = "CUDA GPU required"
        report["passed"] = False
        return report

    gpu_name = torch.cuda.get_device_name(0)
    is_h100 = "H100" in gpu_name.upper()
    batch_size = 2 if is_h100 else 4
    report["gpu_name"] = gpu_name
    report["micro_batch_size"] = batch_size

    hf_token = None
    try:
        hf_token = load_hf_token("HF_TOKEN")
    except Exception:
        pass

    torch.cuda.reset_peak_memory_stats()
    model, _ = _load_hf_teacher_bf16(model_id, hf_token)
    lm, layers, norm, lm_head = _resolve_language_model_parts(model)

    # Tiny dummy student projection to exercise backward + chunked_lm_head_softcap_kl
    student_proj = torch.nn.Linear(HIDDEN_SIZE * len(INKLING2_TAP_VISITS), HIDDEN_SIZE, bias=False, dtype=torch.bfloat16, device="cuda:0")
    opt = torch.optim.AdamW(student_proj.parameters(), lr=3e-4)

    total_tokens = 0
    t_start = time.monotonic()
    oom_hit = False
    error_msg: str | None = None
    quant_sanity: dict[str, Any] | None = None

    try:
        for _step in range(steps):
            input_ids = torch.randint(10, UNPADDED_VOCAB_SIZE - 10, (batch_size, seq_len), device="cuda:0")
            attn_mask = torch.ones_like(input_ids)
            with LoopedVisitTapRecorder(lm, layers, norm, tap_visits=INKLING2_TAP_VISITS) as recorder:
                with torch.no_grad():
                    _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                taps = recorder.validate_and_pop()

            if quant_sanity is None:
                quant_sanity = _check_hf_quantization_and_logit_sanity(
                    model, layers, lm_head, taps[INKLING2_TAP_VISITS[-1]][:1, -16:, :]
                )
                if not quant_sanity["hf_teacher_faithful"]:
                    break

            # Slice sampled anchor positions BEFORE lm_head
            pos_idx = torch.linspace(0, seq_len - 1, steps=anchor_positions, device="cuda:0").long()
            cat_taps = torch.cat([taps[v][:, pos_idx, :] for v in INKLING2_TAP_VISITS], dim=-1)
            teacher_h = taps[INKLING2_TAP_VISITS[-1]][:, pos_idx, :].reshape(-1, HIDDEN_SIZE)
            student_h = student_proj(cat_taps).reshape(-1, HIDDEN_SIZE)

            loss = chunked_lm_head_softcap_kl(
                student_hidden=student_h,
                teacher_hidden=teacher_h,
                lm_head=lm_head,
                chunk_size=chunk_size,
                soft_cap=LOGIT_SOFT_CAP,
                unpadded_vocab_size=UNPADDED_VOCAB_SIZE,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_tokens += batch_size * seq_len
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError as exc:
        oom_hit = True
        error_msg = str(exc)
    except Exception as exc:
        error_msg = str(exc)

    elapsed = max(1e-6, time.monotonic() - t_start)
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    tok_per_sec = total_tokens / elapsed if not oom_hit and error_msg is None else 0.0

    if quant_sanity is not None and not quant_sanity["hf_teacher_faithful"]:
        recommendation = "OPTION_C_VLLM_NVFP4_EXTRACTION"
    elif oom_hit or error_msg is not None or tok_per_sec < 2500.0:
        recommendation = "OPTION_C_RING_BUFFER"
    elif is_h100 and peak_vram_gb <= 74.0 and tok_per_sec >= 6000.0:
        recommendation = "OPTION_A_H100"
    elif is_h100 and peak_vram_gb <= 74.0 and tok_per_sec >= 3500.0:
        recommendation = "OPTION_A_H100"
    elif (not is_h100) and peak_vram_gb <= 80.0 and tok_per_sec >= 3500.0:
        recommendation = "OPTION_A_G4"
    else:
        recommendation = "OPTION_C_RING_BUFFER"

    report.update(
        {
            "oom_hit": oom_hit,
            "error": error_msg,
            "hf_quant_sanity": quant_sanity,
            "peak_vram_gb": round(peak_vram_gb, 2),
            "throughput_tok_per_sec": round(tok_per_sec, 1),
            "recommendation": recommendation,
            "dflash_block_size": 8,
            "passed": recommendation in ("OPTION_A_H100", "OPTION_A_G4"),
        }
    )

    del model, student_proj, opt
    torch.cuda.empty_cache()
    return report


def run_resume_check(drive_root: Path, work_dir: Path = LOCAL_WORK) -> dict[str, Any]:
    """Gate G0.5: End-to-end kill-and-resume atomic Drive sync + bit-exact SHA256 proof."""
    report: dict[str, Any] = {"gate": "G0.5", "timestamp_utc": _utc_now()}
    test_drive_root = drive_root / "audits" / "_g05_resume_test"
    test_local_root = Path(tempfile.mkdtemp(prefix="g05_resume_", dir=str(work_dir) if work_dir.exists() else None))

    try:
        # 1. Create dummy trace shard (Parquet+zstd if pyarrow available, else binary payload)
        local_traces = test_local_root / "traces"
        local_traces.mkdir(parents=True, exist_ok=True)
        shard_path = local_traces / "shard_0000.parquet"
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            table = pa.table(
                {
                    "id": [f"dummy_{i}" for i in range(10)],
                    "prompt_token_ids": [[1, 2, 3, i] for i in range(10)],
                    "completion_token_ids": [[4, 5, 6, i] for i in range(10)],
                }
            )
            pq.write_table(table, shard_path, compression="zstd")
        except Exception:
            shard_path.write_bytes(os.urandom(65536))
        orig_shard_sha = _sha256_file(shard_path)

        # 2. Create dummy draft-only checkpoint directory
        ckpt_name = "step-0010"
        local_ckpt = test_local_root / "checkpoints" / ckpt_name
        local_ckpt.mkdir(parents=True, exist_ok=True)
        (local_ckpt / "drafter_weights.bin").write_bytes(os.urandom(131072))
        (local_ckpt / "optimizer.bin").write_bytes(os.urandom(131072))
        (local_ckpt / "trainer_state.json").write_text(
            json.dumps({"global_step": 10, "epoch": 0, "lr": 3e-4, "loss": 1.2345}),
            encoding="utf-8",
        )
        orig_ckpt_hashes = {
            p.name: _sha256_file(p)
            for p in sorted(local_ckpt.iterdir())
            if p.is_file()
        }
        ckpt_bytes = compute_dir_size_bytes(local_ckpt)
        assert ckpt_bytes < 10 * 1024**3, f"Dummy checkpoint exceeded 10 GB: {ckpt_bytes}"

        # 3. Atomic sync to Drive
        drive_shard = test_drive_root / "traces" / shard_path.name
        synced_shard = atomic_sync_file_to_drive(shard_path, drive_shard)
        drive_ckpt_parent = test_drive_root / "checkpoints"
        synced_ckpt = atomic_sync_dir_to_drive(
            local_ckpt,
            drive_ckpt_parent,
            name=ckpt_name,
            max_bytes=10 * 1024**3,
            keep_latest=2,
        )

        # 4. Simulate hard Colab kill: wipe local workspace completely
        shutil.rmtree(test_local_root)
        assert not test_local_root.exists()

        # 5. Restore from Drive into fresh local dir and verify bit-exact SHA256
        restored_root = Path(tempfile.mkdtemp(prefix="g05_restored_", dir=str(work_dir) if work_dir.exists() else None))
        try:
            restored_shard = restored_root / shard_path.name
            shutil.copy2(synced_shard, restored_shard)
            restored_shard_sha = _sha256_file(restored_shard)

            restored_ckpt = restored_root / ckpt_name
            shutil.copytree(synced_ckpt, restored_ckpt)
            sha_file_present = (restored_ckpt / "SHA256SUMS").exists()
            restored_ckpt_hashes = {
                name: _sha256_file(restored_ckpt / name) for name in orig_ckpt_hashes
            }

            shard_match = restored_shard_sha == orig_shard_sha
            ckpt_match = restored_ckpt_hashes == orig_ckpt_hashes
            report.update(
                {
                    "dummy_ckpt_bytes": ckpt_bytes,
                    "sha256sums_present": sha_file_present,
                    "shard_sha256_match": shard_match,
                    "ckpt_sha256_match": ckpt_match,
                    "passed": bool(shard_match and ckpt_match and sha_file_present),
                }
            )
        finally:
            shutil.rmtree(restored_root, ignore_errors=True)
    except Exception as exc:
        report["status"] = "error"
        report["error"] = str(exc)
        report["passed"] = False
    finally:
        shutil.rmtree(test_local_root, ignore_errors=True)
        shutil.rmtree(test_drive_root, ignore_errors=True)

    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 0 environment & architecture audit (Gates G0.1-G0.5).")
    parser.add_argument("--drive-root", type=Path, default=DRIVE_ROOT, help="Persistent Google Drive experiment root.")
    parser.add_argument(
        "--mode",
        choices=["all", "env", "vllm", "taps", "vram", "resume"],
        default="all",
        help="Which Stage 0 gate check(s) to execute.",
    )
    parser.add_argument("--expected-sku", type=str, default=None, help="Optional expected GPU/CPU SKU substring.")
    parser.add_argument("--model-id", type=str, default="thinkingmachines/Inkling-2-Mini", help="Target HF model ID.")
    parser.add_argument("--modelopt-dir", type=Path, default=Path("/content/Model-Optimizer"), help="Cloned Model-Optimizer path.")
    parser.add_argument("--reference-taps", type=Path, default=None, help="Optional .pt file with vLLM reference taps for G0.3.")
    parser.add_argument(
        "--vllm-startup-timeout",
        type=int,
        default=600,
        help="vLLM server health startup timeout in seconds (default: 600 for cold FlashInfer JIT).",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Output path for stage0_report.json.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_json = args.output_json or (args.drive_root / "audits" / "stage0_report.json")

    # Merge into existing report if running individual modes sequentially
    full_report: dict[str, Any] = {}
    if output_json.exists():
        try:
            full_report = json.loads(output_json.read_text(encoding="utf-8"))
        except Exception:
            full_report = {}

    full_report["updated_utc"] = _utc_now()
    full_report["model_id"] = args.model_id
    full_report["constants"] = {
        "vocab_size": VOCAB_SIZE,
        "unpadded_vocab_size": UNPADDED_VOCAB_SIZE,
        "logit_soft_cap": LOGIT_SOFT_CAP,
        "hidden_size": HIDDEN_SIZE,
        "tap_visits": list(INKLING2_TAP_VISITS),
    }

    modes = ["env", "vllm", "taps", "vram", "resume"] if args.mode == "all" else [args.mode]
    all_passed = True

    for m in modes:
        print(f"[stage0_inspect] Running mode={m}...", flush=True)
        if m == "env":
            res = run_env_check(args.drive_root, args.model_id, args.modelopt_dir, args.expected_sku)
        elif m == "vllm":
            res = run_vllm_check(args.model_id, startup_timeout_s=args.vllm_startup_timeout)
        elif m == "taps":
            res = run_taps_check(args.model_id, args.reference_taps)
        elif m == "vram":
            res = run_vram_check(args.model_id)
        elif m == "resume":
            res = run_resume_check(args.drive_root)
        else:
            raise ValueError(f"Unknown mode: {m}")
        full_report[m] = res
        passed = bool(res.get("passed", False))
        all_passed = all_passed and passed
        print(f"[stage0_inspect] mode={m} passed={passed}", flush=True)

    full_report["all_requested_passed"] = all_passed
    _write_json_atomic(output_json, full_report)
    print(f"[stage0_inspect] Report written to {output_json}", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
