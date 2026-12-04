#!/usr/bin/env python3
"""Stage 2 & Stage 5: Standalone Async vLLM Dual-Regime Benchmark & Prometheus Scraper.

Designed to run as a standalone subprocess (never inside IPython's running event loop).
Implements Section 7 of `refined_experiment_plan.md`:
- Exact Prometheus `/metrics` scraping (`parse_prometheus_metrics`, `compute_spec_decode_deltas`,
  `compute_spec_decode_metrics`, `verify_token_accounting`).
- Dual-regime evaluation (`greedy` T=0.0 + `stochastic` T=1.0 multi-seed).
- Warmup requests (discarded) + quiescence wait (`vllm:num_requests_running == 0`).
- TTFT measured on first non-empty `delta.reasoning_content` (or `delta.reasoning`) OR `delta.content`.
- Aggregate Decode TPS (excluding TTFT and `L_i <= 1`), TPOT (ms/tok), and E2E TPS.
- Crash-resumable per-request JSONL logging + `run_metadata.json` (GPU SKU, git SHA, server flags)
  + EvalPlus `samples.jsonl` (using parser-separated `message.content`).
- Canonical multi-turn freezing during Run A (`heldout_multiturn_200_canonical.jsonl`).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.colab_ops import (
    DRIVE_ROOT,
    LOCAL_LOGS,
    get_gpu_memory_used_mib,
    start_vllm_server,
    stop_vllm_server,
    write_heartbeat,
)

try:
    from src.numerics import UNPADDED_VOCAB_SIZE
except ImportError:  # Allow lightweight benchmark/test environments without torch
    UNPADDED_VOCAB_SIZE = 200058

LOGGER = logging.getLogger("benchmark_vllm")

DEFAULT_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
DEFAULT_CUDAGRAPH_MODE = "FULL_AND_PIECEWISE"
DEFAULT_MAX_MODEL_LEN = 16384
DEFAULT_MAX_NUM_BATCHED_TOKENS = 2048
DEFAULT_GPU_MEMORY_UTILIZATION = 0.90
DEFAULT_MAX_TOKENS = 12288
DEFAULT_DRAFT_SAMPLE_METHOD = "probabilistic"
DEFAULT_MAX_TASKS_PER_SUITE = 200
VALID_LILICORR_K_VALUES = (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)


def build_vllm_serve_command(
    *,
    arm: str,
    model_id: str = DEFAULT_MODEL_ID,
    host: str = "127.0.0.1",
    port: int = 8000,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    max_num_batched_tokens: int = DEFAULT_MAX_NUM_BATCHED_TOKENS,
    gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION,
    seed: int = 42,
    cudagraph_mode: str = DEFAULT_CUDAGRAPH_MODE,
    num_speculative_tokens: int = 7,
    draft_model: str | Path | None = None,
) -> list[str]:
    """Build the canonical Gate G0.2-locked ``vllm serve`` command for Run A/B/C.

    All three arms default to ``FULL_AND_PIECEWISE`` CUDA graph mode,
    ``max_model_len=16384``, ``max_num_batched_tokens=2048``, and
    ``gpu_memory_utilization=0.90`` for apples-to-apples throughput comparison
    on RTX PRO 6000 Blackwell.
    """
    cmd = [
        "vllm",
        "serve",
        model_id,
        "--host",
        host,
        "--port",
        str(port),
        "--limit-mm-per-prompt",
        json.dumps({"image": 0}),
        "--reasoning-parser",
        "inkling",
        "--max-model-len",
        str(max_model_len),
        "--max-num-batched-tokens",
        str(max_num_batched_tokens),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--kv-cache-dtype",
        "auto",
        "--disable-log-requests",
        "--seed",
        str(seed),
        "--compilation-config",
        json.dumps({"cudagraph_mode": cudagraph_mode}),
    ]
    if arm == "run_a_ar":
        return cmd
    if arm == "run_b_dspark":
        spec_cfg = {
            "method": "dspark",
            "num_speculative_tokens": int(num_speculative_tokens),
            "draft_sample_method": DEFAULT_DRAFT_SAMPLE_METHOD,
            "enable_adaptive_verification": False,
        }
        cmd.extend(["--speculative-config", json.dumps(spec_cfg)])
        return cmd
    if arm == "run_c_lilicorr":
        if not draft_model:
            raise ValueError("Run C (run_c_lilicorr) requires --draft-model <draft_ckpt_dir>.")
        k = int(num_speculative_tokens)
        if k not in VALID_LILICORR_K_VALUES:
            raise ValueError(
                f"Run C num_speculative_tokens={k} must be in {VALID_LILICORR_K_VALUES}."
            )
        spec_cfg = {
            "method": "lilicorr",
            "model": str(draft_model),
            "num_speculative_tokens": k,
            "draft_sample_method": DEFAULT_DRAFT_SAMPLE_METHOD,
        }
        cmd.extend(["--speculative-config", json.dumps(spec_cfg)])
        return cmd
    raise ValueError(f"Unknown benchmark arm: {arm!r}")


def verify_lilicorr_patch_active(vllm_root: Path | None = None) -> dict[str, Any]:
    """Verify the Stage 5 vLLM LiLiCorr serving patch is active before Run C."""
    from patches.apply_vllm_lilicorr_patch import check_patch, detect_vllm_root

    root = detect_vllm_root(vllm_root)
    status = check_patch(root)
    if not status.get("active", False):
        raise RuntimeError(
            "vLLM LiLiCorr serving patch is NOT active at "
            f"{root}: {status.get('errors') or status.get('reason')}. "
            "Apply it first with: python3 patches/apply_vllm_lilicorr_patch.py --apply"
        )
    return status

# ---------------------------------------------------------------------------
# Pure Prometheus & Metric Helper Functions (Unit-Testable without Network)
# ---------------------------------------------------------------------------

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[+-]?Inf|NaN)$"
)
_LABEL_PAIR_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')

_SPEC_DRAFTS_METRIC = "vllm:spec_decode_num_drafts_total"
_SPEC_DRAFT_TOKS_METRIC = "vllm:spec_decode_num_draft_tokens_total"
_SPEC_ACCEPTED_METRIC = "vllm:spec_decode_num_accepted_tokens_total"
_SPEC_PER_POS_METRIC = "vllm:spec_decode_num_accepted_tokens_per_pos_total"


def parse_prometheus_metrics(text: str) -> dict[str, Any]:
    """Parse vLLM V1 Prometheus `/metrics` exposition text into structured counters.

    Aggregates across `model_name` / `engine` labels where appropriate and preserves
    per-position acceptance counters keyed by integer position string (`"0"`, `"1"`, ...).
    """
    totals: dict[str, float] = {}
    per_pos: dict[str, float] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line)
        if not match:
            continue
        name, labels_str, val_str = match.groups()
        try:
            val = float(val_str)
        except ValueError:
            continue

        labels: dict[str, str] = {}
        if labels_str:
            for k, v in _LABEL_PAIR_RE.findall(labels_str):
                labels[k] = v

        if name == _SPEC_PER_POS_METRIC:
            pos = labels.get("position", labels.get("pos", "0"))
            per_pos[pos] = per_pos.get(pos, 0.0) + val
        else:
            totals[name] = totals.get(name, 0.0) + val

    # Normalize prefix cache hit/query metric names across vLLM versions
    prefix_hits = totals.get("vllm:prefix_cache_hits_total", totals.get("vllm:gpu_prefix_cache_hits_total", 0.0))
    prefix_queries = totals.get(
        "vllm:prefix_cache_queries_total", totals.get("vllm:gpu_prefix_cache_queries_total", 0.0)
    )

    return {
        "spec_decode_num_drafts_total": totals.get(_SPEC_DRAFTS_METRIC, 0.0),
        "spec_decode_num_draft_tokens_total": totals.get(_SPEC_DRAFT_TOKS_METRIC, 0.0),
        "spec_decode_num_accepted_tokens_total": totals.get(_SPEC_ACCEPTED_METRIC, 0.0),
        "spec_decode_num_accepted_tokens_per_pos_total": per_pos,
        "prefix_cache_hits": prefix_hits,
        "prefix_cache_queries": prefix_queries,
        "num_requests_running": totals.get("vllm:num_requests_running", 0.0),
        "raw_totals": totals,
    }


def compute_spec_decode_deltas(pre: dict[str, Any], post: dict[str, Any]) -> dict[str, Any]:
    """Compute exact counter deltas `post - pre` between two Prometheus snapshots."""
    pre_pos = pre.get("spec_decode_num_accepted_tokens_per_pos_total", {})
    post_pos = post.get("spec_decode_num_accepted_tokens_per_pos_total", {})
    all_positions = sorted(set(pre_pos.keys()) | set(post_pos.keys()), key=lambda x: int(x) if x.isdigit() else 999)
    delta_per_pos = {p: max(0.0, float(post_pos.get(p, 0.0)) - float(pre_pos.get(p, 0.0))) for p in all_positions}

    return {
        "delta_drafts": max(
            0.0, float(post.get("spec_decode_num_drafts_total", 0.0)) - float(pre.get("spec_decode_num_drafts_total", 0.0))
        ),
        "delta_draft_tokens": max(
            0.0,
            float(post.get("spec_decode_num_draft_tokens_total", 0.0))
            - float(pre.get("spec_decode_num_draft_tokens_total", 0.0)),
        ),
        "delta_accepted_tokens": max(
            0.0,
            float(post.get("spec_decode_num_accepted_tokens_total", 0.0))
            - float(pre.get("spec_decode_num_accepted_tokens_total", 0.0)),
        ),
        "delta_accepted_per_pos": delta_per_pos,
        "delta_prefix_cache_hits": max(
            0.0, float(post.get("prefix_cache_hits", 0.0)) - float(pre.get("prefix_cache_hits", 0.0))
        ),
        "delta_prefix_cache_queries": max(
            0.0, float(post.get("prefix_cache_queries", 0.0)) - float(pre.get("prefix_cache_queries", 0.0))
        ),
    }


def compute_spec_decode_metrics(
    pre: dict[str, Any],
    post: dict[str, Any],
    is_ar: bool = False,
) -> dict[str, Any]:
    """Compute exact tau = 1 + dA/dD, alpha = dA/dP, and per-position acceptance p_j."""
    deltas = compute_spec_decode_deltas(pre, post)
    d_drafts = deltas["delta_drafts"]
    d_draft_toks = deltas["delta_draft_tokens"]
    d_accepted = deltas["delta_accepted_tokens"]

    if is_ar or d_drafts <= 0.0:
        tau = 1.0
        alpha = 0.0
        per_pos_rate = {p: 0.0 for p in deltas["delta_accepted_per_pos"]}
    else:
        tau = 1.0 + (d_accepted / d_drafts)
        alpha = (d_accepted / d_draft_toks) if d_draft_toks > 0.0 else 0.0
        per_pos_rate = {p: val / d_drafts for p, val in deltas["delta_accepted_per_pos"].items()}

    q = deltas["delta_prefix_cache_queries"]
    prefix_hit_rate = (deltas["delta_prefix_cache_hits"] / q) if q > 0.0 else 0.0

    return {
        **deltas,
        "tau": tau,
        "alpha": alpha,
        "per_position_acceptance": per_pos_rate,
        "prefix_cache_hit_rate": prefix_hit_rate,
    }


def verify_token_accounting(
    delta_accepted: float,
    delta_drafts: float,
    output_token_counts: list[int],
    tolerance: float = 0.02,
) -> tuple[bool, float]:
    """Check `|(dA + dD) - sum(L_i - 1)| / sum(L_i - 1) <= tolerance` (Gate G2.1)."""
    denom = float(sum(max(0, int(L) - 1) for L in output_token_counts))
    if denom <= 0.0:
        return True, 0.0
    rel_err = abs((delta_accepted + delta_drafts) - denom) / denom
    return rel_err <= tolerance, rel_err


def compute_latency_and_throughput(
    records: list[dict[str, Any]],
    wall_clock_s: float | None = None,
) -> dict[str, Any]:
    """Compute Aggregate Decode TPS, E2E TPS, TTFT (mean/P50/P95), TPOT, and optional system wall-clock TPS."""
    if not records:
        out = {
            "num_requests": 0,
            "excluded_short_decode": 0,
            "total_output_tokens": 0,
            "decode_tps_agg": 0.0,
            "e2e_tps_agg": 0.0,
            "ttft_ms_mean": 0.0,
            "ttft_ms_p50": 0.0,
            "ttft_ms_p95": 0.0,
            "tpot_ms_mean": 0.0,
            "tpot_ms_p50": 0.0,
        }
        if wall_clock_s is not None and wall_clock_s > 0.0:
            out["suite_wall_clock_s"] = round(float(wall_clock_s), 5)
            out["system_output_tps"] = 0.0
            out["system_decode_tps"] = 0.0
        return out

    ttfts = [float(r["ttft_ms"]) for r in records if r.get("ttft_ms") is not None]
    tpots = [float(r["tpot_ms"]) for r in records if r.get("tpot_ms") is not None and int(r.get("output_tokens", 0)) > 1]

    decode_toks = 0
    decode_time_s = 0.0
    excluded_short = 0
    e2e_toks = 0
    e2e_time_s = 0.0

    for r in records:
        out_toks = int(r.get("output_tokens", 0))
        e2e_toks += out_toks
        e2e_time_s += float(r.get("e2e_time_s", 0.0))
        if out_toks > 1 and float(r.get("decode_time_s", 0.0)) > 0.0:
            decode_toks += out_toks - 1
            decode_time_s += float(r["decode_time_s"])
        else:
            excluded_short += 1

    ttfts_sorted = sorted(ttfts) if ttfts else [0.0]
    p95_idx = min(len(ttfts_sorted) - 1, int(0.95 * (len(ttfts_sorted) - 1)))

    out = {
        "num_requests": len(records),
        "excluded_short_decode": excluded_short,
        "total_output_tokens": e2e_toks,
        "decode_tps_agg": (decode_toks / decode_time_s) if decode_time_s > 0.0 else 0.0,
        "e2e_tps_agg": (e2e_toks / e2e_time_s) if e2e_time_s > 0.0 else 0.0,
        "ttft_ms_mean": statistics.fmean(ttfts) if ttfts else 0.0,
        "ttft_ms_p50": statistics.median(ttfts) if ttfts else 0.0,
        "ttft_ms_p95": ttfts_sorted[p95_idx],
        "tpot_ms_mean": statistics.fmean(tpots) if tpots else 0.0,
        "tpot_ms_p50": statistics.median(tpots) if tpots else 0.0,
    }
    if wall_clock_s is not None and wall_clock_s > 0.0:
        out["suite_wall_clock_s"] = round(float(wall_clock_s), 5)
        out["system_output_tps"] = e2e_toks / float(wall_clock_s)
        out["system_decode_tps"] = decode_toks / float(wall_clock_s)
    return out


# ---------------------------------------------------------------------------
# Suite Loading & Metadata Capture
# ---------------------------------------------------------------------------


def collect_hardware_and_git_metadata() -> dict[str, Any]:
    """Capture GPU SKU, compute capability, VRAM, and repo git SHA for Gate G2.1 / G5.3."""
    gpu_name = "CPU"
    compute_cap = "none"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            gpu_name = parts[0]
            if len(parts) > 1:
                compute_cap = parts[1]
    except Exception:
        pass

    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True, timeout=5).strip()
    except Exception:
        pass

    return {
        "gpu_name": gpu_name,
        "compute_capability": compute_cap,
        "gpu_memory_used_mib": get_gpu_memory_used_mib(),
        "git_sha": git_sha,
    }


def parse_suite_caps(spec: str | None) -> dict[str, int]:
    """Parse comma-separated `suite=N` caps (e.g., `mbpp_plus=100,ood_control=50`)."""
    caps: dict[str, int] = {}
    if not spec:
        return caps
    for raw in str(spec).split(","):
        item = raw.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid --suite-caps entry {item!r}; expected suite=N.")
        k, v = item.split("=", 1)
        k = k.strip()
        n = int(v.strip())
        if n > 0:
            caps[k] = n
    return caps


def load_suite_tasks(
    suite: str,
    drive_root: Path,
    smoke: bool = False,
    max_tasks_per_suite: int = DEFAULT_MAX_TASKS_PER_SUITE,
    suite_caps: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Load benchmark tasks for the requested suite.

    When ``smoke=False`` (all real benchmark runs), raises ``RuntimeError`` if a
    requested suite's real dataset cannot be loaded (zero silent toy fallbacks).
    """
    if smoke:
        limit: int | None = 5
    elif suite_caps and suite in suite_caps and suite_caps[suite] > 0:
        limit = int(suite_caps[suite])
    elif suite == "lcb_code_gen" and max_tasks_per_suite and max_tasks_per_suite > 0:
        limit = int(max_tasks_per_suite)
    else:
        limit = None
    tasks: list[dict[str, Any]] = []

    if suite == "humaneval_plus":
        evalplus_err: Exception | None = None
        hf_err: Exception | None = None
        try:
            from evalplus.data import get_human_eval_plus

            problems = get_human_eval_plus()
            for task_id, prob in problems.items():
                tasks.append(
                    {
                        "suite": suite,
                        "task_id": task_id,
                        "conversation_id": task_id,
                        "messages": [{"role": "user", "content": prob["prompt"]}],
                    }
                )
        except Exception as exc:
            evalplus_err = exc
            LOGGER.warning("EvalPlus HumanEval+ unavailable (%s); trying HF datasets evalplus/humanevalplus.", exc)
            try:
                from datasets import load_dataset

                ds = load_dataset("evalplus/humanevalplus", split="test")
                for idx, row in enumerate(ds):
                    tid = str(row.get("task_id") or f"HumanEval/{idx}")
                    tasks.append(
                        {
                            "suite": suite,
                            "task_id": tid,
                            "conversation_id": tid,
                            "messages": [{"role": "user", "content": str(row["prompt"])}],
                        }
                    )
            except Exception as exc2:
                hf_err = exc2

        if not tasks:
            if not smoke:
                raise RuntimeError(
                    "Failed to load real dataset for suite 'humaneval_plus' "
                    f"(evalplus error: {evalplus_err}; HF datasets error: {hf_err}). "
                    "Install evalplus or ensure HF datasets access to evalplus/humanevalplus."
                )
            LOGGER.warning("Smoke mode: using synthetic fallback tasks for humaneval_plus.")
            for i in range(5):
                tasks.append(
                    {
                        "suite": suite,
                        "task_id": f"HumanEval/{i}",
                        "conversation_id": f"HumanEval/{i}",
                        "messages": [{"role": "user", "content": f"Write a Python function `solve_{i}(x)` returning x * {i + 1}."}],
                    }
                )
    elif suite == "mbpp_plus":
        evalplus_err = None
        hf_err = None
        try:
            from evalplus.data import get_mbpp_plus

            problems = get_mbpp_plus()
            for task_id, prob in problems.items():
                tasks.append(
                    {
                        "suite": suite,
                        "task_id": task_id,
                        "conversation_id": task_id,
                        "messages": [{"role": "user", "content": prob["prompt"]}],
                    }
                )
        except Exception as exc:
            evalplus_err = exc
            LOGGER.warning("EvalPlus MBPP+ unavailable (%s); trying HF datasets evalplus/mbppplus.", exc)
            try:
                from datasets import load_dataset

                ds = load_dataset("evalplus/mbppplus", split="test")
                for idx, row in enumerate(ds):
                    tid = str(row.get("task_id") or f"Mbpp/{idx}")
                    tasks.append(
                        {
                            "suite": suite,
                            "task_id": tid,
                            "conversation_id": tid,
                            "messages": [{"role": "user", "content": str(row["prompt"])}],
                        }
                    )
            except Exception as exc2:
                hf_err = exc2

        if not tasks:
            if not smoke:
                raise RuntimeError(
                    "Failed to load real dataset for suite 'mbpp_plus' "
                    f"(evalplus error: {evalplus_err}; HF datasets error: {hf_err}). "
                    "Install evalplus or ensure HF datasets access to evalplus/mbppplus."
                )
            LOGGER.warning("Smoke mode: using synthetic fallback tasks for mbpp_plus.")
            for i in range(5):
                tasks.append(
                    {
                        "suite": suite,
                        "task_id": f"Mbpp/{i}",
                        "conversation_id": f"Mbpp/{i}",
                        "messages": [{"role": "user", "content": f"Write a Python function to compute sum of squares up to {i + 5}."}],
                    }
                )
    elif suite == "multiturn":
        canon = drive_root / "data" / "heldout_multiturn_200_canonical.jsonl"
        raw = drive_root / "data" / "heldout_multiturn_200.jsonl"
        src = canon if canon.exists() else raw
        if src.exists():
            with open(src, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    cid = rec.get("id", rec.get("task_id", f"mt_{len(tasks)}"))
                    tasks.append(
                        {
                            "suite": suite,
                            "task_id": cid,
                            "conversation_id": cid,
                            "messages": rec.get("messages", []),
                            "canonical_turns": rec.get("canonical_turns"),
                        }
                    )
        else:
            if not smoke:
                raise RuntimeError(
                    f"Missing real dataset for suite 'multiturn': neither {canon} nor {raw} exists."
                )
            LOGGER.warning("Smoke mode: using synthetic fallback tasks for multiturn.")
            for i in range(5):
                tasks.append(
                    {
                        "suite": suite,
                        "task_id": f"mt_{i}",
                        "conversation_id": f"mt_{i}",
                        "messages": [
                            {"role": "user", "content": f"Implement a stack class in Python (variant {i})."},
                            {"role": "user", "content": "Now add O(1) get_min() support and unit tests."},
                        ],
                    }
                )
    elif suite in ("lcb_code_gen", "lcb_self_repair", "ood_control", "causal_split", "long_context_256k"):
        custom_file = drive_root / "data" / f"{suite}.jsonl"
        if custom_file.exists():
            with open(custom_file, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    tid = rec.get("task_id", rec.get("id", f"{suite}_{len(tasks)}"))
                    tasks.append(
                        {
                            "suite": suite,
                            "task_id": tid,
                            "conversation_id": tid,
                            "bucket": rec.get("bucket"),
                            "messages": rec.get("messages", [{"role": "user", "content": rec.get("prompt", "")}]),
                        }
                    )
        elif suite == "lcb_code_gen":
            # Direct JSONL download via hf_hub_download (datasets 4.x drops loading scripts)
            try:
                from huggingface_hub import hf_hub_download

                hf_token = os.environ.get("HF_TOKEN")
                lcb_files = (
                    "test.jsonl",
                    "test2.jsonl",
                    "test3.jsonl",
                    "test4.jsonl",
                    "test5.jsonl",
                    "test6.jsonl",
                )
                for fn in lcb_files:
                    local_path = hf_hub_download(
                        "livecodebench/code_generation_lite",
                        filename=fn,
                        repo_type="dataset",
                        token=hf_token,
                    )
                    with open(local_path, "r", encoding="utf-8") as f:
                        for line in f:
                            if not line.strip():
                                continue
                            rec = json.loads(line)
                            tid = str(rec.get("question_id") or f"lcb_{len(tasks)}")
                            parts = [
                                str(rec.get("question_title", "")).strip(),
                                str(rec.get("question_content", "")).strip(),
                                str(rec.get("starter_code", "")).strip(),
                            ]
                            prompt = "\n\n".join(p for p in parts if p)
                            tasks.append(
                                {
                                    "suite": suite,
                                    "task_id": tid,
                                    "conversation_id": tid,
                                    "messages": [{"role": "user", "content": prompt}],
                                }
                            )
            except Exception as exc:
                if not smoke:
                    raise RuntimeError(
                        f"Failed to load real dataset for suite 'lcb_code_gen' via hf_hub_download ({exc}). "
                        f"Provide {custom_file} or ensure HF Hub access to livecodebench/code_generation_lite."
                    ) from exc
                LOGGER.warning("Smoke mode: LiveCodeBench unavailable (%s); using synthetic fallback tasks.", exc)
                for i in range(5):
                    tasks.append(
                        {
                            "suite": suite,
                            "task_id": f"{suite}_{i}",
                            "conversation_id": f"{suite}_{i}",
                            "messages": [
                                {
                                    "role": "user",
                                    "content": f"[{suite}] Solve algorithmic coding problem #{i} in Python with optimal complexity.",
                                }
                            ],
                        }
                    )
        elif suite == "ood_control":
            try:
                from datasets import load_dataset

                ds = load_dataset("openai/gsm8k", "main", split="test[:100]")
                for idx, row in enumerate(ds):
                    tid = f"gsm8k_{idx}"
                    tasks.append(
                        {
                            "suite": suite,
                            "task_id": tid,
                            "conversation_id": tid,
                            "messages": [{"role": "user", "content": str(row["question"])}],
                        }
                    )
            except Exception as exc:
                if not smoke:
                    raise RuntimeError(
                        f"Failed to load real dataset for suite 'ood_control' ({custom_file} missing and "
                        f"HF datasets openai/gsm8k failed: {exc})."
                    ) from exc
                LOGGER.warning("Smoke mode: openai/gsm8k unavailable (%s); using synthetic fallback tasks.", exc)
                for i in range(5):
                    tasks.append(
                        {
                            "suite": suite,
                            "task_id": f"{suite}_{i}",
                            "conversation_id": f"{suite}_{i}",
                            "messages": [
                                {
                                    "role": "user",
                                    "content": f"[{suite}] Solve math reasoning problem #{i}: compute 17 * ({i + 3}) + 42.",
                                }
                            ],
                        }
                    )
        else:
            if not smoke:
                raise RuntimeError(
                    f"Missing real dataset for suite '{suite}': {custom_file} does not exist."
                )
            LOGGER.warning("Smoke mode: using synthetic fallback tasks for %s.", suite)
            for i in range(5):
                tasks.append(
                    {
                        "suite": suite,
                        "task_id": f"{suite}_{i}",
                        "conversation_id": f"{suite}_{i}",
                        "messages": [
                            {
                                "role": "user",
                                "content": f"[{suite}] Solve algorithmic coding problem #{i} in Python with optimal complexity.",
                            }
                        ],
                    }
                )
    else:
        raise ValueError(f"Unknown suite: {suite}")

    return tasks[:limit] if limit is not None else tasks


# ---------------------------------------------------------------------------
# Async SSE Client & Benchmark Runner
# ---------------------------------------------------------------------------


async def fetch_metrics(session: Any, base_url: str) -> dict[str, Any]:
    async with session.get(f"{base_url.rstrip('/')}/metrics") as resp:
        resp.raise_for_status()
        text = await resp.text()
    return parse_prometheus_metrics(text)


async def wait_for_quiescence(session: Any, base_url: str, timeout_s: float = 60.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        snap = await fetch_metrics(session, base_url)
        if snap.get("num_requests_running", 0.0) == 0.0:
            return snap
        await asyncio.sleep(0.25)
    return await fetch_metrics(session, base_url)


async def stream_chat_completion(
    session: Any,
    base_url: str,
    model_id: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    seed: int,
    reasoning_effort: str,
    stop_token_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Stream one `/v1/chat/completions` SSE request and measure exact TTFT/decode/E2E timings."""
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    if stop_token_ids:
        payload["stop_token_ids"] = stop_token_ids

    t_sent = time.perf_counter()
    t_first: float | None = None
    t_last = t_sent

    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    finish_reason = "unknown"
    usage: dict[str, int] = {}

    async with session.post(f"{base_url.rstrip('/')}/v1/chat/completions", json=payload) as resp:
        resp.raise_for_status()
        async for raw_bytes in resp.content:
            line = raw_bytes.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if chunk.get("usage"):
                usage = chunk["usage"]

            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}

            r_tok = delta.get("reasoning_content") or delta.get("reasoning") or ""
            c_tok = delta.get("content") or ""
            if r_tok or c_tok:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_last = now
                if r_tok:
                    reasoning_parts.append(r_tok)
                if c_tok:
                    content_parts.append(c_tok)

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    t_last = max(t_last, t_first)

    reasoning_text = "".join(reasoning_parts)
    content_text = "".join(content_parts)
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    output_tokens = int(usage.get("completion_tokens", 0))
    ttft_ms = (t_first - t_sent) * 1000.0
    decode_time_s = max(0.0, t_last - t_first)
    e2e_time_s = max(1e-6, t_last - t_sent)
    decode_tps = ((output_tokens - 1) / decode_time_s) if (output_tokens > 1 and decode_time_s > 0.0) else 0.0
    tpot_ms = (decode_time_s / (output_tokens - 1) * 1000.0) if (output_tokens > 1 and decode_time_s > 0.0) else 0.0

    combined = f"{reasoning_text}\n<|content_text|>\n{content_text}"
    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": len(reasoning_text.split()),
        "content_tokens": len(content_text.split()),
        "finish_reason": finish_reason,
        "has_content_after_reasoning": bool(content_text.strip()),
        "max_token_id": 0,  # Populated via raw-token audit when available
        "output_sha256": hashlib.sha256(combined.encode("utf-8")).hexdigest(),
        "ttft_ms": round(ttft_ms, 3),
        "decode_time_s": round(decode_time_s, 5),
        "e2e_time_s": round(e2e_time_s, 5),
        "decode_tps": round(decode_tps, 3),
        "e2e_tps": round(output_tokens / e2e_time_s, 3),
        "tpot_ms": round(tpot_ms, 3),
        "reasoning_text": reasoning_text,
        "content_text": content_text,
    }


async def run_benchmark_async(args: argparse.Namespace) -> int:
    import aiohttp

    output_dir = args.output_dir or (args.drive_root / "benchmarks" / args.arm)
    output_dir.mkdir(parents=True, exist_ok=True)
    requests_jsonl = output_dir / "requests.jsonl"
    heartbeat_path = args.drive_root / "logs" / f"benchmark_{args.arm}_heartbeat.json"
    is_ar = args.arm == "run_a_ar"

    # Preflight verification before Run C: ensure vLLM LiLiCorr patch is active
    patch_status: dict[str, Any] | None = None
    if args.arm == "run_c_lilicorr" and not getattr(args, "skip_patch_check", False):
        patch_status = verify_lilicorr_patch_active(getattr(args, "vllm_root", None))
        LOGGER.info("Verified vLLM LiLiCorr patch is active at %s", patch_status["vllm_root"])

    # Load already-completed keys for crash resumability
    completed_keys: set[tuple[str, str, int, int, str]] = set()
    existing_records: list[dict[str, Any]] = []
    if requests_jsonl.exists():
        with open(requests_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                existing_records.append(rec)
                completed_keys.add(
                    (
                        str(rec["suite"]),
                        str(rec["task_id"]),
                        int(rec.get("turn_idx", 0)),
                        int(rec.get("replicate", 0)),
                        str(rec.get("regime", "greedy")),
                    )
                )

    timeout = aiohttp.ClientTimeout(total=1800)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # Phase 1: Capture /v1/models, /metrics, nvidia-smi -> run_metadata.json
        async with session.get(f"{args.base_url.rstrip('/')}/v1/models") as resp:
            resp.raise_for_status()
            models_info = await resp.json()
        model_id = models_info["data"][0]["id"]
        hw_meta = collect_hardware_and_git_metadata()
        cudagraph_mode = getattr(args, "cudagraph_mode", DEFAULT_CUDAGRAPH_MODE)
        max_model_len = int(getattr(args, "max_model_len", DEFAULT_MAX_MODEL_LEN))
        max_num_batched_tokens = int(getattr(args, "max_num_batched_tokens", DEFAULT_MAX_NUM_BATCHED_TOKENS))
        gpu_memory_utilization = float(getattr(args, "gpu_memory_utilization", DEFAULT_GPU_MEMORY_UTILIZATION))
        max_tasks_per_suite = int(getattr(args, "max_tasks_per_suite", DEFAULT_MAX_TASKS_PER_SUITE))
        suite_caps = parse_suite_caps(getattr(args, "suite_caps", None))
        stochastic_reps_override = getattr(args, "stochastic_reps", None)
        draft_model = getattr(args, "draft_model", None)
        draft_sample_method = DEFAULT_DRAFT_SAMPLE_METHOD if args.arm in ("run_b_dspark", "run_c_lilicorr") else None
        expected_serve_cmd: list[str] | None = None
        if args.arm != "run_c_lilicorr" or draft_model is not None:
            expected_serve_cmd = build_vllm_serve_command(
                arm=args.arm,
                model_id=model_id,
                max_model_len=max_model_len,
                max_num_batched_tokens=max_num_batched_tokens,
                gpu_memory_utilization=gpu_memory_utilization,
                cudagraph_mode=cudagraph_mode,
                num_speculative_tokens=args.k,
                draft_model=draft_model,
                seed=args.seed,
            )
        run_metadata = {
            "arm": args.arm,
            "model_id": model_id,
            "base_url": args.base_url,
            "cudagraph_mode": cudagraph_mode,
            "max_model_len": max_model_len,
            "max_num_batched_tokens": max_num_batched_tokens,
            "gpu_memory_utilization": gpu_memory_utilization,
            "draft_sample_method": draft_sample_method,
            "draft_model": str(draft_model) if draft_model else None,
            "lilicorr_patch_active": bool(patch_status["active"]) if patch_status else None,
            "expected_serve_cmd": expected_serve_cmd,
            "k": args.k,
            "concurrency": args.concurrency,
            "reasoning_effort": args.reasoning_effort,
            "max_tokens": args.max_tokens,
            "max_tasks_per_suite": max_tasks_per_suite,
            "suite_caps": suite_caps or None,
            "stochastic_reps": int(stochastic_reps_override) if stochastic_reps_override is not None else None,
            "seed": args.seed,
            "smoke": args.smoke,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **hw_meta,
        }
        (output_dir / "run_metadata.json").write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")

        # Phase 2: Warmup prompts (discarded) + wait for quiescence
        num_warmup = 2 if args.smoke else args.warmup_prompts
        LOGGER.info("Running %d warmup prompt(s) on %s (%s)...", num_warmup, args.arm, model_id)
        for w_i in range(num_warmup):
            await stream_chat_completion(
                session=session,
                base_url=args.base_url,
                model_id=model_id,
                messages=[{"role": "user", "content": f"Write a one-line Python function returning {w_i}."}],
                temperature=0.0,
                max_tokens=64,
                seed=args.seed + w_i,
                reasoning_effort=args.reasoning_effort,
            )
        await wait_for_quiescence(session, args.base_url)

        if args.suites == "all":
            suites = ["humaneval_plus", "mbpp_plus", "lcb_code_gen", "multiturn", "ood_control"]
            if (args.drive_root / "data" / "lcb_self_repair.jsonl").exists():
                suites.insert(3, "lcb_self_repair")
        else:
            suites = [s.strip() for s in args.suites.split(",") if s.strip()]
        regimes = ["greedy", "stochastic"] if args.regime == "both" else [args.regime]
        suite_summaries: dict[str, Any] = {}
        canonical_mt_rows: list[dict[str, Any]] = []

        for regime in regimes:
            temp = 0.0 if regime == "greedy" else 1.0
            for suite in suites:
                if regime == "stochastic" and suite in ("lcb_self_repair", "ood_control"):
                    continue
                tasks = load_suite_tasks(
                    suite,
                    args.drive_root,
                    smoke=args.smoke,
                    max_tasks_per_suite=max_tasks_per_suite,
                    suite_caps=suite_caps,
                )
                reps = 1
                if regime == "stochastic" and not args.smoke:
                    if stochastic_reps_override is not None:
                        reps = max(1, int(stochastic_reps_override))
                    elif suite == "humaneval_plus":
                        reps = 3
                    elif suite == "mbpp_plus":
                        reps = 2
                        if "mbpp_plus" not in suite_caps:
                            tasks = tasks[:150]
                    elif suite == "lcb_code_gen":
                        if "lcb_code_gen" not in suite_caps:
                            tasks = tasks[:100]

                existing_for_suite = [
                    r
                    for r in existing_records
                    if str(r.get("suite")) == suite and str(r.get("regime", "greedy")) == regime
                ]
                pre_suite = await wait_for_quiescence(session, args.base_url)
                suite_records: list[dict[str, Any]] = []
                sem = asyncio.Semaphore(max(1, args.concurrency))

                async def run_one(task: dict[str, Any], rep: int, idx: int) -> None:
                    async with sem:
                        history: list[dict[str, str]] = []
                        user_turns = [m for m in task["messages"] if m.get("role") == "user"]
                        canon_turns = task.get("canonical_turns") or []

                        for t_idx, u_msg in enumerate(user_turns):
                            key = (suite, str(task["task_id"]), t_idx, rep, regime)
                            if key in completed_keys:
                                if t_idx < len(canon_turns):
                                    history.append(u_msg)
                                    history.append({"role": "assistant", "content": canon_turns[t_idx]})
                                continue

                            history.append(u_msg)
                            req_seed = args.seed + 1000 * rep + idx + 17 * t_idx
                            pre_req = await fetch_metrics(session, args.base_url) if args.concurrency == 1 else None
                            res = await stream_chat_completion(
                                session=session,
                                base_url=args.base_url,
                                model_id=model_id,
                                messages=history,
                                temperature=temp,
                                max_tokens=args.max_tokens,
                                seed=req_seed,
                                reasoning_effort=args.reasoning_effort,
                            )
                            post_req = await fetch_metrics(session, args.base_url) if args.concurrency == 1 else None
                            spec_req = (
                                compute_spec_decode_metrics(pre_req, post_req, is_ar=is_ar)
                                if (pre_req is not None and post_req is not None)
                                else {}
                            )

                            record = {
                                "run_id": args.arm,
                                "regime": regime,
                                "temperature": temp,
                                "suite": suite,
                                "task_id": task["task_id"],
                                "bucket": task.get("bucket"),
                                "conversation_id": task.get("conversation_id", task["task_id"]),
                                "turn_idx": t_idx,
                                "replicate": rep,
                                "seed": req_seed,
                                **res,
                                "spec_drafts": spec_req.get("delta_drafts", 0.0),
                                "spec_draft_tokens": spec_req.get("delta_draft_tokens", 0.0),
                                "spec_accepted_tokens": spec_req.get("delta_accepted_tokens", 0.0),
                                "spec_accepted_per_pos": spec_req.get("delta_accepted_per_pos", {}),
                                "tau": spec_req.get("tau", 1.0 if is_ar else 0.0),
                                "alpha": spec_req.get("alpha", 0.0),
                                "prefix_cache_hits": spec_req.get("delta_prefix_cache_hits", 0.0),
                                "prefix_cache_queries": spec_req.get("delta_prefix_cache_queries", 0.0),
                            }
                            with open(requests_jsonl, "a", encoding="utf-8") as out_f:
                                out_f.write(json.dumps(record) + "\n")
                            suite_records.append(record)
                            completed_keys.add(key)

                            # Advance multi-turn history using frozen canonical reply when available
                            asst_reply = canon_turns[t_idx] if t_idx < len(canon_turns) else res["content_text"]
                            history.append({"role": "assistant", "content": asst_reply})

                        if is_ar and suite == "multiturn" and regime == "greedy" and rep == 0 and not canon_turns:
                            canonical_mt_rows.append(
                                {
                                    "id": task["task_id"],
                                    "messages": user_turns,
                                    "canonical_turns": [m["content"] for m in history if m["role"] == "assistant"],
                                }
                            )

                coros = [run_one(task, rep, idx) for rep in range(reps) for idx, task in enumerate(tasks)]
                suite_t0 = time.perf_counter()
                await asyncio.gather(*coros)
                suite_wall_s = max(1e-6, time.perf_counter() - suite_t0)

                post_suite = await wait_for_quiescence(session, args.base_url)
                spec_suite = compute_spec_decode_metrics(pre_suite, post_suite, is_ar=is_ar)
                all_suite_records = existing_for_suite + suite_records
                if existing_for_suite and args.concurrency == 1 and not is_ar:
                    # Reconstruct full-suite spec decode counters across resumed + new requests
                    tot_drafts = sum(float(r.get("spec_drafts", 0.0)) for r in all_suite_records)
                    tot_draft_toks = sum(float(r.get("spec_draft_tokens", 0.0)) for r in all_suite_records)
                    tot_acc = sum(float(r.get("spec_accepted_tokens", 0.0)) for r in all_suite_records)
                    per_pos_sum: dict[str, float] = {}
                    for r in all_suite_records:
                        for p, v in (r.get("spec_accepted_per_pos") or {}).items():
                            per_pos_sum[str(p)] = per_pos_sum.get(str(p), 0.0) + float(v)
                    spec_suite_full = {
                        "delta_drafts": tot_drafts,
                        "delta_draft_tokens": tot_draft_toks,
                        "delta_accepted_tokens": tot_acc,
                        "delta_accepted_per_pos": per_pos_sum,
                        "delta_prefix_cache_hits": sum(float(r.get("prefix_cache_hits", 0.0)) for r in all_suite_records),
                        "delta_prefix_cache_queries": sum(float(r.get("prefix_cache_queries", 0.0)) for r in all_suite_records),
                        "tau": (1.0 + tot_acc / tot_drafts) if tot_drafts > 0.0 else 1.0,
                        "alpha": (tot_acc / tot_draft_toks) if tot_draft_toks > 0.0 else 0.0,
                        "per_position_acceptance": (
                            {p: v / tot_drafts for p, v in per_pos_sum.items()} if tot_drafts > 0.0 else {}
                        ),
                        "prefix_cache_hit_rate": 0.0,
                    }
                    acct_ok, acct_err = verify_token_accounting(
                        tot_acc, tot_drafts, [r["output_tokens"] for r in all_suite_records]
                    )
                    spec_suite = spec_suite_full
                else:
                    acct_ok, acct_err = verify_token_accounting(
                        spec_suite["delta_accepted_tokens"],
                        spec_suite["delta_drafts"],
                        [r["output_tokens"] for r in suite_records],
                    )
                perf_suite = compute_latency_and_throughput(
                    all_suite_records,
                    wall_clock_s=(suite_wall_s if not existing_for_suite else None),
                )

                suite_key = f"{suite}_{regime}"
                suite_summaries[suite_key] = {
                    "spec_decode": spec_suite,
                    "performance": perf_suite,
                    "token_accounting_ok": acct_ok if not is_ar else True,
                    "token_accounting_rel_err": round(acct_err, 5),
                }

                # Emit EvalPlus samples.jsonl using parser-separated `content_text`
                if suite in ("humaneval_plus", "mbpp_plus") and all_suite_records:
                    samples_path = output_dir / f"{suite}_{regime}_samples.jsonl"
                    with open(samples_path, "w", encoding="utf-8") as sf:
                        for r in all_suite_records:
                            sf.write(json.dumps({"task_id": r["task_id"], "solution": r["content_text"]}) + "\n")

                write_heartbeat(
                    heartbeat_path,
                    {
                        "pid": os.getpid(),
                        "status": "running",
                        "arm": args.arm,
                        "last_completed_suite": suite_key,
                        "tau": round(spec_suite["tau"], 4),
                        "decode_tps": round(perf_suite["decode_tps_agg"], 2),
                    },
                )

        if canonical_mt_rows and not args.smoke:
            canon_path = args.drive_root / "data" / "heldout_multiturn_200_canonical.jsonl"
            canon_path.parent.mkdir(parents=True, exist_ok=True)
            with open(canon_path, "w", encoding="utf-8") as cf:
                for row in canonical_mt_rows:
                    cf.write(json.dumps(row) + "\n")
            LOGGER.info("Froze %d canonical multi-turn conversations -> %s", len(canonical_mt_rows), canon_path)

        summary = {
            "metadata": run_metadata,
            "suites": suite_summaries,
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        write_heartbeat(heartbeat_path, {"pid": os.getpid(), "status": "completed", "arm": args.arm})
        print(json.dumps(summary, indent=2))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2/5: Async vLLM Dual-Regime Benchmark Runner")
    parser.add_argument("--drive-root", type=Path, default=DRIVE_ROOT)
    parser.add_argument("--arm", choices=["run_a_ar", "run_b_dspark", "run_c_lilicorr"], required=True)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--suites", type=str, default="all")
    parser.add_argument("--regime", choices=["greedy", "stochastic", "both"], default="both")
    parser.add_argument("--k", type=int, default=7)
    parser.add_argument(
        "--cudagraph-mode",
        type=str,
        default=DEFAULT_CUDAGRAPH_MODE,
        choices=["FULL_AND_PIECEWISE", "PIECEWISE", "FULL", "NONE"],
        help="vLLM CUDA graph mode (default: FULL_AND_PIECEWISE per Gate G0.2)",
    )
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    parser.add_argument("--max-num-batched-tokens", type=int, default=DEFAULT_MAX_NUM_BATCHED_TOKENS)
    parser.add_argument("--gpu-memory-utilization", type=float, default=DEFAULT_GPU_MEMORY_UTILIZATION)
    parser.add_argument(
        "--max-tasks-per-suite",
        type=int,
        default=DEFAULT_MAX_TASKS_PER_SUITE,
        help="Deterministic cap for large suites like lcb_code_gen (default: 200; 0 = uncapped)",
    )
    parser.add_argument(
        "--suite-caps",
        type=str,
        default=None,
        help="Optional comma-separated per-suite caps (e.g. 'mbpp_plus=100,ood_control=50')",
    )
    parser.add_argument(
        "--stochastic-reps",
        type=int,
        default=None,
        help="Optional override for stochastic (T=1.0) replicates per prompt (default: 3 HE+, 2 MBPP+, 1 others)",
    )
    parser.add_argument(
        "--manage-server",
        action="store_true",
        help="Start and stop the local vLLM server automatically around the benchmark run",
    )
    parser.add_argument(
        "--server-timeout",
        type=int,
        default=int(os.environ.get("VLLM_STARTUP_TIMEOUT", "600")),
        help="Health-check startup timeout in seconds when --manage-server is set",
    )
    parser.add_argument(
        "--draft-model",
        type=Path,
        default=None,
        help="Path to exported LiLiCorr draft checkpoint dir (for Run C)",
    )
    parser.add_argument(
        "--vllm-root",
        type=Path,
        default=None,
        help="Optional explicit vllm package root for Run C patch preflight check",
    )
    parser.add_argument(
        "--skip-patch-check",
        action="store_true",
        help="Skip vLLM LiLiCorr patch preflight check (for remote/mock servers)",
    )
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--reasoning-effort", type=str, default="high")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-prompts", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)
    if not args.manage_server:
        return asyncio.run(run_benchmark_async(args))

    if args.arm == "run_c_lilicorr" and not args.skip_patch_check:
        verify_lilicorr_patch_active(args.vllm_root)

    parsed_url = urllib.parse.urlparse(args.base_url)
    host = parsed_url.hostname or "127.0.0.1"
    port = parsed_url.port or 8000
    serve_cmd = build_vllm_serve_command(
        arm=args.arm,
        model_id=args.model_id,
        host=host,
        port=port,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
        cudagraph_mode=args.cudagraph_mode,
        num_speculative_tokens=args.k,
        draft_model=args.draft_model,
    )
    log_path = args.drive_root / "logs" / f"vllm_{args.arm}_k{args.k}.log"
    pid_path = LOCAL_LOGS / f"vllm_{args.arm}_k{args.k}.pid"
    health_url = f"{args.base_url.rstrip('/')}/health"

    LOGGER.info("Starting managed vLLM server for %s (k=%d): %s", args.arm, args.k, " ".join(serve_cmd))
    try:
        start_vllm_server(
            cmd=serve_cmd,
            log_path=log_path,
            pid_path=pid_path,
            health_url=health_url,
            timeout_s=args.server_timeout,
        )
        return asyncio.run(run_benchmark_async(args))
    finally:
        LOGGER.info("Stopping managed vLLM server for %s (k=%d)...", args.arm, args.k)
        stop_vllm_server(pid_path, max_vram_mib=500)


if __name__ == "__main__":
    raise SystemExit(main())
