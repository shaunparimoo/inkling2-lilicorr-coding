#!/usr/bin/env python3
"""Stage 3/4a on-policy trace generation with continuous streaming & atomic Parquet+zstd shards.

Uses offline `vllm.LLM` (Pure-AR by default, or lossless bundled DSpark when `--use-dspark`
is passed for Gate 0.5 speed A/B), disables the vision tower (`limit_mm_per_prompt={"image": 0}`),
preserves raw `prompt_token_ids` and `completion_token_ids` (never stripping
`<|content_thinking|>` / `<|content_text|>`), keeps up to `max_num_seqs` (128) requests
continuously active via `llm.llm_engine` (with automatic wave-batched `llm.generate()` fallback),
immediately re-enqueues multi-turn follow-up turns conditioned on on-policy assistant outputs,
atomically flushes Parquet+zstd shards + `RESUME_STATE.json` every `shard_size` (256) completed
prompts, auto-resumes from verified shards, and enforces SIGTERM + 20.0h SoftStopWatchdog flushes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zlib
from collections import Counter, deque
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.colab_ops import (
    DRIVE_ROOT,
    LOCAL_LOGS,
    LOCAL_WORK,
    SoftStopWatchdog,
    SpotPreemptionMonitor,
    atomic_sync_file_to_drive,
    configure_arch_caches,
    write_heartbeat,
)
try:
    from src.numerics import UNPADDED_VOCAB_SIZE
except ImportError:
    UNPADDED_VOCAB_SIZE = 200058

MAX_MULTITURN_TURNS = 6
DEFAULT_CONTENT_TEXT_TOKEN_ID = 200004
SHARD_PATTERN = re.compile(r"^shard_(\d{4})\.parquet$")

LOSSLESS_DSPARK_SPECULATIVE_CONFIG: dict[str, Any] = {
    "method": "dspark",
    "num_speculative_tokens": 7,
    "draft_sample_method": "probabilistic",
    "enable_adaptive_verification": False,
}


class _EngineAPIUnsupported(RuntimeError):
    """Raised when `llm.llm_engine` add_request/step signature differs from expected V1 API."""


# ---------------------------------------------------------------------------
# Pure Quality, Diagnostic, Engine-Config & Resume Helpers (unit-testable)
# ---------------------------------------------------------------------------


def has_repetition_loop(
    token_ids: list[int],
    text: str,
    ngram_len: int = 20,
    min_consecutive_repeats: int = 4,
    min_compression_ratio: float = 0.12,
) -> bool:
    """Detect degenerate repetition loops via consecutive 20-token n-grams or zlib ratio."""
    n = len(token_ids)
    if n >= ngram_len * min_consecutive_repeats:
        for i in range(0, n - ngram_len * min_consecutive_repeats + 1):
            window = token_ids[i : i + ngram_len]
            repeats = 1
            pos = i + ngram_len
            while pos + ngram_len <= n and token_ids[pos : pos + ngram_len] == window:
                repeats += 1
                pos += ngram_len
                if repeats >= min_consecutive_repeats:
                    return True

    if n >= 256 and text:
        raw_bytes = text.encode("utf-8", errors="ignore")
        if raw_bytes:
            ratio = len(zlib.compress(raw_bytes, level=6)) / len(raw_bytes)
            if ratio < min_compression_ratio:
                return True
    return False


def check_trace_quality(
    completion_token_ids: list[int],
    completion_text: str,
    finish_reason: str,
    content_thinking_id: int | None = None,
    content_text_id: int | None = None,
    allow_unclosed_thinking: bool = False,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Apply Stage 4a quantitative quality filters and compute per-trace diagnostics.

    Truncation policy:
      - Keep `finish_reason == "length"` rows where `reached_content_text` is True
        (preserves hard algorithmic traces that completed thinking and emitted code).
      - Drop degenerate unclosed-thinking truncations (`finish_reason == "length"`
        AND `not reached_content_text`).
    """
    max_tid = max(completion_token_ids) if completion_token_ids else -1
    has_padded_token = max_tid >= UNPADDED_VOCAB_SIZE

    has_thinking = (
        (content_thinking_id in completion_token_ids)
        if content_thinking_id is not None
        else ("<|content_thinking|>" in completion_text)
    )
    if content_text_id is not None:
        reached_content_text = content_text_id in completion_token_ids
    else:
        reached_content_text = (
            DEFAULT_CONTENT_TEXT_TOKEN_ID in completion_token_ids
            or "<|content_text|>" in completion_text
        )

    unclosed_thinking_truncation = bool(finish_reason == "length" and not reached_content_text)

    # Extract post-<|content_text|> text to check for empty final answers
    post_text = completion_text
    if "<|content_text|>" in completion_text:
        post_text = completion_text.split("<|content_text|>", 1)[1]
    post_text_clean = post_text.replace("<|end_message|>", "").strip()

    diag = {
        "max_token_id": max_tid,
        "has_padded_token": has_padded_token,
        "has_thinking": has_thinking,
        "has_content_text": reached_content_text,
        "reached_content_text": reached_content_text,
        "thinking_to_text_transition": bool(has_thinking and reached_content_text),
        "unclosed_thinking_truncation": unclosed_thinking_truncation,
        "finish_reason": finish_reason,
    }

    if has_padded_token:
        return False, "padded_token_id_ge_200058", diag
    if len(completion_token_ids) < 4:
        return False, "too_short_lt_4", diag
    if unclosed_thinking_truncation and not allow_unclosed_thinking:
        return False, "unclosed_thinking_truncation", diag
    if finish_reason == "stop" and reached_content_text and not post_text_clean:
        return False, "empty_content_text", diag
    if has_repetition_loop(completion_token_ids, completion_text):
        return False, "repetition_loop", diag

    return True, None, diag


def find_completed_shards(drive_traces_dir: Path) -> tuple[list[Path], set[str], int]:
    """Scan Drive traces dir for verified shard_XXXX.parquet files and return processed prompt IDs."""
    if not drive_traces_dir.exists():
        return [], set(), 0

    shards: list[tuple[int, Path]] = []
    for p in sorted(drive_traces_dir.iterdir()):
        m = SHARD_PATTERN.match(p.name)
        if m and p.is_file() and p.stat().st_size > 0:
            shards.append((int(m.group(1)), p))

    completed_paths: list[Path] = []
    processed_ids: set[str] = set()
    next_shard_idx = 0

    if not shards:
        return [], set(), 0

    import pyarrow.parquet as pq

    for idx, sp in shards:
        try:
            table = pq.read_table(sp, columns=["prompt_id"])
            processed_ids.update(table["prompt_id"].to_pylist())
            completed_paths.append(sp)
            next_shard_idx = max(next_shard_idx, idx + 1)
        except Exception as exc:
            print(f"[generate_traces] Warning: skipping unreadable shard {sp.name}: {exc}", flush=True)

    return completed_paths, processed_ids, next_shard_idx


def summarize_pilot_diagnostics(
    all_diagnostics: list[dict[str, Any]],
    drop_reasons: Counter[str],
    reasoning_effort: str,
    *,
    elapsed_s: float | None = None,
    total_gen_tokens: int | None = None,
    use_dspark: bool = False,
) -> dict[str, Any]:
    """Compute Gate G3.1 / Gate 0.5 diagnostics and reasoning_effort recommendation."""
    total = len(all_diagnostics)
    if total == 0:
        return {"gate": "G3.1", "total": 0, "passed": False}

    eos_count = sum(1 for d in all_diagnostics if d["finish_reason"] == "stop")
    trunc_count = sum(1 for d in all_diagnostics if d["finish_reason"] == "length")
    unclosed_count = sum(
        1
        for d in all_diagnostics
        if d.get(
            "unclosed_thinking_truncation",
            d.get("finish_reason") == "length"
            and not d.get("reached_content_text", d.get("has_content_text", False)),
        )
    )
    ocr2_rows = [d for d in all_diagnostics if d.get("source") == "opencodereasoning2"]
    ocr2_eos = sum(1 for d in ocr2_rows if d["finish_reason"] == "stop")
    trans_count = sum(1 for d in all_diagnostics if d.get("thinking_to_text_transition"))
    padded_hits = sum(1 for d in all_diagnostics if d.get("has_padded_token"))
    dropped_total = sum(drop_reasons.values())

    eos_rate = eos_count / total
    trunc_rate = trunc_count / total
    unclosed_thinking_drop_rate = unclosed_count / total
    ocr2_eos_rate = (ocr2_eos / len(ocr2_rows)) if ocr2_rows else 1.0
    transition_rate = trans_count / total
    drop_rate = dropped_total / total

    passed = (
        eos_rate >= 0.85
        and transition_rate >= 0.90
        and unclosed_thinking_drop_rate <= 0.15
        and padded_hits == 0
    )

    recommendation = (
        "SWITCH_TO_REASONING_EFFORT_MEDIUM"
        if unclosed_thinking_drop_rate > 0.15 and reasoning_effort == "high"
        else ("PROCEED_STAGE_3" if passed else "INVESTIGATE_QUALITY_FILTER")
    )

    result: dict[str, Any] = {
        "gate": "G3.1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "reasoning_effort": reasoning_effort,
        "use_dspark": bool(use_dspark),
        "total_turns_evaluated": total,
        "eos_rate": round(eos_rate, 4),
        "truncation_rate": round(trunc_rate, 4),
        "unclosed_thinking_drop_rate": round(unclosed_thinking_drop_rate, 4),
        "ocr2_eos_rate": round(ocr2_eos_rate, 4),
        "thinking_to_text_transition_rate": round(transition_rate, 4),
        "degenerate_drop_rate": round(drop_rate, 4),
        "padded_token_hits": padded_hits,
        "drop_reasons": dict(drop_reasons),
        "recommendation": recommendation,
        "passed": passed,
    }
    if elapsed_s is not None and total_gen_tokens is not None:
        safe_elapsed = max(1e-6, float(elapsed_s))
        result["elapsed_s"] = round(safe_elapsed, 2)
        result["total_gen_tokens"] = int(total_gen_tokens)
        result["net_tok_per_sec"] = round(float(total_gen_tokens) / safe_elapsed, 2)
    return result


def build_vllm_engine_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Construct locked Stage 4a vLLM `LLM(...)` kwargs from CLI args."""
    llm_kwargs: dict[str, Any] = {
        "model": args.model_id,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "kv_cache_dtype": args.kv_cache_dtype,
        "enable_prefix_caching": True,
        "limit_mm_per_prompt": {"image": 0},
        "trust_remote_code": True,
        "seed": args.seed,
        "compilation_config": {"cudagraph_mode": args.cudagraph_mode},
    }
    # Leave gpu_memory_utilization unset by default (per extensible_kv_cache.py:669)
    # to unlock full 71.91 GiB KV cache; only pass if explicitly specified.
    if args.gpu_memory_utilization is not None:
        llm_kwargs["gpu_memory_utilization"] = float(args.gpu_memory_utilization)
    if getattr(args, "use_dspark", False):
        llm_kwargs["speculative_config"] = dict(LOSSLESS_DSPARK_SPECULATIVE_CONFIG)
    return llm_kwargs


# ---------------------------------------------------------------------------
# Trace Generation Engine (Continuous Streaming + Wave-Batched Fallback)
# ---------------------------------------------------------------------------


def _load_stage0_token_metadata(stage0_report_path: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "content_thinking_id": None,
        "content_text_id": DEFAULT_CONTENT_TEXT_TOKEN_ID,
        "end_message_id": None,
        "strips_prior_thinking_in_multiturn": False,
    }
    if not stage0_report_path.exists():
        return meta
    try:
        rep = json.loads(stage0_report_path.read_text(encoding="utf-8"))
        hf_info = rep.get("env", {}).get("inkling2_hf_inspection", {})
        sids = hf_info.get("special_token_ids", {})
        meta["content_thinking_id"] = sids.get("<|content_thinking|>")
        if sids.get("<|content_text|>") is not None:
            meta["content_text_id"] = int(sids["<|content_text|>"])
        meta["end_message_id"] = sids.get("<|end_message|>")
        tpl = hf_info.get("chat_template_analysis", {})
        meta["strips_prior_thinking_in_multiturn"] = bool(tpl.get("strips_prior_thinking_in_multiturn", False))
    except Exception as exc:
        print(f"[generate_traces] Warning: could not parse {stage0_report_path}: {exc}", flush=True)
    return meta


def _render_chat_prompt_ids(
    tokenizer: Any,
    messages: list[dict[str, str]],
    reasoning_effort: str,
) -> list[int]:
    """Render prompt token IDs using native Inkling-2-Mini chat template + reasoning_effort."""
    try:
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
    except TypeError:
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
    # transformers >= 5.x returns a BatchEncoding (Mapping) with "input_ids"
    if isinstance(ids, Mapping) and "input_ids" in ids:
        ids = ids["input_ids"]
    elif hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if isinstance(ids, (list, tuple)) and len(ids) > 0 and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return [int(x) for x in ids]


def _extract_assistant_content_for_history(
    completion_text: str,
    strips_prior_thinking: bool,
) -> str:
    """Format on-policy assistant output for conditioning subsequent turns."""
    cleaned = completion_text.replace("<|end_message|>", "").strip()
    if strips_prior_thinking and "<|content_text|>" in cleaned:
        return cleaned.split("<|content_text|>", 1)[1].strip()
    return cleaned


def _flush_parquet_shard(
    rows: list[dict[str, Any]],
    shard_idx: int,
    local_traces_dir: Path,
    drive_traces_dir: Path,
) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    local_traces_dir.mkdir(parents=True, exist_ok=True)
    shard_name = f"shard_{shard_idx:04d}.parquet"
    local_path = local_traces_dir / shard_name
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, local_path, compression="zstd")
    return atomic_sync_file_to_drive(local_path, drive_traces_dir / shard_name)


def _load_prompts(prompts_path: Path, max_prompts: int, pilot: bool) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with prompts_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            records.append(json.loads(line))
            if not pilot and len(records) >= max_prompts:
                break

    if pilot:
        # Stratified pilot across sources up to max_prompts (e.g. 200 or 500)
        by_src: dict[str, list[dict[str, Any]]] = {}
        for r in records:
            by_src.setdefault(r.get("source", "unknown"), []).append(r)
        pilot_target = min(len(records), max_prompts)
        sources = sorted(by_src.keys())
        if not sources:
            return []
        per_src = max(1, pilot_target // len(sources))
        selected: list[dict[str, Any]] = []
        used_offsets: dict[str, int] = {}
        for src in sources:
            take = min(per_src, len(by_src[src]))
            selected.extend(by_src[src][:take])
            used_offsets[src] = take
        # Round-robin top-up if any source had fewer than per_src or remainder exists
        while len(selected) < pilot_target:
            added = False
            for src in sources:
                off = used_offsets[src]
                if off < len(by_src[src]) and len(selected) < pilot_target:
                    selected.append(by_src[src][off])
                    used_offsets[src] = off + 1
                    added = True
            if not added:
                break
        return selected[:pilot_target]

    return records[:max_prompts]


def _init_vllm_llm(llm_kwargs: dict[str, Any], cudagraph_mode: str) -> Any:
    """Instantiate `vllm.LLM` with graceful fallbacks for cudagraph_mode and unset gpu_memory_utilization."""
    from vllm import LLM

    kwargs = dict(llm_kwargs)
    try:
        return LLM(**kwargs)
    except (TypeError, ValueError) as exc:
        first_err = exc

    # Fallback 1: if gpu_memory_utilization was omitted and vLLM requires a float, set 0.95
    if "gpu_memory_utilization" not in kwargs and "gpu_memory_utilization" in str(first_err):
        print(
            f"[generate_traces] Warning: unset gpu_memory_utilization rejected ({first_err}); "
            "falling back to gpu_memory_utilization=0.95.",
            flush=True,
        )
        kwargs["gpu_memory_utilization"] = 0.95
        try:
            return LLM(**kwargs)
        except (TypeError, ValueError) as exc2:
            first_err = exc2

    # Fallback 2: drop compilation_config if rejected
    if "compilation_config" in kwargs:
        print(
            f"[generate_traces] Warning: compilation_config={cudagraph_mode} rejected ({first_err}); "
            "falling back to default vLLM compilation_config.",
            flush=True,
        )
        kwargs.pop("compilation_config", None)
        try:
            return LLM(**kwargs)
        except (TypeError, ValueError) as exc3:
            if "gpu_memory_utilization" not in kwargs:
                print(
                    f"[generate_traces] Warning: retrying with gpu_memory_utilization=0.95 after ({exc3}).",
                    flush=True,
                )
                kwargs["gpu_memory_utilization"] = 0.95
                return LLM(**kwargs)
            raise

    # Fallback 3: unset gpu_memory_utilization with generic error
    if "gpu_memory_utilization" not in kwargs:
        print(
            f"[generate_traces] Warning: LLM init failed with unset gpu_memory_utilization ({first_err}); "
            "retrying with gpu_memory_utilization=0.95.",
            flush=True,
        )
        kwargs["gpu_memory_utilization"] = 0.95
        return LLM(**kwargs)

    raise first_err


def _engine_add_request(
    engine: Any,
    request_id: str,
    prompt_token_ids: list[int],
    sampling_params: Any,
    use_tokens_prompt: bool,
) -> bool:
    """Enqueue a single request on `llm.llm_engine`, auto-detecting dict vs TokensPrompt."""
    if not use_tokens_prompt:
        try:
            engine.add_request(request_id, {"prompt_token_ids": prompt_token_ids}, sampling_params)
            return False
        except (TypeError, ValueError, AttributeError):
            pass
    try:
        from vllm.inputs import TokensPrompt

        engine.add_request(request_id, TokensPrompt(prompt_token_ids=prompt_token_ids), sampling_params)
        return True
    except Exception as exc:
        raise _EngineAPIUnsupported(f"llm_engine.add_request failed: {exc}") from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3/4a offline vLLM trace generation (continuous streaming).")
    parser.add_argument("--drive-root", type=Path, default=DRIVE_ROOT, help="Persistent Drive root.")
    parser.add_argument(
        "--prompts-path",
        type=Path,
        default=None,
        help="Path to prompt JSONL (defaults to coding_prompts_90_10.jsonl if present, else coding_prompts_100k.jsonl).",
    )
    parser.add_argument("--max-prompts", type=int, default=25_000, help="Total prompts to process.")
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Optional 0-based prompt index offset to skip already-attempted ranges (avoids re-running previously filtered prompts).",
    )
    parser.add_argument("--shard-size", type=int, default=256, help="Completed prompts per atomic Parquet+zstd shard.")
    parser.add_argument("--max-tokens", type=int, default=12288, help="Max new tokens per assistant turn.")
    parser.add_argument("--max-model-len", type=int, default=16384, help="vLLM max_model_len.")
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=2048,
        help="vLLM max_num_batched_tokens (2048 avoids the 68,241 conv-admission trap -> 3.83x admission boost).",
    )
    parser.add_argument("--max-num-seqs", type=int, default=128, help="vLLM max concurrent in-flight sequences.")
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="Optional vLLM gpu_memory_utilization (default None/unset to unlock full 71.91 GiB KV cache).",
    )
    parser.add_argument(
        "--kv-cache-dtype",
        type=str,
        default="auto",
        help="vLLM kv_cache_dtype (default 'auto' for pure BF16).",
    )
    parser.add_argument(
        "--cudagraph-mode",
        type=str,
        default="FULL_AND_PIECEWISE",
        help="vLLM V1 cudagraph_mode (FULL_AND_PIECEWISE or PIECEWISE).",
    )
    parser.add_argument("--reasoning-effort", type=str, default="high", help="Locked Inkling reasoning_effort.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling top_p.")
    parser.add_argument(
        "--use-dspark",
        action="store_true",
        help="Enable lossless bundled DSpark speculative decoding (k=7, probabilistic, adaptive=False) for Gate 0.5 speed A/B.",
    )
    parser.add_argument(
        "--allow-unclosed-thinking",
        action="store_true",
        help="Keep non-repetitive, non-padded finish_reason='length' traces even if thinking did not close (for long-context repo traces).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic generation seed.")
    parser.add_argument("--model-id", type=str, default="thinkingmachines/Inkling-2-Mini", help="Target HF model ID.")
    parser.add_argument("--stage0-report", type=Path, default=None, help="Path to stage0_report.json.")
    parser.add_argument("--pilot", action="store_true", help="Run Gate G3.1 / Gate 0.5 stratified diagnostic pilot.")
    parser.add_argument(
        "--traces-subdir",
        type=str,
        default=None,
        help="Optional traces subdir name under drive-root/local-work (default: traces_pilot if --pilot else traces).",
    )
    parser.add_argument(
        "--diagnostics-path",
        type=Path,
        default=None,
        help="Optional explicit path for writing diagnostics JSON (defaults to <drive-root>/audits/stage3_*_diagnostics.json).",
    )
    parser.add_argument("--max-hours", type=float, default=20.0, help="SoftStopWatchdog limit in hours.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_arch_caches(LOCAL_WORK)

    if args.prompts_path is not None:
        prompts_path = args.prompts_path
    else:
        mix_path = args.drive_root / "data" / "coding_prompts_90_10.jsonl"
        prompts_path = mix_path if mix_path.exists() else (args.drive_root / "data" / "coding_prompts_100k.jsonl")

    stage0_report_path = args.stage0_report or (args.drive_root / "audits" / "stage0_report.json")
    traces_subdir = args.traces_subdir or ("traces_pilot" if args.pilot else "traces")
    drive_traces_dir = args.drive_root / traces_subdir
    local_traces_dir = LOCAL_WORK / traces_subdir
    heartbeat_path = LOCAL_LOGS / "stage3_heartbeat.json"

    s0_meta = _load_stage0_token_metadata(stage0_report_path)
    watchdog = SoftStopWatchdog(max_hours=args.max_hours)
    preemption = SpotPreemptionMonitor().install()

    # Auto-resume from verified shards in Drive
    completed_shards, processed_ids, next_shard_idx = find_completed_shards(drive_traces_dir)
    all_prompts = _load_prompts(prompts_path, max_prompts=args.max_prompts, pilot=args.pilot)
    if args.start_index > 0:
        all_prompts = all_prompts[args.start_index :]
    pending_prompts = [p for p in all_prompts if p["id"] not in processed_ids]

    print(
        f"[generate_traces] Loaded {len(all_prompts)} prompts from {prompts_path}; "
        f"resuming past {len(processed_ids)} already in {len(completed_shards)} shards; "
        f"{len(pending_prompts)} pending (use_dspark={args.use_dspark}, max_tokens={args.max_tokens}, "
        f"max_model_len={args.max_model_len}, max_num_seqs={args.max_num_seqs}, "
        f"max_num_batched_tokens={args.max_num_batched_tokens}).",
        flush=True,
    )

    if not pending_prompts:
        print("[generate_traces] All requested prompts already generated.", flush=True)
        return 0

    from vllm import SamplingParams

    llm_kwargs = build_vllm_engine_kwargs(args)
    llm = _init_vllm_llm(llm_kwargs, args.cudagraph_mode)
    tokenizer = llm.get_tokenizer()

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        skip_special_tokens=False,
        detokenize=True,
        seed=args.seed,
    )

    shard_buffer: list[dict[str, Any]] = []
    shard_prompt_count = 0
    total_done_prompts = len(processed_ids)
    total_target = len(all_prompts)
    all_diagnostics: list[dict[str, Any]] = []
    drop_reasons: Counter[str] = Counter()
    total_gen_tokens = 0
    t_start = time.monotonic()
    last_sync_utc: str | None = None
    stopped_early = False

    def _persist_resume_state(stopped_flag: bool) -> None:
        state = {
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "stopped_by_watchdog": stopped_flag,
            "next_shard_idx": next_shard_idx,
            "prompts_done": total_done_prompts,
            "prompts_target": total_target,
            "reasoning_effort": args.reasoning_effort,
            "use_dspark": bool(args.use_dspark),
            "last_drive_sync_utc": last_sync_utc,
        }
        local_resume = local_traces_dir / "RESUME_STATE.json"
        local_resume.parent.mkdir(parents=True, exist_ok=True)
        local_resume.write_text(json.dumps(state, indent=2), encoding="utf-8")
        atomic_sync_file_to_drive(local_resume, drive_traces_dir / "RESUME_STATE.json")

    def _flush_buffer_now(tag: str) -> None:
        nonlocal next_shard_idx, last_sync_utc, shard_prompt_count
        if not shard_buffer:
            shard_prompt_count = 0
            return
        _flush_parquet_shard(shard_buffer, next_shard_idx, local_traces_dir, drive_traces_dir)
        last_sync_utc = datetime.now(timezone.utc).isoformat()
        print(
            f"[generate_traces] Synced shard_{next_shard_idx:04d}.parquet "
            f"({len(shard_buffer)} rows, {tag}) -> {drive_traces_dir}",
            flush=True,
        )
        next_shard_idx += 1
        shard_buffer.clear()
        shard_prompt_count = 0
        _persist_resume_state(stopped_flag=stopped_early)

    def _emit_heartbeat(status: str = "running") -> None:
        elapsed_s = max(1e-6, time.monotonic() - t_start)
        tok_s = total_gen_tokens / elapsed_s
        prog = min(100.0, 100.0 * total_done_prompts / max(1, total_target))
        write_heartbeat(
            heartbeat_path,
            {
                "pid": os.getpid(),
                "status": status,
                "progress_pct": round(prog, 2),
                "step_or_shard": f"shard_{max(0, next_shard_idx - (0 if status == 'running' else 1)):04d}",
                "prompts_done": total_done_prompts,
                "prompts_target": total_target,
                "tok_per_sec": round(tok_s, 1),
                "use_dspark": bool(args.use_dspark),
                "elapsed_h": round(watchdog.elapsed_hours(), 3),
                "last_drive_sync_utc": last_sync_utc,
            },
        )

    def _build_trace_row(
        rec: dict[str, Any],
        turn_idx: int,
        num_turns: int,
        p_ids: list[int],
        c_ids: list[int],
        c_text: str,
        finish_reason: str,
        diag: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "prompt_id": rec["id"],
            "source": rec.get("source", "unknown"),
            "lang": rec.get("lang", "mixed"),
            "turn_idx": turn_idx,
            "num_turns": num_turns,
            "finish_reason": finish_reason,
            "reached_content_text": bool(diag["reached_content_text"]),
            "prompt_token_ids": p_ids,
            "completion_token_ids": c_ids,
            "completion_text": c_text,
        }

    def _run_continuous_streaming(prompts_to_run: list[dict[str, Any]]) -> None:
        nonlocal total_gen_tokens, total_done_prompts, shard_prompt_count, stopped_early

        engine = getattr(llm, "llm_engine", None)
        if engine is None or not (hasattr(engine, "add_request") and hasattr(engine, "step")):
            raise _EngineAPIUnsupported("llm.llm_engine does not expose add_request/step")

        pending_queue: deque[dict[str, Any]] = deque(prompts_to_run)
        in_flight: dict[str, dict[str, Any]] = {}
        req_counter = 0
        use_tokens_prompt = False
        any_request_enqueued = False
        max_in_flight = max(1, int(args.max_num_seqs))

        def _enqueue_turn(state: dict[str, Any], p_ids: list[int]) -> None:
            nonlocal req_counter, use_tokens_prompt, any_request_enqueued
            req_id = f"req_{req_counter}"
            req_counter += 1
            use_tokens_prompt = _engine_add_request(
                engine, req_id, p_ids, sampling_params, use_tokens_prompt
            )
            any_request_enqueued = True
            in_flight[req_id] = state

        def _refill_pool() -> None:
            nonlocal total_done_prompts, shard_prompt_count
            while len(in_flight) < max_in_flight and pending_queue:
                if watchdog.should_stop() or preemption.preempted:
                    return
                rec = pending_queue.popleft()
                user_turns = rec.get("messages", [])[:MAX_MULTITURN_TURNS]
                if not user_turns:
                    drop_reasons["empty_messages"] += 1
                    total_done_prompts += 1
                    shard_prompt_count += 1
                    continue
                p_ids = _render_chat_prompt_ids(tokenizer, [user_turns[0]], args.reasoning_effort)
                if len(p_ids) >= args.max_model_len - 16:
                    drop_reasons["prompt_exceeds_max_model_len"] += 1
                    total_done_prompts += 1
                    shard_prompt_count += 1
                    continue
                state = {
                    "rec": rec,
                    "user_turns": user_turns,
                    "turn_idx": 0,
                    "history": [],
                    "completed_rows": [],
                }
                _enqueue_turn(state, p_ids)

        print(
            f"[generate_traces] Starting continuous streaming loop (max_in_flight={max_in_flight}, "
            f"shard_size={args.shard_size}).",
            flush=True,
        )

        while pending_queue or in_flight:
            if watchdog.should_stop() or preemption.preempted:
                reason_str = (
                    f"SIGTERM({preemption.received_signal})"
                    if preemption.preempted
                    else f"SoftStopWatchdog({watchdog.elapsed_hours():.2f}h)"
                )
                print(
                    f"[generate_traces] Stop triggered by {reason_str}; flushing completed rows & exiting cleanly.",
                    flush=True,
                )
                stopped_early = True
                # Best-effort abort of unfinished requests in engine
                abort_fn = getattr(engine, "abort_request", None)
                if callable(abort_fn) and in_flight:
                    try:
                        abort_fn(list(in_flight.keys()))
                    except Exception:
                        for rid in list(in_flight.keys()):
                            try:
                                abort_fn(rid)
                            except Exception:
                                pass
                _flush_buffer_now("preempt_or_watchdog")
                break

            _refill_pool()
            if not in_flight:
                if shard_prompt_count >= args.shard_size:
                    _flush_buffer_now("streaming_shard")
                    _emit_heartbeat("running")
                continue

            try:
                step_outputs = engine.step()
            except (TypeError, AttributeError) as exc:
                if not any_request_enqueued or total_gen_tokens == 0:
                    abort_fn = getattr(engine, "abort_request", None)
                    if callable(abort_fn) and in_flight:
                        for rid in list(in_flight.keys()):
                            try:
                                abort_fn(rid)
                            except Exception:
                                pass
                    in_flight.clear()
                    raise _EngineAPIUnsupported(f"llm_engine.step() failed: {exc}") from exc
                raise

            for req_out in step_outputs:
                if not getattr(req_out, "finished", True):
                    continue
                req_id = str(getattr(req_out, "request_id", ""))
                state = in_flight.pop(req_id, None)
                if state is None:
                    continue

                rec = state["rec"]
                out = req_out.outputs[0]
                p_ids = list(req_out.prompt_token_ids)
                c_ids = list(out.token_ids)
                c_text = out.text
                finish_reason = str(out.finish_reason or "unknown")
                total_gen_tokens += len(c_ids)

                ok, reason, diag = check_trace_quality(
                    c_ids,
                    c_text,
                    finish_reason,
                    content_thinking_id=s0_meta["content_thinking_id"],
                    content_text_id=s0_meta["content_text_id"],
                    allow_unclosed_thinking=args.allow_unclosed_thinking,
                )
                diag["source"] = rec.get("source", "unknown")
                all_diagnostics.append(diag)

                turn_idx = state["turn_idx"]
                num_turns = len(state["user_turns"])

                if not ok:
                    drop_reasons[reason or "unknown"] += 1
                    if reason == "padded_token_id_ge_200058":
                        print(
                            f"[generate_traces] HARD ALERT: padded token >= {UNPADDED_VOCAB_SIZE} on {rec['id']}!",
                            flush=True,
                        )
                    # Commit any earlier valid turns of this multi-turn dialogue, then mark prompt done
                    if state["completed_rows"]:
                        shard_buffer.extend(state["completed_rows"])
                    total_done_prompts += 1
                    shard_prompt_count += 1
                    continue

                row = _build_trace_row(rec, turn_idx, num_turns, p_ids, c_ids, c_text, finish_reason, diag)
                state["completed_rows"].append(row)

                # Immediately re-enqueue multi-turn follow-up turn t+1 as soon as turn t finishes
                if (
                    turn_idx + 1 < num_turns
                    and not (watchdog.should_stop() or preemption.preempted)
                ):
                    assistant_hist = _extract_assistant_content_for_history(
                        c_text,
                        strips_prior_thinking=s0_meta["strips_prior_thinking_in_multiturn"],
                    )
                    state["history"] = state["history"] + [
                        state["user_turns"][turn_idx],
                        {"role": "assistant", "content": assistant_hist},
                    ]
                    state["turn_idx"] = turn_idx + 1
                    next_msgs = state["history"] + [state["user_turns"][state["turn_idx"]]]
                    next_p_ids = _render_chat_prompt_ids(tokenizer, next_msgs, args.reasoning_effort)
                    if len(next_p_ids) < args.max_model_len - 16:
                        _enqueue_turn(state, next_p_ids)
                        continue
                    drop_reasons["multiturn_exceeds_max_model_len"] += 1

                # Prompt completed all turns: atomically commit its rows to shard_buffer
                shard_buffer.extend(state["completed_rows"])
                total_done_prompts += 1
                shard_prompt_count += 1

            # Flush atomically every args.shard_size (256) completed prompts
            if shard_prompt_count >= args.shard_size:
                _flush_buffer_now("streaming_shard")
                _emit_heartbeat("running")

    def _run_wave_batched_fallback(prompts_to_run: list[dict[str, Any]]) -> None:
        nonlocal total_gen_tokens, total_done_prompts, shard_prompt_count, stopped_early

        chunk_size = max(1, int(args.shard_size))
        idx = 0
        print(
            f"[generate_traces] Running wave-batched llm.generate() fallback (chunk_size={chunk_size}).",
            flush=True,
        )
        while idx < len(prompts_to_run):
            if watchdog.should_stop() or preemption.preempted:
                reason_str = (
                    f"SIGTERM({preemption.received_signal})"
                    if preemption.preempted
                    else f"SoftStopWatchdog({watchdog.elapsed_hours():.2f}h)"
                )
                print(f"[generate_traces] Stop triggered by {reason_str}; flushing & exiting cleanly.", flush=True)
                stopped_early = True
                break

            batch = prompts_to_run[idx : idx + chunk_size]
            idx += len(batch)

            single_turn = [p for p in batch if len(p.get("messages", [])) <= 1]
            multi_turn = [p for p in batch if len(p.get("messages", [])) > 1]

            if single_turn:
                prompt_inputs = []
                valid_st: list[dict[str, Any]] = []
                for rec in single_turn:
                    p_ids = _render_chat_prompt_ids(tokenizer, rec["messages"][:1], args.reasoning_effort)
                    if len(p_ids) >= args.max_model_len - 16:
                        drop_reasons["prompt_exceeds_max_model_len"] += 1
                        continue
                    prompt_inputs.append({"prompt_token_ids": p_ids})
                    valid_st.append(rec)

                if prompt_inputs:
                    outputs = llm.generate(prompt_inputs, sampling_params, use_tqdm=False)
                    for rec, req_out in zip(valid_st, outputs):
                        out = req_out.outputs[0]
                        p_ids = list(req_out.prompt_token_ids)
                        c_ids = list(out.token_ids)
                        c_text = out.text
                        finish_reason = str(out.finish_reason or "unknown")
                        total_gen_tokens += len(c_ids)

                        ok, reason, diag = check_trace_quality(
                            c_ids,
                            c_text,
                            finish_reason,
                            content_thinking_id=s0_meta["content_thinking_id"],
                            content_text_id=s0_meta["content_text_id"],
                            allow_unclosed_thinking=args.allow_unclosed_thinking,
                        )
                        diag["source"] = rec.get("source", "unknown")
                        all_diagnostics.append(diag)
                        if not ok:
                            drop_reasons[reason or "unknown"] += 1
                            if reason == "padded_token_id_ge_200058":
                                print(
                                    f"[generate_traces] HARD ALERT: padded token >= {UNPADDED_VOCAB_SIZE} on {rec['id']}!",
                                    flush=True,
                                )
                            continue

                        shard_buffer.append(
                            _build_trace_row(rec, 0, 1, p_ids, c_ids, c_text, finish_reason, diag)
                        )

                total_done_prompts += len(single_turn)
                shard_prompt_count += len(single_turn)
                _flush_buffer_now("single_turn")

            if watchdog.should_stop() or preemption.preempted:
                stopped_early = True
                break

            if multi_turn:
                active: list[dict[str, Any]] = [
                    {
                        "rec": rec,
                        "user_turns": rec["messages"][:MAX_MULTITURN_TURNS],
                        "history": [],
                    }
                    for rec in multi_turn
                ]
                max_t = max(len(a["user_turns"]) for a in active)
                for turn_idx in range(max_t):
                    if watchdog.should_stop() or preemption.preempted:
                        stopped_early = True
                        break
                    turn_active = [a for a in active if turn_idx < len(a["user_turns"])]
                    if not turn_active:
                        break
                    turn_inputs = []
                    valid_turn: list[dict[str, Any]] = []
                    for state in turn_active:
                        msgs = state["history"] + [state["user_turns"][turn_idx]]
                        p_ids = _render_chat_prompt_ids(tokenizer, msgs, args.reasoning_effort)
                        if len(p_ids) >= args.max_model_len - 16:
                            drop_reasons["multiturn_exceeds_max_model_len"] += 1
                            continue
                        turn_inputs.append({"prompt_token_ids": p_ids})
                        valid_turn.append(state)

                    if not turn_inputs:
                        break

                    outputs = llm.generate(turn_inputs, sampling_params, use_tqdm=False)
                    next_active: list[dict[str, Any]] = []
                    for state, req_out in zip(valid_turn, outputs):
                        rec = state["rec"]
                        out = req_out.outputs[0]
                        p_ids = list(req_out.prompt_token_ids)
                        c_ids = list(out.token_ids)
                        c_text = out.text
                        finish_reason = str(out.finish_reason or "unknown")
                        total_gen_tokens += len(c_ids)

                        ok, reason, diag = check_trace_quality(
                            c_ids,
                            c_text,
                            finish_reason,
                            content_thinking_id=s0_meta["content_thinking_id"],
                            content_text_id=s0_meta["content_text_id"],
                            allow_unclosed_thinking=args.allow_unclosed_thinking,
                        )
                        diag["source"] = rec.get("source", "unknown")
                        all_diagnostics.append(diag)
                        if not ok:
                            drop_reasons[reason or "unknown"] += 1
                            continue

                        shard_buffer.append(
                            _build_trace_row(
                                rec,
                                turn_idx,
                                len(state["user_turns"]),
                                p_ids,
                                c_ids,
                                c_text,
                                finish_reason,
                                diag,
                            )
                        )
                        assistant_hist = _extract_assistant_content_for_history(
                            c_text,
                            strips_prior_thinking=s0_meta["strips_prior_thinking_in_multiturn"],
                        )
                        state["history"] = state["history"] + [
                            state["user_turns"][turn_idx],
                            {"role": "assistant", "content": assistant_hist},
                        ]
                        next_active.append(state)
                    active = next_active

                total_done_prompts += len(multi_turn)
                shard_prompt_count += len(multi_turn)
                _flush_buffer_now("multi_turn")

            _emit_heartbeat("running")

    try:
        try:
            _run_continuous_streaming(pending_prompts)
        except _EngineAPIUnsupported as exc:
            print(
                f"[generate_traces] Warning: continuous streaming unavailable ({exc}); "
                "falling back to wave-batched llm.generate().",
                flush=True,
            )
            _run_wave_batched_fallback(pending_prompts)
    finally:
        preemption.uninstall()

    # Flush any remaining buffered rows & final RESUME_STATE.json
    _flush_buffer_now("final")
    _persist_resume_state(stopped_flag=stopped_early)

    elapsed_s = max(1e-6, time.monotonic() - t_start)

    # Emit diagnostics JSON (mandatory for Gate G3.1 / Gate 0.5 --pilot and speed A/B)
    diagnostics = summarize_pilot_diagnostics(
        all_diagnostics,
        drop_reasons,
        args.reasoning_effort,
        elapsed_s=elapsed_s,
        total_gen_tokens=total_gen_tokens,
        use_dspark=args.use_dspark,
    )
    diag_filename = "stage3_pilot_diagnostics.json" if args.pilot else "stage3_trace_diagnostics.json"
    local_traces_dir.mkdir(parents=True, exist_ok=True)
    local_diag = local_traces_dir / diag_filename
    local_diag.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    target_diag_path = args.diagnostics_path or (args.drive_root / "audits" / diag_filename)
    atomic_sync_file_to_drive(local_diag, target_diag_path)

    _emit_heartbeat("soft_stopped" if stopped_early else "completed")

    print(
        f"[generate_traces] Finished. pilot={args.pilot} use_dspark={args.use_dspark} "
        f"passed={diagnostics.get('passed')} eos_rate={diagnostics.get('eos_rate')} "
        f"think_to_text={diagnostics.get('thinking_to_text_transition_rate')} "
        f"unclosed_drop={diagnostics.get('unclosed_thinking_drop_rate')} "
        f"net_tok_s={diagnostics.get('net_tok_per_sec')}",
        flush=True,
    )
    if args.pilot:
        return 0 if diagnostics.get("passed", False) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
