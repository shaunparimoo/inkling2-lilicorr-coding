#!/usr/bin/env python3
"""Stage 3 Pure-AR on-policy trace generation with resumable Parquet+zstd shards.

Uses offline `vllm.LLM` (NO DSpark — locked to G4 serving SKU), disables the
vision tower (`limit_mm_per_prompt={"image": 0}`), preserves raw `prompt_token_ids`
and `completion_token_ids` (never stripping `<|content_thinking|>` / `<|content_text|>`),
handles multi-turn dialogues turn-by-turn conditioned on on-policy assistant turns,
flushes Parquet+zstd shards every 2,500 prompts via atomic Drive sync, auto-resumes
from verified shards, writes atomic heartbeats every 250 prompts, and enforces a
20.0h SoftStopWatchdog.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zlib
from collections import Counter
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
SHARD_PATTERN = re.compile(r"^shard_(\d{4})\.parquet$")


# ---------------------------------------------------------------------------
# Pure Quality, Diagnostic & Resume Helpers (importable by unit tests)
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
) -> tuple[bool, str | None, dict[str, Any]]:
    """Apply Stage 3 quantitative quality filters and compute per-trace diagnostics."""
    max_tid = max(completion_token_ids) if completion_token_ids else -1
    has_padded_token = max_tid >= UNPADDED_VOCAB_SIZE

    has_thinking = (
        (content_thinking_id in completion_token_ids)
        if content_thinking_id is not None
        else ("<|content_thinking|>" in completion_text)
    )
    has_content_text = (
        (content_text_id in completion_token_ids)
        if content_text_id is not None
        else ("<|content_text|>" in completion_text)
    )

    # Extract post-<|content_text|> text to check for empty final answers
    post_text = completion_text
    if "<|content_text|>" in completion_text:
        post_text = completion_text.split("<|content_text|>", 1)[1]
    post_text_clean = post_text.replace("<|end_message|>", "").strip()

    diag = {
        "max_token_id": max_tid,
        "has_padded_token": has_padded_token,
        "has_thinking": has_thinking,
        "has_content_text": has_content_text,
        "thinking_to_text_transition": bool(has_thinking and has_content_text),
        "finish_reason": finish_reason,
    }

    if has_padded_token:
        return False, "padded_token_id_ge_200058", diag
    if len(completion_token_ids) < 4:
        return False, "too_short_lt_4", diag
    if finish_reason == "stop" and has_content_text and not post_text_clean:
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
) -> dict[str, Any]:
    """Compute Gate G3.1 anti-bias diagnostics and reasoning_effort recommendation."""
    total = len(all_diagnostics)
    if total == 0:
        return {"gate": "G3.1", "total": 0, "passed": False}

    eos_count = sum(1 for d in all_diagnostics if d["finish_reason"] == "stop")
    trunc_count = sum(1 for d in all_diagnostics if d["finish_reason"] == "length")
    ocr2_rows = [d for d in all_diagnostics if d.get("source") == "opencodereasoning2"]
    ocr2_eos = sum(1 for d in ocr2_rows if d["finish_reason"] == "stop")
    trans_count = sum(1 for d in all_diagnostics if d.get("thinking_to_text_transition"))
    padded_hits = sum(1 for d in all_diagnostics if d.get("has_padded_token"))
    dropped_total = sum(drop_reasons.values())

    eos_rate = eos_count / total
    trunc_rate = trunc_count / total
    ocr2_eos_rate = (ocr2_eos / len(ocr2_rows)) if ocr2_rows else 1.0
    transition_rate = trans_count / total
    drop_rate = dropped_total / total

    passed = (
        eos_rate >= 0.85
        and ocr2_eos_rate >= 0.75
        and trunc_rate <= 0.15
        and transition_rate >= 0.85
        and drop_rate < 0.03
        and padded_hits == 0
    )

    recommendation = (
        "SWITCH_TO_REASONING_EFFORT_MEDIUM"
        if trunc_rate > 0.15 and reasoning_effort == "high"
        else ("PROCEED_STAGE_3" if passed else "INVESTIGATE_QUALITY_FILTER")
    )

    return {
        "gate": "G3.1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "reasoning_effort": reasoning_effort,
        "total_turns_evaluated": total,
        "eos_rate": round(eos_rate, 4),
        "truncation_rate": round(trunc_rate, 4),
        "ocr2_eos_rate": round(ocr2_eos_rate, 4),
        "thinking_to_text_transition_rate": round(transition_rate, 4),
        "degenerate_drop_rate": round(drop_rate, 4),
        "padded_token_hits": padded_hits,
        "drop_reasons": dict(drop_reasons),
        "recommendation": recommendation,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Trace Generation Engine (Pure-AR Offline vLLM)
# ---------------------------------------------------------------------------


def _load_stage0_token_metadata(stage0_report_path: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "content_thinking_id": None,
        "content_text_id": None,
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
        meta["content_text_id"] = sids.get("<|content_text|>")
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
        # Stratified 200-prompt pilot across sources
        by_src: dict[str, list[dict[str, Any]]] = {}
        for r in records:
            by_src.setdefault(r.get("source", "unknown"), []).append(r)
        pilot_target = min(200, max_prompts)
        per_src = max(1, pilot_target // max(1, len(by_src)))
        selected: list[dict[str, Any]] = []
        for src in sorted(by_src.keys()):
            selected.extend(by_src[src][:per_src])
        return selected[:pilot_target]

    return records[:max_prompts]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3 Pure-AR offline vLLM trace generation.")
    parser.add_argument("--drive-root", type=Path, default=DRIVE_ROOT, help="Persistent Drive root.")
    parser.add_argument("--prompts-path", type=Path, default=None, help="Path to coding_prompts_100k.jsonl.")
    parser.add_argument("--max-prompts", type=int, default=25_000, help="Total prompts to process.")
    parser.add_argument("--shard-size", type=int, default=256, help="Prompts per Parquet+zstd shard (spot-friendly).")
    parser.add_argument("--max-tokens", type=int, default=6144, help="Max new tokens per assistant turn.")
    parser.add_argument("--max-model-len", type=int, default=8192, help="vLLM max_model_len.")
    parser.add_argument("--max-num-seqs", type=int, default=256, help="vLLM Pure-AR max concurrent sequences.")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90, help="vLLM GPU memory util.")
    parser.add_argument(
        "--cudagraph-mode",
        type=str,
        default="FULL_AND_PIECEWISE",
        help="vLLM V1 cudagraph_mode (FULL_AND_PIECEWISE or PIECEWISE).",
    )
    parser.add_argument("--reasoning-effort", type=str, default="high", help="Locked Inkling reasoning_effort.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic generation seed.")
    parser.add_argument("--model-id", type=str, default="thinkingmachines/Inkling-2-Mini", help="Target HF model ID.")
    parser.add_argument("--stage0-report", type=Path, default=None, help="Path to stage0_report.json.")
    parser.add_argument("--pilot", action="store_true", help="Run 200-prompt Gate G3.1 stratified pilot.")
    parser.add_argument("--max-hours", type=float, default=20.0, help="SoftStopWatchdog limit in hours.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_arch_caches(LOCAL_WORK)

    prompts_path = args.prompts_path or (args.drive_root / "data" / "coding_prompts_100k.jsonl")
    stage0_report_path = args.stage0_report or (args.drive_root / "audits" / "stage0_report.json")
    drive_traces_dir = args.drive_root / ("traces_pilot" if args.pilot else "traces")
    local_traces_dir = LOCAL_WORK / ("traces_pilot" if args.pilot else "traces")
    heartbeat_path = LOCAL_LOGS / "stage3_heartbeat.json"

    s0_meta = _load_stage0_token_metadata(stage0_report_path)
    watchdog = SoftStopWatchdog(max_hours=args.max_hours)
    preemption = SpotPreemptionMonitor().install()

    # Auto-resume from verified shards in Drive
    completed_shards, processed_ids, next_shard_idx = find_completed_shards(drive_traces_dir)
    all_prompts = _load_prompts(prompts_path, max_prompts=args.max_prompts, pilot=args.pilot)
    pending_prompts = [p for p in all_prompts if p["id"] not in processed_ids]

    print(
        f"[generate_traces] Loaded {len(all_prompts)} prompts; "
        f"resuming past {len(processed_ids)} already in {len(completed_shards)} shards; "
        f"{len(pending_prompts)} pending.",
        flush=True,
    )

    if not pending_prompts:
        print("[generate_traces] All requested prompts already generated.", flush=True)
        return 0

    from vllm import LLM, SamplingParams

    # Pure AR offline vLLM (NO speculative_config / NO DSpark; vision tower disabled)
    llm_kwargs: dict[str, Any] = {
        "model": args.model_id,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enable_prefix_caching": True,
        "limit_mm_per_prompt": {"image": 0},
        "trust_remote_code": True,
        "seed": args.seed,
        "compilation_config": {"cudagraph_mode": args.cudagraph_mode},
    }
    try:
        llm = LLM(**llm_kwargs)
    except (TypeError, ValueError) as exc:
        print(
            f"[generate_traces] Warning: compilation_config={args.cudagraph_mode} rejected ({exc}); "
            "falling back to default vLLM compilation_config.",
            flush=True,
        )
        llm_kwargs.pop("compilation_config", None)
        llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()

    sampling_params = SamplingParams(
        temperature=args.temperature,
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

    # Keep each vLLM batch <= shard_size (default 256 == max_num_seqs) and flush atomically
    # after single_turn and again after multi_turn so spot preemption loses at most ~1-2 min.
    chunk_size = max(1, min(args.max_num_seqs, args.shard_size)) if args.shard_size < args.max_num_seqs else args.shard_size
    idx = 0
    stopped_early = False

    def _persist_resume_state(stopped_flag: bool) -> None:
        state = {
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "stopped_by_watchdog": stopped_flag,
            "next_shard_idx": next_shard_idx,
            "prompts_done": total_done_prompts,
            "prompts_target": total_target,
            "reasoning_effort": args.reasoning_effort,
            "last_drive_sync_utc": last_sync_utc,
        }
        local_resume = local_traces_dir / "RESUME_STATE.json"
        local_resume.parent.mkdir(parents=True, exist_ok=True)
        local_resume.write_text(json.dumps(state, indent=2), encoding="utf-8")
        atomic_sync_file_to_drive(local_resume, drive_traces_dir / "RESUME_STATE.json")

    def _flush_buffer_now(tag: str) -> None:
        nonlocal next_shard_idx, last_sync_utc, shard_prompt_count
        if not shard_buffer:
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

    try:
      while idx < len(pending_prompts):
        if watchdog.should_stop() or preemption.preempted:
            reason_str = f"SIGTERM({preemption.received_signal})" if preemption.preempted else f"SoftStopWatchdog({watchdog.elapsed_hours():.2f}h)"
            print(f"[generate_traces] Stop triggered by {reason_str}; flushing & exiting cleanly.", flush=True)
            stopped_early = True
            break

        batch = pending_prompts[idx : idx + chunk_size]
        idx += len(batch)

        # Separate single-turn (batched in one pass) vs multi-turn (turn-by-turn on-policy)
        single_turn = [p for p in batch if len(p.get("messages", [])) <= 1]
        multi_turn = [p for p in batch if len(p.get("messages", [])) > 1]

        # --- Single-turn batch ---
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
                    )
                    diag["source"] = rec.get("source", "unknown")
                    all_diagnostics.append(diag)
                    if not ok:
                        drop_reasons[reason or "unknown"] += 1
                        if reason == "padded_token_id_ge_200058":
                            print(f"[generate_traces] HARD ALERT: padded token >= {UNPADDED_VOCAB_SIZE} on {rec['id']}!", flush=True)
                        continue

                    shard_buffer.append(
                        {
                            "prompt_id": rec["id"],
                            "source": rec.get("source", "unknown"),
                            "lang": rec.get("lang", "mixed"),
                            "turn_idx": 0,
                            "num_turns": 1,
                            "finish_reason": finish_reason,
                            "prompt_token_ids": p_ids,
                            "completion_token_ids": c_ids,
                            "completion_text": c_text,
                        }
                    )

            total_done_prompts += len(single_turn)
            shard_prompt_count += len(single_turn)
            # Flush immediately after single-turn sub-batch (atomic Parquet + RESUME_STATE.json)
            _flush_buffer_now("single_turn")

        if watchdog.should_stop() or preemption.preempted:
            reason_str = f"SIGTERM({preemption.received_signal})" if preemption.preempted else f"SoftStopWatchdog({watchdog.elapsed_hours():.2f}h)"
            print(f"[generate_traces] Stop triggered after single_turn by {reason_str}; exiting cleanly.", flush=True)
            stopped_early = True
            break

        # --- Multi-turn batch (turn-by-turn conditioned on on-policy prior assistant turns) ---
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
                    )
                    diag["source"] = rec.get("source", "unknown")
                    all_diagnostics.append(diag)
                    if not ok:
                        drop_reasons[reason or "unknown"] += 1
                        continue

                    shard_buffer.append(
                        {
                            "prompt_id": rec["id"],
                            "source": rec.get("source", "unknown"),
                            "lang": rec.get("lang", "mixed"),
                            "turn_idx": turn_idx,
                            "num_turns": len(state["user_turns"]),
                            "finish_reason": finish_reason,
                            "prompt_token_ids": p_ids,
                            "completion_token_ids": c_ids,
                            "completion_text": c_text,
                        }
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
            # Flush immediately after multi-turn sub-batch (atomic Parquet + RESUME_STATE.json)
            _flush_buffer_now("multi_turn")

        # Atomic heartbeat per shard chunk
        elapsed_s = max(1e-6, time.monotonic() - t_start)
        tok_s = total_gen_tokens / elapsed_s
        prog = min(100.0, 100.0 * total_done_prompts / max(1, total_target))
        write_heartbeat(
            heartbeat_path,
            {
                "pid": os.getpid(),
                "status": "running",
                "progress_pct": round(prog, 2),
                "step_or_shard": f"shard_{next_shard_idx:04d}",
                "prompts_done": total_done_prompts,
                "prompts_target": total_target,
                "tok_per_sec": round(tok_s, 1),
                "elapsed_h": round(watchdog.elapsed_hours(), 3),
                "last_drive_sync_utc": last_sync_utc,
            },
        )
    finally:
        preemption.uninstall()

    # Flush any remaining buffered rows & final RESUME_STATE.json
    _flush_buffer_now("final")
    _persist_resume_state(stopped_flag=stopped_early)

    # Emit diagnostics JSON (mandatory for Gate G3.1 --pilot)
    diagnostics = summarize_pilot_diagnostics(all_diagnostics, drop_reasons, args.reasoning_effort)
    diag_filename = "stage3_pilot_diagnostics.json" if args.pilot else "stage3_trace_diagnostics.json"
    local_diag = local_traces_dir / diag_filename
    local_diag.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    atomic_sync_file_to_drive(local_diag, args.drive_root / "audits" / diag_filename)

    write_heartbeat(
        heartbeat_path,
        {
            "pid": os.getpid(),
            "status": "soft_stopped" if stopped_early else "completed",
            "progress_pct": round(100.0 * total_done_prompts / max(1, total_target), 2),
            "step_or_shard": f"shard_{next_shard_idx - 1:04d}",
            "prompts_done": total_done_prompts,
            "prompts_target": total_target,
            "elapsed_h": round(watchdog.elapsed_hours(), 3),
            "last_drive_sync_utc": last_sync_utc,
        },
    )

    print(
        f"[generate_traces] Finished. pilot={args.pilot} passed={diagnostics.get('passed')} "
        f"eos_rate={diagnostics.get('eos_rate')} trunc_rate={diagnostics.get('truncation_rate')}",
        flush=True,
    )
    if args.pilot:
        return 0 if diagnostics.get("passed", False) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
