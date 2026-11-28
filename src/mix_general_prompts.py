#!/usr/bin/env python3
"""Stage 1b fast 90/10 coding + general (chat/math) stratified prompt mixer.

Reads existing curated coding prompts (`/mnt/exp/data/coding_prompts_100k.jsonl`, ~71,024 rows),
streams ~7,892 clean `chat` + `math` prompts (50/50 split) from
`nvidia/Nemotron-Post-Training-Dataset-v2` via `datasets` streaming + `HF_TOKEN`,
runs EvalPlus (HumanEval+, MBPP+) / LiveCodeBench release_v6 / heldout-multiturn decontamination
and exact + MinHash deduplication against existing coding prompts, and writes a
**stratified, deterministically shuffled 90% coding / 10% general (5% chat + 5% math)** JSONL at
`/mnt/exp/data/coding_prompts_90_10.jsonl` so ANY prefix slice (`[:200]`, `[:500]`, `[:5000]`,
`[:25000]`) preserves the exact 90/10 domain mix, plus audit JSON at
`/mnt/exp/audits/stage1_90_10_mix_audit.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.colab_ops import (
    DRIVE_ROOT,
    LOCAL_WORK,
    atomic_sync_file_to_drive,
    load_hf_token,
)
from src.curate_prompts import (
    _assert_zero_assistant_or_system,
    _extract_user_only_messages,
    _load_eval_contamination_corpus,
    _record_user_text,
    _sha256_text,
    _write_jsonl,
    build_contamination_index,
    check_contaminated,
    deduplicate_records,
    normalize_prompt,
)

GENERAL_SOURCES = frozenset({"nemotron_v2_chat", "nemotron_v2_math"})


# ---------------------------------------------------------------------------
# Pure, Unit-Testable Mixing, Filtering & Prefix-Verification Helpers
# ---------------------------------------------------------------------------


def is_general_record(rec: dict[str, Any]) -> bool:
    """Return True if a record belongs to the 10% general (chat/math) mix."""
    src = str(rec.get("source", "")).lower()
    return src in GENERAL_SOURCES or src.startswith("nemotron_v2_chat") or src.startswith("nemotron_v2_math")


def build_coding_exact_hashes(coding_records: Iterable[dict[str, Any]]) -> set[str]:
    """Compute normalized exact SHA-256 hashes (turn-1 and full user text) for existing coding prompts."""
    hashes: set[str] = set()
    for rec in coding_records:
        t1, full = _record_user_text(rec)
        nt1 = normalize_prompt(t1)
        nfull = normalize_prompt(full)
        if nt1:
            hashes.add(_sha256_text(nt1))
        if nfull:
            hashes.add(_sha256_text(nfull))
    return hashes


def filter_general_candidates(
    candidates: list[dict[str, Any]],
    coding_exact_hashes: set[str],
    eval_index: dict[str, Any],
    heldout_index: dict[str, Any] | None,
    target_count: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deduplicate (internal + against coding_exact_hashes) and decontaminate general candidates."""
    stats: dict[str, int] = defaultdict(int)
    # 1. Pre-filter exact overlaps with existing coding prompts
    non_coding_dup: list[dict[str, Any]] = []
    for rec in candidates:
        t1, full = _record_user_text(rec)
        nt1 = normalize_prompt(t1)
        nfull = normalize_prompt(full)
        if not nt1:
            stats["dropped_empty"] += 1
            continue
        if _sha256_text(nt1) in coding_exact_hashes or _sha256_text(nfull) in coding_exact_hashes:
            stats["dropped_coding_exact_dup"] += 1
            continue
        non_coding_dup.append(rec)

    # 2. Internal exact + MinHash LSH dedup among general candidates
    sig_cache: dict[str, Any] = {}
    deduped, dedup_stats = deduplicate_records(
        non_coding_dup,
        jaccard_threshold=0.85,
        num_perm=128,
        sig_cache=sig_cache,
        progress_every=0,
    )
    stats["dropped_internal_exact"] += dedup_stats["dropped_exact"]
    stats["dropped_internal_minhash"] += dedup_stats["dropped_minhash"]

    # 3. Hard decontamination against EvalPlus + LiveCodeBench + heldout-multiturn
    clean: list[dict[str, Any]] = []
    for rec in deduped:
        if len(clean) >= target_count:
            break
        _, full_text = _record_user_text(rec)
        rec_sig = sig_cache.get(str(rec.get("id", "")))
        hit_e, reason_e = check_contaminated(full_text, eval_index, precomputed_sig=rec_sig)
        if hit_e:
            stats[f"eval_{reason_e or 'hit'}"] += 1
            continue
        if heldout_index is not None:
            hit_h, reason_h = check_contaminated(full_text, heldout_index, precomputed_sig=rec_sig)
            if hit_h:
                stats[f"heldout_{reason_h or 'hit'}"] += 1
                continue
        clean.append(rec)

    return clean, dict(stats)


def build_stratified_90_10_mix(
    coding_records: list[dict[str, Any]],
    chat_records: list[dict[str, Any]],
    math_records: list[dict[str, Any]],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build a deterministically shuffled stratified 90% coding / 5% chat / 5% math sequence.

    Uses randomized 20-prompt strata (18 coding + 1 chat + 1 math per block of 20),
    guaranteeing that EVERY prefix slice (`[:200]`, `[:500]`, `[:5000]`, `[:25000]`)
    preserves the exact 90.0% coding / 5.0% chat / 5.0% math domain mix.
    """
    rng = random.Random(seed)
    c_pool = list(coding_records)
    ch_pool = list(chat_records)
    m_pool = list(math_records)
    rng.shuffle(c_pool)
    rng.shuffle(ch_pool)
    rng.shuffle(m_pool)

    mixed: list[dict[str, Any]] = []
    c_idx = 0
    ch_idx = 0
    m_idx = 0

    # Complete 20-prompt blocks: 18 coding + 1 chat + 1 math (exact 90/5/5)
    while (
        c_idx + 18 <= len(c_pool)
        and ch_idx + 1 <= len(ch_pool)
        and m_idx + 1 <= len(m_pool)
    ):
        block = (
            c_pool[c_idx : c_idx + 18]
            + [ch_pool[ch_idx]]
            + [m_pool[m_idx]]
        )
        c_idx += 18
        ch_idx += 1
        m_idx += 1
        rng.shuffle(block)
        mixed.extend(block)

    # Proportional remainder (at most a handful of tail prompts)
    rem_coding = c_pool[c_idx:]
    rem_general: list[dict[str, Any]] = []
    rem_ch = ch_pool[ch_idx:]
    rem_m = m_pool[m_idx:]
    for i in range(max(len(rem_ch), len(rem_m))):
        if i < len(rem_ch):
            rem_general.append(rem_ch[i])
        if i < len(rem_m):
            rem_general.append(rem_m[i])

    # Interleave remainder in 10-item blocks (9 coding + 1 general) if possible
    rc_i = 0
    rg_i = 0
    while rc_i + 9 <= len(rem_coding) and rg_i + 1 <= len(rem_general):
        block = rem_coding[rc_i : rc_i + 9] + [rem_general[rg_i]]
        rc_i += 9
        rg_i += 1
        rng.shuffle(block)
        mixed.extend(block)

    tail = rem_coding[rc_i:] + rem_general[rg_i:]
    rng.shuffle(tail)
    mixed.extend(tail)
    return mixed


def verify_prefix_mix(
    records: list[dict[str, Any]],
    prefixes: tuple[int, ...] = (200, 500, 5000, 25000),
) -> dict[str, dict[str, Any]]:
    """Compute exact coding/chat/math ratios for standard prefix slices."""
    report: dict[str, dict[str, Any]] = {}
    for k in prefixes:
        if len(records) < k:
            continue
        sl = records[:k]
        chat_n = sum(1 for r in sl if str(r.get("source", "")) == "nemotron_v2_chat")
        math_n = sum(1 for r in sl if str(r.get("source", "")) == "nemotron_v2_math")
        gen_n = chat_n + math_n
        code_n = k - gen_n
        report[f"prefix_{k}"] = {
            "total": k,
            "coding": code_n,
            "chat": chat_n,
            "math": math_n,
            "coding_ratio": round(code_n / k, 4),
            "general_ratio": round(gen_n / k, 4),
        }
    return report


# ---------------------------------------------------------------------------
# Streaming Loader (Nemotron-Post-Training-Dataset-v2 chat + math)
# ---------------------------------------------------------------------------


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def _stream_nemotron_general_split(
    split_name: str,
    candidate_cap: int,
    hf_token: str | None,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Stream user-only prompts from `nvidia/Nemotron-Post-Training-Dataset-v2` (`chat` or `math`)."""
    if dry_run:
        return [
            {
                "id": f"nemotron_v2_{split_name}_{i:07d}",
                "source": f"nemotron_v2_{split_name}",
                "lang": "general" if split_name == "chat" else "math",
                "num_turns": 1,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Explain the intuition behind concept #{i} in everyday terms with an example."
                            if split_name == "chat"
                            else f"Prove that for integer n={i + 3}, the sum of the first n odd integers equals n^2."
                        ),
                    }
                ],
            }
            for i in range(candidate_cap)
        ]

    from datasets import load_dataset

    try:
        ds = load_dataset(
            "nvidia/Nemotron-Post-Training-Dataset-v2",
            split=split_name,
            streaming=True,
            token=hf_token,
            columns=["messages"],
        )
    except TypeError:
        ds = load_dataset(
            "nvidia/Nemotron-Post-Training-Dataset-v2",
            split=split_name,
            streaming=True,
            token=hf_token,
        )

    out: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        msgs = _extract_user_only_messages(row.get("messages") or row.get("conversations") or [])
        if not msgs:
            continue
        out.append(
            {
                "id": f"nemotron_v2_{split_name}_{idx:07d}",
                "source": f"nemotron_v2_{split_name}",
                "lang": "general" if split_name == "chat" else "math",
                "num_turns": len(msgs),
                "messages": msgs,
            }
        )
        if len(out) >= candidate_cap:
            break
    del ds
    gc.collect()
    return out


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build stratified 90% coding / 10% general (chat+math) prompt JSONL."
    )
    parser.add_argument("--drive-root", type=Path, default=DRIVE_ROOT, help="Persistent experiment root.")
    parser.add_argument(
        "--coding-prompts",
        type=Path,
        default=None,
        help="Existing clean coding prompts JSONL (default: <drive-root>/data/coding_prompts_100k.jsonl).",
    )
    parser.add_argument(
        "--heldout-path",
        type=Path,
        default=None,
        help="Held-out multi-turn JSONL for decontamination (default: <drive-root>/data/heldout_multiturn_200.jsonl).",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Output 90/10 JSONL path (default: <drive-root>/data/coding_prompts_90_10.jsonl).",
    )
    parser.add_argument(
        "--audit-path",
        type=Path,
        default=None,
        help="Output audit JSON path (default: <drive-root>/audits/stage1_90_10_mix_audit.json).",
    )
    parser.add_argument(
        "--general-ratio",
        type=float,
        default=0.10,
        help="Target general fraction of final dataset (default: 0.10 => 90%% coding / 10%% general).",
    )
    parser.add_argument(
        "--general-target",
        type=int,
        default=None,
        help="Optional explicit total general prompts (overrides --general-ratio; e.g. 7890).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic shuffle seed.")
    parser.add_argument("--dry-run", action="store_true", help="Offline dry-run without HF downloads.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    coding_path = args.coding_prompts or (args.drive_root / "data" / "coding_prompts_100k.jsonl")
    heldout_path = args.heldout_path or (args.drive_root / "data" / "heldout_multiturn_200.jsonl")
    output_path = args.output_path or (args.drive_root / "data" / "coding_prompts_90_10.jsonl")
    audit_path = args.audit_path or (args.drive_root / "audits" / "stage1_90_10_mix_audit.json")

    if not coding_path.exists():
        raise FileNotFoundError(f"Coding prompts file not found: {coding_path}")

    print(f"[mix_general_prompts] Loading existing coding prompts from {coding_path}...", flush=True)
    coding_records = _load_jsonl(coding_path)
    if not coding_records:
        raise RuntimeError(f"Coding prompts file is empty: {coding_path}")

    if args.general_target is not None:
        general_target = int(args.general_target)
    else:
        ratio = float(args.general_ratio)
        if not (0.0 < ratio < 0.5):
            raise ValueError(f"--general-ratio must be in (0, 0.5), got {ratio}")
        general_target = int(round(len(coding_records) * ratio / (1.0 - ratio)))

    chat_target = general_target // 2
    math_target = general_target - chat_target
    print(
        f"[mix_general_prompts] Loaded {len(coding_records)} coding prompts; "
        f"targeting {general_target} general prompts ({chat_target} chat + {math_target} math).",
        flush=True,
    )

    hf_token = None if args.dry_run else load_hf_token("HF_TOKEN", drive_root=args.drive_root)

    # Build EvalPlus + LiveCodeBench + heldout-multiturn decontamination indices
    print("[mix_general_prompts] Building EvalPlus/LiveCodeBench/heldout contamination indices...", flush=True)
    eval_texts, markers, eval_counts = _load_eval_contamination_corpus(hf_token, dry_run=args.dry_run)
    eval_index = build_contamination_index(
        eval_texts,
        ngram_size=13,
        num_perm=128,
        jaccard_threshold=0.70,
        titles_or_entrypoints=markers,
    )
    del eval_texts, markers

    heldout_index: dict[str, Any] | None = None
    heldout_count = 0
    if heldout_path.exists():
        heldout_recs = _load_jsonl(heldout_path)
        heldout_count = len(heldout_recs)
        heldout_texts = [_record_user_text(r)[1] for r in heldout_recs]
        heldout_index = build_contamination_index(
            heldout_texts, ngram_size=13, num_perm=128, jaccard_threshold=0.70
        )

    coding_exact_hashes = build_coding_exact_hashes(coding_records)

    # Over-sample 1.5x per split to absorb dedup/decontam drops cleanly in one fast streaming pass
    chat_cap = max(chat_target + 256, int(chat_target * 1.5))
    math_cap = max(math_target + 256, int(math_target * 1.5))

    print(f"[mix_general_prompts] Streaming Nemotron-v2 chat (cap={chat_cap})...", flush=True)
    raw_chat = _stream_nemotron_general_split("chat", chat_cap, hf_token, dry_run=args.dry_run)
    clean_chat, chat_drop_stats = filter_general_candidates(
        raw_chat, coding_exact_hashes, eval_index, heldout_index, target_count=chat_target
    )
    del raw_chat

    # Add accepted chat hashes to avoid cross-split duplicates with math
    coding_and_chat_hashes = coding_exact_hashes | build_coding_exact_hashes(clean_chat)

    print(f"[mix_general_prompts] Streaming Nemotron-v2 math (cap={math_cap})...", flush=True)
    raw_math = _stream_nemotron_general_split("math", math_cap, hf_token, dry_run=args.dry_run)
    clean_math, math_drop_stats = filter_general_candidates(
        raw_math, coding_and_chat_hashes, eval_index, heldout_index, target_count=math_target
    )
    del raw_math

    mixed_records = build_stratified_90_10_mix(
        coding_records, clean_chat, clean_math, seed=args.seed
    )

    # Post-audit verification on newly added general prompts
    post_eval_hits = 0
    post_heldout_hits = 0
    for rec in clean_chat + clean_math:
        _, full_text = _record_user_text(rec)
        if check_contaminated(full_text, eval_index)[0]:
            post_eval_hits += 1
        if heldout_index is not None and check_contaminated(full_text, heldout_index)[0]:
            post_heldout_hits += 1

    residual_non_user = _assert_zero_assistant_or_system(mixed_records)
    source_counts = Counter(str(r.get("source", "unknown")) for r in mixed_records)
    prefix_report = verify_prefix_mix(mixed_records)

    total_n = len(mixed_records)
    gen_n = len(clean_chat) + len(clean_math)
    audit = {
        "gate": "Stage1b_90_10_Mix",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": bool(args.dry_run),
        "seed": args.seed,
        "coding_input_path": str(coding_path),
        "output_path": str(output_path),
        "coding_count": len(coding_records),
        "chat_count": len(clean_chat),
        "math_count": len(clean_math),
        "general_count": gen_n,
        "total_count": total_n,
        "actual_coding_ratio": round(len(coding_records) / max(1, total_n), 4),
        "actual_general_ratio": round(gen_n / max(1, total_n), 4),
        "source_counts": dict(source_counts),
        "prefix_mix_verification": prefix_report,
        "eval_corpus_counts": eval_counts,
        "heldout_corpus_count": heldout_count,
        "chat_filter_drops": chat_drop_stats,
        "math_filter_drops": math_drop_stats,
        "post_audit_verification": {
            "eval_contamination_hits": post_eval_hits,
            "heldout_contamination_hits": post_heldout_hits,
            "residual_non_user_messages": residual_non_user,
        },
        "passed": (
            post_eval_hits == 0
            and post_heldout_hits == 0
            and residual_non_user == 0
            and len(clean_chat) > 0
            and len(clean_math) > 0
        ),
    }

    local_stage_dir = Path(
        tempfile.mkdtemp(prefix="mix9010_", dir=str(LOCAL_WORK) if LOCAL_WORK.exists() else None)
    )
    try:
        local_jsonl = local_stage_dir / output_path.name
        local_audit = local_stage_dir / audit_path.name
        _write_jsonl(local_jsonl, mixed_records)
        local_audit.write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
        atomic_sync_file_to_drive(local_jsonl, output_path)
        atomic_sync_file_to_drive(local_audit, audit_path)
    finally:
        shutil.rmtree(local_stage_dir, ignore_errors=True)

    print(
        f"[mix_general_prompts] Done! total={total_n} (coding={len(coding_records)}, "
        f"chat={len(clean_chat)}, math={len(clean_math)}, general_ratio={audit['actual_general_ratio']:.4f}) "
        f"passed={audit['passed']} -> {output_path}",
        flush=True,
    )
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
