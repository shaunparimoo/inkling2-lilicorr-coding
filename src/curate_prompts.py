#!/usr/bin/env python3
"""Stage 1 CPU prompt curation, OpenCodeReasoning-2 hydration, dedup & decontamination.

Implements the locked Stage 1 blend and Gate G1.1 zero-contamination checks:
  - 35% nvidia/Nemotron-Post-Training-Dataset-v2 (default config, split="code", gated via HF_TOKEN)
  - 20% nvidia/OpenCodeReasoning-2 (~10K python + ~10K cpp, unique problems <= 34,799,
        with external upstream question hydration & cross-split dedup)
  - 25% ise-uiuc/Magicoder-OSS-Instruct-75K
  - 20% multi-turn coding/debugging: m-a-p/Code-Feedback + multi-turn rows from Nemotron-v2 code

Exposes pure, network-free functions (`normalize_prompt`, `extract_ngrams`,
`build_contamination_index`, `check_contaminated`, `deduplicate_records`,
`hydrate_ocr2_records`) so unit tests can import and test them directly.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.colab_ops import (
    DRIVE_ROOT,
    LOCAL_LOGS,
    LOCAL_WORK,
    atomic_sync_file_to_drive,
    load_hf_token,
    write_heartbeat,
)

try:
    from datasketch import MinHash as _DatasketchMinHash
    from datasketch import MinHashLSH as _DatasketchMinHashLSH

    _HAS_DATASKETCH = True
except ImportError:
    _HAS_DATASKETCH = False

OCR2_MAX_UNIQUE_PROBLEMS = 34_799
OCR2_PER_SPLIT_UNIQUE_CAP = 15_000


def _get_rss_mb() -> float | None:
    """Return current process VmRSS in MiB on Linux (via /proc/self/status), else None."""
    status_path = Path("/proc/self/status")
    if not status_path.exists():
        return None
    try:
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return round(int(parts[1]) / 1024.0, 1)
    except OSError:
        return None
    return None


def _release_arrow_memory() -> None:
    """Run Python GC and release unused PyArrow memory pool buffers if available."""
    gc.collect()
    try:
        import pyarrow as pa

        pa.default_memory_pool().release_unused()
    except Exception:
        pass


def _log_stage(
    message: str,
    heartbeat_path: Path | None = None,
    status: str | None = None,
    progress_pct: float | None = None,
    **extra: Any,
) -> None:
    """Emit flushed progress log with RSS and optionally update the heartbeat JSON."""
    rss_mb = _get_rss_mb()
    rss_suffix = f" [RSS={rss_mb:.1f} MB]" if rss_mb is not None else ""
    print(f"[curate_prompts] {message}{rss_suffix}", flush=True)
    if heartbeat_path is not None and status is not None:
        payload: dict[str, Any] = {
            "pid": os.getpid(),
            "status": status,
        }
        if progress_pct is not None:
            payload["progress_pct"] = progress_pct
        if rss_mb is not None:
            payload["rss_mb"] = rss_mb
        payload.update(extra)
        write_heartbeat(heartbeat_path, payload)

_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n?|```")
_LATEX_BOILERPLATE_RE = re.compile(r"\\(?:text|mathbf|mathrm|textit|textbf|emph)\{([^}]*)\}")
_WRAPPER_PREFIX_RE = re.compile(
    r"^(?:you are an expert[^\n]*\n+|please solve the following[^\n]*:\s*|problem statement:\s*|question:\s*)",
    flags=re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Reusable Pure Functions (importable by unit tests without network access)
# ---------------------------------------------------------------------------


def normalize_prompt(text: str) -> str:
    """Canonical normalization: NFKC, strip fences/LaTeX boilerplate/wrappers, lowercase, collapse ws."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = _FENCE_RE.sub(" ", s)
    s = _LATEX_BOILERPLATE_RE.sub(r" \1 ", s)
    s = _WRAPPER_PREFIX_RE.sub("", s.strip())
    s = s.lower()
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_ngrams(text: str, n: int = 13) -> set[str]:
    """Extract normalized word n-grams of length `n` (default 13)."""
    norm = normalize_prompt(text)
    words = norm.split()
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _shingles_for_minhash(norm_text: str, word_k: int = 5, char_k: int = 13) -> set[str]:
    words = norm_text.split()
    shingles: set[str] = set()
    if len(words) >= word_k:
        shingles.update(" ".join(words[i : i + word_k]) for i in range(len(words) - word_k + 1))
    elif words:
        shingles.add(" ".join(words))
    if len(norm_text) >= char_k:
        # Sample character shingles with stride 3 to keep memory bounded
        shingles.update(norm_text[i : i + char_k] for i in range(0, len(norm_text) - char_k + 1, 3))
    elif norm_text:
        shingles.add(norm_text)
    return shingles


def _compute_minhash(shingles: set[str], num_perm: int = 128) -> Any:
    """Build a MinHash signature (datasketch if installed, else deterministic pure-Python fallback)."""
    if _HAS_DATASKETCH:
        mh = _DatasketchMinHash(num_perm=num_perm)
        if shingles:
            mh.update_batch([sh.encode("utf-8") for sh in shingles])
        return mh
    # Deterministic pure-Python fallback: store raw shingles for exact Jaccard
    return frozenset(shingles)


def _jaccard_from_sigs(sig_a: Any, sig_b: Any) -> float:
    if _HAS_DATASKETCH:
        return float(sig_a.jaccard(sig_b))
    if not sig_a or not sig_b:
        return 0.0
    inter = len(sig_a & sig_b)
    union = len(sig_a | sig_b)
    return inter / union if union else 0.0


def build_contamination_index(
    eval_texts: Iterable[str],
    ngram_size: int = 13,
    num_perm: int = 128,
    jaccard_threshold: float = 0.70,
    titles_or_entrypoints: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Build exact-hash, n-gram, MinHash LSH, and title/entrypoint contamination index."""
    exact_hashes: set[str] = set()
    ngram_set: set[str] = set()
    short_ngram_set: set[str] = set()  # 10-gram backup per Stage 1 spec
    lsh = _DatasketchMinHashLSH(threshold=jaccard_threshold, num_perm=num_perm) if _HAS_DATASKETCH else None
    fallback_sigs: list[tuple[str, frozenset[str]]] = []
    lsh_sigs: dict[str, Any] = {}

    for idx, raw in enumerate(eval_texts):
        norm = normalize_prompt(raw)
        if not norm:
            continue
        exact_hashes.add(_sha256_text(norm))
        ngram_set.update(extract_ngrams(norm, n=ngram_size))
        if ngram_size > 10:
            short_ngram_set.update(extract_ngrams(norm, n=10))
        shingles = _shingles_for_minhash(norm)
        sig = _compute_minhash(shingles, num_perm=num_perm)
        key = f"eval_{idx}"
        if lsh is not None:
            lsh.insert(key, sig)
            lsh_sigs[key] = sig
        else:
            fallback_sigs.append((key, sig))

    clean_markers: set[str] = set()
    if titles_or_entrypoints:
        for item in titles_or_entrypoints:
            norm_m = normalize_prompt(item)
            if not norm_m:
                continue
            # Keep non-generic titles (>= 3 words) or function signatures (`def foo(`)
            if len(norm_m.split()) >= 3 or norm_m.startswith("def "):
                clean_markers.add(norm_m)

    return {
        "exact_hashes": exact_hashes,
        "ngrams": ngram_set,
        "short_ngrams": short_ngram_set,
        "ngram_size": ngram_size,
        "num_perm": num_perm,
        "jaccard_threshold": jaccard_threshold,
        "lsh": lsh,
        "lsh_sigs": lsh_sigs,
        "fallback_sigs": fallback_sigs,
        "markers": clean_markers,
    }


def check_contaminated(
    text: str,
    index: dict[str, Any],
    precomputed_sig: Any | None = None,
) -> tuple[bool, str | None]:
    """Check a candidate text against the contamination index. Returns (is_hit, reason)."""
    norm = normalize_prompt(text)
    if not norm:
        return False, None

    if _sha256_text(norm) in index["exact_hashes"]:
        return True, "exact_hash"

    n = int(index.get("ngram_size", 13))
    cand_ngrams = extract_ngrams(norm, n=n)
    if cand_ngrams and not cand_ngrams.isdisjoint(index["ngrams"]):
        return True, f"{n}gram_overlap"

    if index.get("short_ngrams"):
        cand_10 = extract_ngrams(norm, n=10)
        if cand_10 and not cand_10.isdisjoint(index["short_ngrams"]):
            return True, "10gram_overlap"

    for marker in index.get("markers", ()):
        if marker in norm:
            return True, "title_or_entrypoint_match"

    if precomputed_sig is not None:
        sig = precomputed_sig
    else:
        shingles = _shingles_for_minhash(norm)
        sig = _compute_minhash(shingles, num_perm=int(index.get("num_perm", 128)))
    threshold = float(index.get("jaccard_threshold", 0.70))

    if index.get("lsh") is not None:
        candidates = index["lsh"].query(sig)
        for key in candidates:
            if _jaccard_from_sigs(sig, index["lsh_sigs"][key]) >= threshold:
                return True, f"minhash_lsh>={threshold:.2f}"
    else:
        for _key, eval_sig in index.get("fallback_sigs", ()):
            if _jaccard_from_sigs(sig, eval_sig) >= threshold:
                return True, f"minhash_jaccard>={threshold:.2f}"

    return False, None


def _record_user_text(record: dict[str, Any]) -> tuple[str, str]:
    """Return (turn1_text, full_concatenated_user_text) from a unified prompt record."""
    msgs = record.get("messages", [])
    user_texts = [str(m.get("content", "")) for m in msgs if m.get("role") == "user"]
    turn1 = user_texts[0] if user_texts else ""
    full = "\n\n".join(user_texts)
    return turn1, full


def deduplicate_records(
    records: list[dict[str, Any]],
    jaccard_threshold: float = 0.85,
    num_perm: int = 128,
    sig_cache: dict[str, Any] | None = None,
    progress_every: int = 25_000,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Pre-sampling exact-SHA256 + problem_id + MinHash LSH (Jaccard >= 0.85) dedup."""
    seen_exact: set[str] = set()
    seen_problem_ids: set[str] = set()
    lsh = _DatasketchMinHashLSH(threshold=jaccard_threshold, num_perm=num_perm) if _HAS_DATASKETCH else None
    lsh_sigs: dict[str, Any] = {}
    fallback_sigs: list[frozenset[str]] = []

    kept: list[dict[str, Any]] = []
    total_records = len(records)
    stats = {
        "input_count": total_records,
        "dropped_empty": 0,
        "dropped_problem_id": 0,
        "dropped_exact": 0,
        "dropped_minhash": 0,
        "kept_count": 0,
    }

    for idx, rec in enumerate(records):
        if progress_every > 0 and idx > 0 and idx % progress_every == 0:
            _log_stage(
                f"Dedup progress: {idx}/{total_records} kept={len(kept)} "
                f"(exact={stats['dropped_exact']} minhash={stats['dropped_minhash']})"
            )
        turn1, full = _record_user_text(rec)
        norm_t1 = normalize_prompt(turn1)
        norm_full = normalize_prompt(full)
        if not norm_t1:
            stats["dropped_empty"] += 1
            continue

        pid = rec.get("problem_id")
        if pid is not None:
            pid_key = str(pid).strip()
            if pid_key in seen_problem_ids:
                stats["dropped_problem_id"] += 1
                continue
        else:
            pid_key = None

        h_t1 = _sha256_text(norm_t1)
        h_full = _sha256_text(norm_full)
        if h_t1 in seen_exact or h_full in seen_exact:
            stats["dropped_exact"] += 1
            continue

        shingles = _shingles_for_minhash(norm_full)
        sig = _compute_minhash(shingles, num_perm=num_perm)
        is_near_dup = False
        if lsh is not None:
            for key in lsh.query(sig):
                if _jaccard_from_sigs(sig, lsh_sigs[key]) >= jaccard_threshold:
                    is_near_dup = True
                    break
            if not is_near_dup:
                key = f"rec_{idx}"
                lsh.insert(key, sig)
                lsh_sigs[key] = sig
        else:
            for prev_sig in fallback_sigs:
                if _jaccard_from_sigs(sig, prev_sig) >= jaccard_threshold:
                    is_near_dup = True
                    break
            if not is_near_dup:
                fallback_sigs.append(sig)

        if is_near_dup:
            stats["dropped_minhash"] += 1
            continue

        seen_exact.add(h_t1)
        seen_exact.add(h_full)
        if pid_key is not None:
            seen_problem_ids.add(pid_key)
        if sig_cache is not None:
            rec_id = rec.get("id")
            if rec_id is not None:
                sig_cache[str(rec_id)] = sig
        kept.append(rec)

    stats["kept_count"] = len(kept)
    return kept, stats


def _is_placeholder_question(text: str | None) -> bool:
    if text is None:
        return True
    s = str(text).strip()
    return len(s) < 15 or s in {"-", "N/A", "n/a", "none", "null", "?"}


def _ocr2_problem_key(row: dict[str, Any], row_idx: int) -> str:
    """Build canonical OCR-2 problem key so multiple solutions to the same problem deduplicate.

    In live `nvidia/OpenCodeReasoning-2`, `row["id"]` is a per-solution/per-row MD5, whereas
    `row["question_id"]` and `(dataset, split, index)` identify the unique underlying problem.
    Priority order:
      1. `question_id` (prefixed with `dataset_name:` when present)
      2. `(dataset_name, split, index)` when both `split` and `index` are non-empty
      3. `id` (prefixed with `dataset_name:` when present) — fallback for legacy/minimal rows
      4. `row_{row_idx}`
    """
    dataset_name = str(row.get("dataset") or row.get("source") or "").strip().lower()
    upstream_split = str(row.get("split") or "").strip().lower()
    raw_index = row.get("index")
    index_str = str(raw_index).strip() if raw_index is not None and str(raw_index).strip() != "" else ""
    question_id = str(row.get("question_id") or "").strip()
    raw_id = str(row.get("id") or "").strip()

    if question_id:
        return f"{dataset_name}:{question_id}" if dataset_name else question_id
    if index_str and upstream_split:
        return f"{dataset_name}:{upstream_split}:{index_str}" if dataset_name else f"{upstream_split}:{index_str}"
    if raw_id:
        return f"{dataset_name}:{raw_id}" if dataset_name else raw_id
    return f"row_{row_idx}"


def hydrate_ocr2_records(
    raw_rows: Iterable[dict[str, Any]],
    upstream_lookup: dict[tuple[str, ...], str],
    min_hit_rate: float = 0.95,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Hydrate OpenCodeReasoning-2 rows via (dataset, split, index) or (dataset, id).

    Enforces <=34,799 unique problems and 0 cross-split duplicates. Note that in live
    OCR-2 rows, ``row["split"]`` is the upstream dataset split (``train``/``test``/``valid``),
    NOT the programming language; language comes from ``row["lang"]`` (set by the HF
    ``python``/``cpp`` split streamed in ``_load_sources``).
    """
    hydrated: list[dict[str, Any]] = []
    seen_problem_ids: set[str] = set()
    total_seen = 0
    resolved_count = 0
    dropped_placeholder = 0
    dropped_dup_pid = 0
    missing_by_dataset_split: Counter[str] = Counter()

    for idx, row in enumerate(raw_rows):
        total_seen += 1
        raw_lang = str(row.get("lang") or "").strip().lower()
        if not raw_lang:
            split_hint = str(row.get("split") or "").strip().lower()
            raw_lang = split_hint if split_hint in ("python", "cpp", "c++") else "python"
        lang = "cpp" if raw_lang in ("cpp", "c++") else "python"

        dataset_name = str(row.get("dataset") or row.get("source") or "").strip().lower()
        upstream_split = str(row.get("split") or "").strip().lower()
        raw_index = row.get("index")
        index_str = str(raw_index).strip() if raw_index is not None and str(raw_index).strip() != "" else ""
        question_id = str(row.get("question_id") or "").strip()
        raw_id = str(row.get("id") or "").strip()
        lookup_id = raw_id or question_id

        problem_key = _ocr2_problem_key(row, idx)

        q_text = row.get("question") or row.get("input") or ""
        if _is_placeholder_question(q_text):
            # Primary live OCR-2 join key: (dataset, split, str(index))
            if dataset_name and upstream_split and index_str:
                q_text = upstream_lookup.get((dataset_name, upstream_split, index_str), "")
            # Fallback 1: (dataset, lookup_id)
            if _is_placeholder_question(q_text) and lookup_id:
                q_text = upstream_lookup.get((dataset_name, lookup_id), "")
            # Fallback 2: (dataset, question_id) if distinct from raw_id
            if _is_placeholder_question(q_text) and question_id and question_id != lookup_id:
                q_text = upstream_lookup.get((dataset_name, question_id), "")
            # Fallback 3: (dataset, str(index))
            if _is_placeholder_question(q_text) and index_str:
                q_text = upstream_lookup.get((dataset_name, index_str), "")
            # Fallback 4: id-only key
            if _is_placeholder_question(q_text) and lookup_id:
                q_text = upstream_lookup.get(("", lookup_id), "")

        if _is_placeholder_question(q_text):
            dropped_placeholder += 1
            missing_by_dataset_split[f"{dataset_name}:{upstream_split}"] += 1
            continue

        resolved_count += 1
        if problem_key in seen_problem_ids:
            dropped_dup_pid += 1
            continue
        seen_problem_ids.add(problem_key)

        lang_label = "C++" if lang == "cpp" else "Python"
        content = f"Solve the following competitive programming problem in {lang_label}.\n\n{str(q_text).strip()}"
        hydrated.append(
            {
                "id": f"ocr2_{lang}_{len(hydrated):06d}",
                "source": "opencodereasoning2",
                "lang": lang,
                "problem_id": problem_key,
                "num_turns": 1,
                "messages": [{"role": "user", "content": content}],
            }
        )

    hit_rate = (resolved_count / total_seen) if total_seen > 0 else 0.0
    top_missing = dict(missing_by_dataset_split.most_common(10))
    stats = {
        "total_seen": total_seen,
        "resolved_count": resolved_count,
        "hit_rate": round(hit_rate, 4),
        "unique_problems": len(seen_problem_ids),
        "dropped_placeholder": dropped_placeholder,
        "dropped_cross_split_dup_pid": dropped_dup_pid,
        "missing_by_dataset_split": top_missing,
    }
    if total_seen > 0 and hit_rate < min_hit_rate:
        raise RuntimeError(
            f"OpenCodeReasoning-2 hydration hit rate {hit_rate:.2%} < required {min_hit_rate:.0%} "
            f"(top missing dataset:split={top_missing}). "
            "Pass --ocr2-hydration-script, --ocr2-hydrated-cache, or adjust --ocr2-min-hit-rate."
        )
    if len(seen_problem_ids) > OCR2_MAX_UNIQUE_PROBLEMS:
        raise RuntimeError(
            f"OpenCodeReasoning-2 unique problems {len(seen_problem_ids)} exceeded cap {OCR2_MAX_UNIQUE_PROBLEMS}."
        )
    return hydrated, stats


# ---------------------------------------------------------------------------
# Dataset Loaders (HuggingFace + External OCR-2 Hydration)
# ---------------------------------------------------------------------------


def _extract_user_only_messages(raw_messages: Any) -> list[dict[str, str]]:
    """Keep strictly user turns; discard all assistant and system turns."""
    out: list[dict[str, str]] = []
    if not isinstance(raw_messages, list):
        return out
    for msg in raw_messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or msg.get("from") or "").strip().lower()
        content = str(msg.get("content") or msg.get("value") or "").strip()
        if role in ("user", "human") and content:
            out.append({"role": "user", "content": content})
    return out


LCB_RELEASE_V6_FILES = (
    "test.jsonl",
    "test2.jsonl",
    "test3.jsonl",
    "test4.jsonl",
    "test5.jsonl",
    "test6.jsonl",
)


def _load_livecodebench_release_v6(hf_token: str | None) -> list[dict[str, Any]]:
    """Download LiveCodeBench release_v6 JSONL shards directly via hf_hub_download (datasets 4.x safe)."""
    from huggingface_hub import hf_hub_download

    rows: list[dict[str, Any]] = []
    for filename in LCB_RELEASE_V6_FILES:
        local_path = hf_hub_download(
            "livecodebench/code_generation_lite",
            filename=filename,
            repo_type="dataset",
            token=hf_token,
        )
        with open(local_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def _load_eval_contamination_corpus(hf_token: str | None, dry_run: bool = False) -> tuple[list[str], list[str], dict[str, int]]:
    """Load HumanEval+, MBPP+, and LiveCodeBench release_v6 texts for hard decontamination."""
    from datasets import load_dataset

    eval_texts: list[str] = []
    markers: list[str] = []
    counts: dict[str, int] = {}

    if dry_run:
        return eval_texts, markers, {"dry_run": 0}

    # HumanEval+
    he = load_dataset("evalplus/humanevalplus", split="test", token=hf_token)
    for row in he:
        if row.get("prompt"):
            eval_texts.append(str(row["prompt"]))
        if row.get("entry_point"):
            markers.append(f"def {row['entry_point']}(")
    counts["humanevalplus"] = len(he)

    # MBPP+
    mbpp = load_dataset("evalplus/mbppplus", split="test", token=hf_token)
    for row in mbpp:
        parts = [str(row.get("prompt", ""))]
        if row.get("test_list"):
            parts.extend(str(t) for t in row["test_list"])
        eval_texts.append("\n".join(parts))
    counts["mbppplus"] = len(mbpp)

    # LiveCodeBench release_v6 (direct JSONL download; datasets 4.x drops loading scripts)
    lcb = _load_livecodebench_release_v6(hf_token=hf_token)
    for row in lcb:
        parts = [
            str(row.get("question_title", "")),
            str(row.get("question_content", "")),
            str(row.get("starter_code", "")),
        ]
        eval_texts.append("\n".join(p for p in parts if p))
        title = str(row.get("question_title", "")).strip()
        if len(title.split()) >= 3:
            markers.append(title)
    counts["livecodebench_release_v6"] = len(lcb)

    return eval_texts, markers, counts


def _build_ocr2_upstream_lookup(
    hf_token: str | None,
    hydration_script: Path | None = None,
    hydrated_cache: Path | None = None,
    dry_run: bool = False,
    heartbeat_path: Path | None = None,
) -> tuple[dict[tuple[str, ...], str], list[dict[str, Any]] | None]:
    """Build (dataset, split, index) / (dataset, id) -> question text lookup (datasets 4.x & low-RAM safe).

    Streams each upstream dataset and retains ONLY ``question``/``description`` strings
    (never solutions or test cases) so 12-13.6 GB RAM CPU Colab stays well under budget.
    """
    if hydrated_cache is not None and hydrated_cache.exists():
        rows: list[dict[str, Any]] = []
        with hydrated_cache.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        return {}, rows

    if hydration_script is not None and hydration_script.exists():
        out_dir = LOCAL_WORK / "ocr2_hydrated"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(hydration_script), "--output-dir", str(out_dir)]
        subprocess.run(cmd, check=True)
        jsonl_files = sorted(out_dir.glob("*.jsonl"))
        if jsonl_files:
            rows = []
            for jf in jsonl_files:
                with jf.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            rows.append(json.loads(line))
            return {}, rows

    if dry_run:
        return {}, None

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    import pyarrow as pa
    import pyarrow.parquet as pq

    lookup: dict[tuple[str, ...], str] = {}

    # 1. BAAI/TACO — read only `question` column from Parquet shards via hf_hub_download
    taco_shards = {
        "train": [f"ALL/train-{i:05d}-of-00009.parquet" for i in range(9)],
        "test": ["ALL/test-00000-of-00001.parquet"],
    }
    for sp, filenames in taco_shards.items():
        row_idx = 0
        try:
            for fn in filenames:
                local_pq = hf_hub_download("BAAI/TACO", filename=fn, repo_type="dataset", token=hf_token)
                table = pq.read_table(local_pq, columns=["question"])
                for q_val in table.column("question").to_pylist():
                    q = str(q_val or "").strip()
                    if q:
                        lookup[("taco", sp, str(row_idx))] = q
                    row_idx += 1
                del table
                pa.default_memory_pool().release_unused()
        except Exception as exc:
            print(f"[curate_prompts] Warning: BAAI/TACO split={sp} hydration partial/skipped: {exc}", flush=True)
        gc.collect()
        _log_stage(
            f"OCR-2 lookup BAAI/TACO split={sp} rows={row_idx} total_keys={len(lookup)}",
            heartbeat_path=heartbeat_path,
            status="building_ocr2_lookup",
            progress_pct=26.0,
        )

    # 2. codeparrot/apps — stream train.jsonl and test.jsonl via hf_hub_download
    for sp in ("train", "test"):
        split_rows = 0
        try:
            local_jsonl = hf_hub_download(
                "codeparrot/apps", filename=f"{sp}.jsonl", repo_type="dataset", token=hf_token
            )
            with open(local_jsonl, "r", encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    q = str(row.get("question", "")).strip()
                    if not q:
                        continue
                    lookup[("apps", sp, str(idx))] = q
                    rid = str(row.get("id", row.get("problem_id", idx))).strip()
                    if rid:
                        lookup[("apps", sp, rid)] = q
                        lookup[("apps", rid)] = q
                    split_rows += 1
        except Exception as exc:
            print(f"[curate_prompts] Warning: codeparrot/apps split={sp} skipped: {exc}", flush=True)
        gc.collect()
        _log_stage(
            f"OCR-2 lookup codeparrot/apps split={sp} rows={split_rows} total_keys={len(lookup)}",
            heartbeat_path=heartbeat_path,
            status="building_ocr2_lookup",
            progress_pct=28.0,
        )

    # 3. deepmind/code_contests — stream ONLY name & description columns so Arrow never allocates solutions/tests
    for sp in ("train", "valid", "test"):
        split_rows = 0
        for use_cols in (True, False):
            ds = None
            try:
                if use_cols:
                    ds = load_dataset(
                        "deepmind/code_contests",
                        split=sp,
                        streaming=True,
                        columns=["name", "description"],
                        token=hf_token,
                    )
                else:
                    ds = load_dataset("deepmind/code_contests", split=sp, streaming=True, token=hf_token)
                    try:
                        ds = ds.select_columns(["name", "description"])
                    except Exception:
                        pass
                for idx, row in enumerate(ds):
                    q = str(row.get("description", "")).strip()
                    if not q:
                        continue
                    lookup[("code_contests", sp, str(idx))] = q
                    name = str(row.get("name", "")).strip()
                    if name:
                        lookup[("code_contests", name)] = q
                    split_rows += 1
                break
            except Exception as exc:
                if use_cols and split_rows == 0:
                    continue
                print(f"[curate_prompts] Warning: deepmind/code_contests split={sp} skipped: {exc}", flush=True)
                break
            finally:
                del ds
                _release_arrow_memory()
        _log_stage(
            f"OCR-2 lookup deepmind/code_contests split={sp} rows={split_rows} total_keys={len(lookup)}",
            heartbeat_path=heartbeat_path,
            status="building_ocr2_lookup",
            progress_pct=31.0,
        )

    # 4. open-r1/codeforces — stream ONLY id & description when supported (retains only description string)
    for sp in ("train", "test"):
        split_rows = 0
        for use_cols in (True, False):
            ds = None
            try:
                if use_cols:
                    ds = load_dataset(
                        "open-r1/codeforces",
                        split=sp,
                        streaming=True,
                        columns=["id", "description"],
                        token=hf_token,
                    )
                else:
                    ds = load_dataset("open-r1/codeforces", split=sp, streaming=True, token=hf_token)
                for idx, row in enumerate(ds):
                    q = str(row.get("description", "")).strip()
                    if not q:
                        continue
                    lookup[("codeforces", sp, str(idx))] = q
                    rid = str(row.get("id", idx)).strip()
                    if rid:
                        lookup[("codeforces", rid)] = q
                        lookup[("", rid)] = q
                    split_rows += 1
                break
            except Exception as exc:
                if use_cols and split_rows == 0:
                    continue
                print(f"[curate_prompts] Warning: open-r1/codeforces split={sp} skipped: {exc}", flush=True)
                break
            finally:
                del ds
                _release_arrow_memory()
        _log_stage(
            f"OCR-2 lookup open-r1/codeforces split={sp} rows={split_rows} total_keys={len(lookup)}",
            heartbeat_path=heartbeat_path,
            status="building_ocr2_lookup",
            progress_pct=33.0,
        )

    return lookup, None


def _load_sources(
    hf_token: str | None,
    target_total: int,
    ocr2_hydration_script: Path | None,
    ocr2_hydrated_cache: Path | None,
    dry_run: bool,
    heartbeat_path: Path | None = None,
    ocr2_min_hit_rate: float = 0.90,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Stream and normalize all 4 locked Stage 1 prompt sources."""
    if dry_run:
        # Synthetic offline dry-run exercising the full dedup/decontam/carveout pipeline
        pools: dict[str, list[dict[str, Any]]] = {
            "nemotron_v2": [
                {
                    "id": f"nemotron_{i:06d}",
                    "source": "nemotron_v2_code",
                    "lang": "python",
                    "num_turns": 1,
                    "messages": [{"role": "user", "content": f"Write a Python utility #{i} to parse structured JSON logs with retry."}],
                }
                for i in range(max(80, target_total))
            ],
            "ocr2_python": [
                {
                    "id": f"ocr2_python_{i:06d}",
                    "source": "opencodereasoning2",
                    "lang": "python",
                    "problem_id": f"taco:py_{i}",
                    "num_turns": 1,
                    "messages": [{"role": "user", "content": f"Solve competitive programming problem P{i} in Python using dynamic programming on trees."}],
                }
                for i in range(max(40, target_total // 2))
            ],
            "ocr2_cpp": [
                {
                    "id": f"ocr2_cpp_{i:06d}",
                    "source": "opencodereasoning2",
                    "lang": "cpp",
                    "problem_id": f"codeforces:cpp_{i}",
                    "num_turns": 1,
                    "messages": [{"role": "user", "content": f"Solve competitive programming problem C{i} in C++ using segment trees with lazy propagation."}],
                }
                for i in range(max(40, target_total // 2))
            ],
            "magicoder": [
                {
                    "id": f"magicoder_{i:06d}",
                    "source": "magicoder_oss_75k",
                    "lang": "python",
                    "num_turns": 1,
                    "messages": [{"role": "user", "content": f"Implement a reusable Python library class Helper{i} with unit tests."}],
                }
                for i in range(max(60, target_total))
            ],
            "multiturn": [
                {
                    "id": f"codefeedback_{i:06d}",
                    "source": "code_feedback",
                    "lang": "python",
                    "num_turns": 3,
                    "messages": [
                        {"role": "user", "content": f"Write a Python cache manager #{i} with LRU eviction."},
                        {"role": "user", "content": f"My test fails on concurrent access for cache #{i}; add thread safety."},
                        {"role": "user", "content": f"Now add TTL expiration to cache #{i} without O(n) scans."},
                    ],
                }
                for i in range(max(60, target_total))
            ],
        }
        return pools, {"dry_run": True, "ocr2_hydration": {"hit_rate": 1.0, "unique_problems": len(pools["ocr2_python"]) + len(pools["ocr2_cpp"])}}

    from datasets import load_dataset

    meta: dict[str, Any] = {}
    pools = defaultdict(list)

    # 1. Nemotron-Post-Training-Dataset-v2 (default config, code split) — gated
    nem_cap = int(target_total * 0.70)
    _log_stage(
        f"Loading nvidia/Nemotron-Post-Training-Dataset-v2 (split=code, cap={nem_cap})...",
        heartbeat_path=heartbeat_path,
        status="loading_nemotron_v2",
        progress_pct=15.0,
    )
    try:
        nem_ds = load_dataset(
            "nvidia/Nemotron-Post-Training-Dataset-v2",
            split="code",
            streaming=True,
            token=hf_token,
            columns=["messages"],
        )
    except TypeError:
        nem_ds = load_dataset(
            "nvidia/Nemotron-Post-Training-Dataset-v2",
            split="code",
            streaming=True,
            token=hf_token,
        )
    for idx, row in enumerate(nem_ds):
        msgs = _extract_user_only_messages(row.get("messages") or row.get("conversations") or [])
        if not msgs:
            continue
        rec = {
            "id": f"nemotron_{idx:07d}",
            "source": "nemotron_v2_code",
            "lang": str(row.get("language") or "mixed").lower(),
            "num_turns": len(msgs),
            "messages": msgs,
        }
        if len(msgs) >= 2:
            pools["multiturn"].append(rec)
        else:
            pools["nemotron_v2"].append(rec)
        if len(pools["nemotron_v2"]) >= nem_cap:
            break
    del nem_ds
    _release_arrow_memory()
    _log_stage(
        f"Loaded Nemotron-v2: single_turn={len(pools['nemotron_v2'])} multi_turn={len(pools['multiturn'])}",
        heartbeat_path=heartbeat_path,
        status="building_ocr2_lookup",
        progress_pct=24.0,
    )

    # 2. nvidia/OpenCodeReasoning-2 (python + cpp) with mandatory upstream hydration
    lookup, prehydrated_rows = _build_ocr2_upstream_lookup(
        hf_token=hf_token,
        hydration_script=ocr2_hydration_script,
        hydrated_cache=ocr2_hydrated_cache,
        dry_run=False,
        heartbeat_path=heartbeat_path,
    )
    _log_stage(
        f"Hydrating nvidia/OpenCodeReasoning-2 (lookup_keys={len(lookup)})...",
        heartbeat_path=heartbeat_path,
        status="hydrating_ocr2",
        progress_pct=35.0,
    )
    ocr2_raw: list[dict[str, Any]] = []
    if prehydrated_rows is not None:
        ocr2_raw = prehydrated_rows
    else:
        seen_global_keys: set[str] = set()
        global_row_idx = 0
        for split_name in ("python", "cpp"):
            try:
                ds = load_dataset(
                    "nvidia/OpenCodeReasoning-2",
                    split=split_name,
                    streaming=True,
                    token=hf_token,
                    columns=["dataset", "split", "index", "id", "question_id", "question"],
                )
            except TypeError:
                ds = load_dataset(
                    "nvidia/OpenCodeReasoning-2",
                    split=split_name,
                    streaming=True,
                    token=hf_token,
                )
            split_kept = 0
            scanned = 0
            for idx, row in enumerate(ds):
                scanned = idx + 1
                global_row_idx += 1
                dedup_key = _ocr2_problem_key(row, global_row_idx)
                if dedup_key in seen_global_keys:
                    continue
                seen_global_keys.add(dedup_key)
                split_kept += 1
                # Keep ONLY tiny metadata fields — NEVER copy r1_generation, qwq_critique, or solution!
                ocr2_raw.append(
                    {
                        "lang": split_name,
                        "dataset": row.get("dataset"),
                        "split": row.get("split"),
                        "index": row.get("index"),
                        "id": row.get("id"),
                        "question_id": row.get("question_id"),
                        "question": row.get("question"),
                    }
                )
                if split_kept >= OCR2_PER_SPLIT_UNIQUE_CAP:
                    break
                if scanned % 20_000 == 0:
                    _release_arrow_memory()
            del ds
            _release_arrow_memory()
            _log_stage(
                f"Streamed OCR-2 split={split_name}: scanned={scanned} unique_kept={split_kept} "
                f"total_global_unique={len(seen_global_keys)}",
                heartbeat_path=heartbeat_path,
                status="hydrating_ocr2",
                progress_pct=38.0,
            )

    ocr2_hydrated, ocr2_stats = hydrate_ocr2_records(ocr2_raw, lookup, min_hit_rate=ocr2_min_hit_rate)
    del ocr2_raw, lookup
    _release_arrow_memory()

    # Persist local hydrated cache for instant re-runs via --ocr2-hydrated-cache
    if prehydrated_rows is None and LOCAL_WORK.exists():
        cache_path = LOCAL_WORK / "ocr2_hydrated_cache.jsonl"
        try:
            with cache_path.open("w", encoding="utf-8") as cf:
                for rec in ocr2_hydrated:
                    raw_msg = str(rec["messages"][0]["content"])
                    if raw_msg.startswith("Solve the following competitive programming problem in ") and "\n\n" in raw_msg:
                        raw_q = raw_msg.split("\n\n", 1)[1]
                    else:
                        raw_q = raw_msg
                    cf.write(
                        json.dumps(
                            {
                                "id": rec["id"],
                                "question_id": rec["problem_id"],
                                "lang": rec["lang"],
                                "question": raw_q,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            _log_stage(f"Wrote OCR-2 hydrated cache ({len(ocr2_hydrated)} rows) to {cache_path}")
        except OSError as exc:
            print(f"[curate_prompts] Warning: could not write OCR-2 hydrated cache {cache_path}: {exc}", flush=True)

    meta["ocr2_hydration"] = ocr2_stats
    for rec in ocr2_hydrated:
        if rec["lang"] == "cpp":
            pools["ocr2_cpp"].append(rec)
        else:
            pools["ocr2_python"].append(rec)
    del ocr2_hydrated
    gc.collect()
    _log_stage(
        f"Hydrated OCR-2: python={len(pools['ocr2_python'])} cpp={len(pools['ocr2_cpp'])} "
        f"hit_rate={ocr2_stats['hit_rate']:.4f} unique={ocr2_stats['unique_problems']}",
        heartbeat_path=heartbeat_path,
        status="loading_magicoder",
        progress_pct=42.0,
    )

    # 3. ise-uiuc/Magicoder-OSS-Instruct-75K
    mag_cap = int(target_total * 0.50)
    mag_ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True, token=hf_token)
    for idx, row in enumerate(mag_ds):
        problem = str(row.get("problem") or row.get("instruction") or "").strip()
        if not problem:
            continue
        pools["magicoder"].append(
            {
                "id": f"magicoder_{idx:06d}",
                "source": "magicoder_oss_75k",
                "lang": str(row.get("lang") or "mixed").lower(),
                "num_turns": 1,
                "messages": [{"role": "user", "content": problem}],
            }
        )
        if len(pools["magicoder"]) >= mag_cap:
            break
    del mag_ds
    _release_arrow_memory()
    _log_stage(
        f"Loaded Magicoder: rows={len(pools['magicoder'])}",
        heartbeat_path=heartbeat_path,
        status="loading_codefeedback",
        progress_pct=47.0,
    )

    # 4. m-a-p/Code-Feedback (multi-turn coding/debugging)
    mt_cap = int(target_total * 0.50)
    cf_ds = load_dataset("m-a-p/Code-Feedback", split="train", streaming=True, token=hf_token)
    for idx, row in enumerate(cf_ds):
        msgs = _extract_user_only_messages(row.get("messages") or row.get("conversations") or [])
        if len(msgs) < 2:
            continue
        pools["multiturn"].append(
            {
                "id": f"codefeedback_{idx:06d}",
                "source": "code_feedback",
                "lang": str(row.get("lang") or "mixed").lower(),
                "num_turns": len(msgs),
                "messages": msgs,
            }
        )
        if len(pools["multiturn"]) >= mt_cap:
            break
    del cf_ds
    _release_arrow_memory()
    _log_stage(f"Loaded Code-Feedback: total_multiturn={len(pools['multiturn'])}")

    return dict(pools), meta


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            # Strip internal problem_id from final schema while preserving unified fields
            clean = {
                "id": rec["id"],
                "source": rec["source"],
                "lang": rec.get("lang", "mixed"),
                "num_turns": len(rec["messages"]),
                "messages": rec["messages"],
            }
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")


def _assert_zero_assistant_or_system(records: list[dict[str, Any]]) -> int:
    bad = 0
    for rec in records:
        for m in rec.get("messages", []):
            if m.get("role") != "user":
                bad += 1
    return bad


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1 CPU prompt curation & zero-hit decontamination.")
    parser.add_argument("--drive-root", type=Path, default=DRIVE_ROOT, help="Persistent Drive experiment root.")
    parser.add_argument("--target-total", type=int, default=100_000, help="Total training prompts to sample.")
    parser.add_argument("--heldout-size", type=int, default=200, help="Carved-out multi-turn held-out set size.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed.")
    parser.add_argument("--ocr2-hydration-script", type=Path, default=None, help="Optional path to OCR-2 prepare_questions.py.")
    parser.add_argument("--ocr2-hydrated-cache", type=Path, default=None, help="Optional pre-hydrated OCR-2 JSONL file.")
    parser.add_argument(
        "--ocr2-min-hit-rate",
        type=float,
        default=0.90,
        help="Minimum acceptable OpenCodeReasoning-2 upstream hydration hit rate (default: 0.90).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run small offline dry-run without HF downloads.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rng = random.Random(args.seed)
    heartbeat_path = LOCAL_LOGS / "stage1_heartbeat.json"

    target_total = 200 if args.dry_run else args.target_total
    heldout_size = min(20, args.heldout_size) if args.dry_run else args.heldout_size

    hf_token: str | None = None
    if not args.dry_run:
        hf_token = load_hf_token("HF_TOKEN")

    _log_stage(
        "Loading eval decontamination corpus (HumanEval+, MBPP+, LiveCodeBench release_v6)...",
        heartbeat_path=heartbeat_path,
        status="loading_eval_corpus",
        progress_pct=5.0,
    )
    eval_texts, markers, eval_counts = _load_eval_contamination_corpus(hf_token, dry_run=args.dry_run)
    eval_index = build_contamination_index(
        eval_texts,
        ngram_size=13,
        num_perm=128,
        jaccard_threshold=0.70,
        titles_or_entrypoints=markers,
    )
    del eval_texts, markers
    gc.collect()
    _log_stage(f"Built eval contamination index: {eval_counts}")

    pools, source_meta = _load_sources(
        hf_token=hf_token,
        target_total=target_total,
        ocr2_hydration_script=args.ocr2_hydration_script,
        ocr2_hydrated_cache=args.ocr2_hydrated_cache,
        dry_run=args.dry_run,
        heartbeat_path=heartbeat_path,
        ocr2_min_hit_rate=args.ocr2_min_hit_rate,
    )

    # Combine all pools for strict pre-sampling cross-source dedup & eval decontam
    all_candidates: list[dict[str, Any]] = []
    for bucket, recs in pools.items():
        for r in recs:
            r["_bucket"] = bucket
            all_candidates.append(r)
    del pools
    gc.collect()

    _log_stage(
        f"Deduplicating {len(all_candidates)} candidate records...",
        heartbeat_path=heartbeat_path,
        status="deduplicating",
        progress_pct=55.0,
    )
    sig_cache: dict[str, Any] = {}
    deduped, dedup_stats = deduplicate_records(
        all_candidates,
        jaccard_threshold=0.85,
        num_perm=128,
        sig_cache=sig_cache,
    )
    del all_candidates
    gc.collect()

    _log_stage(
        f"Decontaminating {len(deduped)} deduped records (dropped={dedup_stats['input_count'] - dedup_stats['kept_count']})...",
        heartbeat_path=heartbeat_path,
        status="decontaminating",
        progress_pct=70.0,
    )
    clean_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    decontam_drops: dict[str, int] = defaultdict(int)
    total_deduped = len(deduped)
    for idx, rec in enumerate(deduped):
        if idx > 0 and idx % 25_000 == 0:
            kept_so_far = sum(len(v) for v in clean_by_bucket.values())
            _log_stage(
                f"Decontam progress: {idx}/{total_deduped} kept={kept_so_far} "
                f"dropped={sum(decontam_drops.values())}"
            )
        _, full_text = _record_user_text(rec)
        rec_id = str(rec.get("id", ""))
        hit, reason = check_contaminated(
            full_text,
            eval_index,
            precomputed_sig=sig_cache.get(rec_id),
        )
        if hit:
            decontam_drops[reason or "unknown"] += 1
            sig_cache.pop(rec_id, None)
            continue
        clean_by_bucket[rec["_bucket"]].append(rec)
    del deduped
    gc.collect()

    # Carve out heldout_multiturn_200.jsonl from clean multi-turn pool BEFORE train sampling
    mt_pool = clean_by_bucket["multiturn"]
    rng.shuffle(mt_pool)
    if len(mt_pool) < heldout_size:
        raise RuntimeError(f"Insufficient clean multi-turn dialogues ({len(mt_pool)}) for heldout_size={heldout_size}")
    heldout_records = mt_pool[:heldout_size]
    mt_train_pool = mt_pool[heldout_size:]
    clean_by_bucket["multiturn"] = mt_train_pool

    # Build held-out contamination index and verify zero train overlap
    heldout_texts = [_record_user_text(r)[1] for r in heldout_records]
    heldout_index = build_contamination_index(heldout_texts, ngram_size=13, num_perm=128, jaccard_threshold=0.70)

    # Locked stratified blend quotas: 35% Nemotron, 20% OCR-2 (10% py + 10% cpp), 25% Magicoder, 20% Multi-turn
    quotas = {
        "nemotron_v2": int(round(target_total * 0.35)),
        "ocr2_python": int(round(target_total * 0.10)),
        "ocr2_cpp": int(round(target_total * 0.10)),
        "magicoder": int(round(target_total * 0.25)),
        "multiturn": target_total
        - int(round(target_total * 0.35))
        - int(round(target_total * 0.10))
        - int(round(target_total * 0.10))
        - int(round(target_total * 0.25)),
    }

    train_records: list[dict[str, Any]] = []
    actual_counts: dict[str, int] = {}
    for bucket, quota in quotas.items():
        bucket_recs = clean_by_bucket.get(bucket, [])
        rng.shuffle(bucket_recs)
        chosen: list[dict[str, Any]] = []
        for rec in bucket_recs:
            if len(chosen) >= quota:
                break
            _, full_text = _record_user_text(rec)
            rec_id = str(rec.get("id", ""))
            hit_ho, _ = check_contaminated(
                full_text,
                heldout_index,
                precomputed_sig=sig_cache.get(rec_id),
            )
            if hit_ho:
                decontam_drops["heldout_overlap"] += 1
                continue
            chosen.append(rec)
        actual_counts[bucket] = len(chosen)
        train_records.extend(chosen)

    del clean_by_bucket
    rng.shuffle(train_records)

    # Final Gate G1.1 Verification Audit (re-verify 0 hits across eval + heldout)
    _log_stage(
        f"Verifying Gate G1.1 on {len(train_records)} train + {len(heldout_records)} heldout records...",
        heartbeat_path=heartbeat_path,
        status="verifying_g1_1",
        progress_pct=85.0,
    )
    post_eval_hits = 0
    post_heldout_hits = 0
    ocr2_placeholders = 0
    ocr2_pids_seen: set[str] = set()
    ocr2_cross_split_dups = 0

    for idx, rec in enumerate(train_records):
        if idx > 0 and idx % 25_000 == 0:
            _log_stage(f"Gate G1.1 audit progress: {idx}/{len(train_records)}")
        _, full_text = _record_user_text(rec)
        rec_id = str(rec.get("id", ""))
        rec_sig = sig_cache.get(rec_id)
        hit_e, _ = check_contaminated(full_text, eval_index, precomputed_sig=rec_sig)
        if hit_e:
            post_eval_hits += 1
        hit_h, _ = check_contaminated(full_text, heldout_index, precomputed_sig=rec_sig)
        if hit_h:
            post_heldout_hits += 1
        if rec.get("source") == "opencodereasoning2":
            if _is_placeholder_question(full_text):
                ocr2_placeholders += 1
            pid = rec.get("problem_id")
            if pid in ocr2_pids_seen:
                ocr2_cross_split_dups += 1
            elif pid is not None:
                ocr2_pids_seen.add(pid)

    del sig_cache
    gc.collect()

    residual_non_user = _assert_zero_assistant_or_system(train_records) + _assert_zero_assistant_or_system(heldout_records)

    audit = {
        "gate": "G1.1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": args.dry_run,
        "seed": args.seed,
        "target_total": target_total,
        "actual_train_total": len(train_records),
        "actual_heldout_total": len(heldout_records),
        "quotas": quotas,
        "actual_counts_by_bucket": actual_counts,
        "eval_corpus_counts": eval_counts,
        "dedup_stats": dedup_stats,
        "decontam_drops_by_reason": dict(decontam_drops),
        "source_meta": source_meta,
        "post_audit_verification": {
            "eval_contamination_hits": post_eval_hits,
            "heldout_contamination_hits": post_heldout_hits,
            "residual_non_user_messages": residual_non_user,
            "ocr2_placeholder_questions": ocr2_placeholders,
            "ocr2_cross_split_dup_problem_ids": ocr2_cross_split_dups,
        },
    }
    audit["passed"] = (
        post_eval_hits == 0
        and post_heldout_hits == 0
        and residual_non_user == 0
        and ocr2_placeholders == 0
        and ocr2_cross_split_dups == 0
    )

    # Atomic sync to Drive
    _log_stage(
        f"Writing outputs and syncing to {args.drive_root / 'data'}...",
        heartbeat_path=heartbeat_path,
        status="writing_outputs",
        progress_pct=92.0,
    )
    local_stage_dir = Path(tempfile.mkdtemp(prefix="stage1_out_", dir=str(LOCAL_WORK) if LOCAL_WORK.exists() else None))
    drive_data_dir = args.drive_root / "data"
    try:
        train_local = local_stage_dir / "coding_prompts_100k.jsonl"
        heldout_local = local_stage_dir / "heldout_multiturn_200.jsonl"
        audit_local = local_stage_dir / "stage1_decontam_audit.json"

        _write_jsonl(train_local, train_records)
        _write_jsonl(heldout_local, heldout_records)
        audit_local.write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")

        atomic_sync_file_to_drive(train_local, drive_data_dir / train_local.name)
        atomic_sync_file_to_drive(heldout_local, drive_data_dir / heldout_local.name)
        atomic_sync_file_to_drive(audit_local, drive_data_dir / audit_local.name)
    finally:
        import shutil

        shutil.rmtree(local_stage_dir, ignore_errors=True)

    write_heartbeat(
        heartbeat_path,
        {
            "pid": os.getpid(),
            "status": "completed" if audit["passed"] else "failed_gate_g1_1",
            "progress_pct": 100.0,
            "train_count": len(train_records),
            "heldout_count": len(heldout_records),
        },
    )
    print(f"[curate_prompts] Gate G1.1 passed={audit['passed']} train={len(train_records)} heldout={len(heldout_records)}", flush=True)
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
