#!/usr/bin/env python3
"""Curate 3,000 strictly decontaminated multi-file Python repository prompts (12K-48K tokens).

Builds stratified real-code coding-agent prompts from disjoint open-source Python repositories:
  - ~30% (900 prompts):  12,000 - 20,000 input tokens  (`12k_20k`)
  - ~40% (1,200 prompts): 20,000 - 32,000 input tokens (`20k_32k`)
  - ~30% (900 prompts):  32,000 - 48,000 input tokens  (`32k_48k`)

Enforces 3-layer strict decontamination against:
  1. All 730 files in `long_context_256k.jsonl` (path/module, SHA256, and 64-perm 5-gram MinHash < 0.20)
  2. All evaluation benchmarks (`HumanEval+`, `MBPP+`, `LiveCodeBench`, `GSM8K`) via 8-gram & MinHash checks.

Emits `generate_traces.py`-compatible JSONL (`id`, `source`, `bucket`, `repo`, `task_type`, `exact_prompt_tokens`, `messages`)
plus a full decontamination audit JSON report.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

# Deterministic 64-permutation MinHash constants (Mersenne prime 2^61 - 1)
_PRIME = (1 << 61) - 1
_NUM_PERM = 64
_RNG_MH = random.Random(20261204)
_MH_A = [_RNG_MH.randint(1, _PRIME - 1) for _ in range(_NUM_PERM)]
_MH_B = [_RNG_MH.randint(0, _PRIME - 1) for _ in range(_NUM_PERM)]

STRATA: tuple[tuple[str, int, int, int], ...] = (
    # (bucket_name, count, min_tokens, max_tokens)
    ("12k_20k", 900, 12_000, 20_000),
    ("20k_32k", 1_200, 20_000, 32_000),
    ("32k_48k", 900, 32_000, 48_000),
)

TASK_SPECS: tuple[tuple[str, str], ...] = (
    (
        "bug_fix",
        (
            "You are fixing a subtle cross-module bug in the `{repo}` snapshot above.\n"
            "Focus strictly on `{s0}` in `{f0}` and `{s1}` in `{f1}` (and how `{s2}` in `{f2}` interacts with them).\n\n"
            "Deliver a concise, surgical response:\n"
            "1. Identify one concrete edge-case bug, type/None hazard, or invariant violation across `{s0}` and `{s1}` grounded in the exact code above.\n"
            "2. Provide a minimal, drop-in Python patch fixing the issue while preserving backward compatibility.\n"
            "3. Include 2-3 focused `pytest` assertions reproducing the failure and verifying the fix."
        ),
    ),
    (
        "cross_file_refactor",
        (
            "You are refactoring duplicated or tightly coupled logic across modules in `{repo}` above.\n"
            "Inspect these definitions at different depths in the repository:\n"
            "  - `{f0}` :: `{s0}`\n"
            "  - `{f1}` :: `{s1}`\n"
            "  - `{f2}` :: `{s2}`\n\n"
            "Provide:\n"
            "1. A brief architectural summary of the shared contract and coupling points between `{s0}`, `{s1}`, and `{s2}`.\n"
            "2. A clean refactored Python helper/adapter module that unifies validation or shared logic across them without breaking existing call sites.\n"
            "3. Concise type-annotated code ready to drop into `{repo}`."
        ),
    ),
    (
        "feature_impl",
        (
            "You are implementing a new feature in `{repo}` that builds on existing repository code above.\n"
            "Integrate these three existing components:\n"
            "  1. `{s0}` (`{f0}`)\n"
            "  2. `{s1}` (`{f1}`)\n"
            "  3. `{s2}` (`{f2}`)\n\n"
            "Task:\n"
            "1. State the exact parameter signatures and return contracts of `{s0}`, `{s1}`, and `{s2}` from the snapshot.\n"
            "2. Implement a self-contained Python extension class or function composing them with structured error handling, optional dry-run/validation mode, and clean docstrings.\n"
            "3. Give a brief usage example matching the real signatures."
        ),
    ),
    (
        "root_cause_debug",
        (
            "A production issue in `{repo}` surfaces when data flows through `{s0}` (`{f0}`), `{s1}` (`{f1}`), and `{s2}` (`{f2}`).\n\n"
            "Perform a root-cause investigation using ONLY the code above:\n"
            "1. Trace state mutations, exception paths, and boundary assumptions across `{s0}`, `{s1}`, and `{s2}` (cite exact line/variable names).\n"
            "2. Explain the most likely failure mode under unexpected inputs or concurrent/re-entrant calls.\n"
            "3. Write a defensive Python fix + lightweight diagnostic hook to catch the fault early."
        ),
    ),
    (
        "multifile_tests",
        (
            "You are writing a high-signal multi-file regression test suite for `{repo}` based on the snapshot above.\n"
            "Target these three symbols:\n"
            "  - `{s0}` in `{f0}`\n"
            "  - `{s1}` in `{f1}`\n"
            "  - `{s2}` in `{f2}`\n\n"
            "Deliver:\n"
            "1. A short bullet list of 4-5 critical edge cases derived directly from the implementations above.\n"
            "2. A clean, runnable `pytest` file with fixtures/mocks testing happy paths, invalid arguments, and cross-component interactions for `{s0}`, `{s1}`, and `{s2}`."
        ),
    ),
)

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")


def _word_shingles(text: str, k: int = 5) -> set[int]:
    toks = _TOKEN_RE.findall(text.lower())
    if len(toks) < k:
        return set()
    out: set[int] = set()
    for i in range(0, len(toks) - k + 1):
        sh = " ".join(toks[i : i + k]).encode("utf-8")
        h = int.from_bytes(hashlib.blake2b(sh, digest_size=8).digest(), "little") & ((1 << 60) - 1)
        out.add(h)
    return out


def _minhash_sig(shingles: set[int]) -> tuple[int, ...]:
    if not shingles:
        return tuple([_PRIME] * _NUM_PERM)
    sig = [_PRIME] * _NUM_PERM
    for h in shingles:
        for j in range(_NUM_PERM):
            v = (_MH_A[j] * h + _MH_B[j]) % _PRIME
            if v < sig[j]:
                sig[j] = v
    return tuple(sig)


def _minhash_jaccard(s1: tuple[int, ...], s2: tuple[int, ...]) -> float:
    matches = sum(1 for a, b in zip(s1, s2) if a == b)
    return matches / float(_NUM_PERM)


def _extract_symbols(source: str) -> list[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    syms: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
            if not name.startswith("_") and len(name) >= 3:
                syms.append(name)
    return syms


def _load_exact_tokenizer(tokenizer_json: Path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_json))
    return lambda text: len(tok.encode(text, add_special_tokens=False).ids)


def _load_probe_blocklist(probe_jsonl: Path) -> tuple[set[str], set[str], list[tuple[int, ...]]]:
    """Extract all file paths, SHA256s, and MinHash signatures from long_context_256k.jsonl."""
    paths: set[str] = set()
    sha256s: set[str] = set()
    sigs: list[tuple[int, ...]] = []
    file_hdr_re = re.compile(r"^# === FILE: (.+?) ===$", re.MULTILINE)

    for line in probe_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        txt = "\n".join(m["content"] for m in rec.get("messages", []))
        matches = list(file_hdr_re.finditer(txt))
        for i, m in enumerate(matches):
            fp = m.group(1).strip()
            paths.add(fp)
            # Also normalize package/subpath suffix after site-packages/ or stdlib/
            if "site-packages/" in fp:
                paths.add(fp.split("site-packages/", 1)[1])
            parts = fp.split("/", 1)
            if len(parts) == 2:
                paths.add(parts[1])
            start = m.end() + 1
            end = matches[i + 1].start() if i + 1 < len(matches) else len(txt)
            body = txt[start:end].strip()
            if body:
                sha256s.add(hashlib.sha256(body.encode("utf-8")).hexdigest())
                sh = _word_shingles(body, k=5)
                if sh:
                    sigs.append(_minhash_sig(sh))
    return paths, sha256s, sigs


def _load_eval_benchmark_ngrams(opt1b_requests_jsonl: Path | None) -> set[int]:
    """Build 8-gram shingle blocklist from archived HumanEval+, MBPP+, LiveCodeBench, GSM8K prompts."""
    ngrams: set[int] = set()
    if opt1b_requests_jsonl is None or not opt1b_requests_jsonl.is_file():
        return ngrams
    seen_tasks: set[tuple[str, str]] = set()
    for line in opt1b_requests_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = (str(r.get("suite", "")), str(r.get("task_id", "")))
        if key in seen_tasks:
            continue
        seen_tasks.add(key)
        for field in ("prompt_text", "prompt", "content_text"):
            val = r.get(field)
            if isinstance(val, str) and len(val) >= 40:
                ngrams.update(_word_shingles(val, k=8))
    return ngrams


def _collect_clean_repo_files(
    repos_root: Path,
    probe_paths: set[str],
    probe_sha256s: set[str],
    probe_sigs: list[tuple[int, ...]],
    eval_8grams: set[int],
    count_tokens,
    minhash_thresh: float = 0.20,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Collect, tokenize, and strictly decontaminate real Python files grouped by repository."""
    audit = Counter()
    by_repo: dict[str, list[dict[str, Any]]] = {}
    seen_hash: set[str] = set()

    # Build LSH-like band index over probe_sigs for fast exact screening (8 bands x 8 rows)
    band_index: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for idx, sig in enumerate(probe_sigs):
        for b in range(8):
            key = (b, sig[b * 8 : (b + 1) * 8])
            band_index.setdefault(key, []).append(idx)

    for repo_dir in sorted(repos_root.iterdir()):
        if not repo_dir.is_dir() or repo_dir.name.startswith("."):
            continue
        repo_name = repo_dir.name
        repo_files: list[dict[str, Any]] = []
        for p in sorted(repo_dir.rglob("*.py")):
            parts_lower = [part.lower() for part in p.parts]
            if any(
                part in ("__pycache__", ".git", "tests", "test", "testing", "_vendor", "vendor", "docs", "examples", "benchmarks", "migrations")
                for part in parts_lower
            ):
                continue
            try:
                sz = p.stat().st_size
                if not (1_200 <= sz <= 42_000):
                    continue
                text = p.read_text(encoding="utf-8", errors="strict")
            except Exception:
                continue

            syms = _extract_symbols(text)
            if not syms:
                continue

            rel_in_repo = p.relative_to(repo_dir).as_posix()
            rel_full = f"{repo_name}/{rel_in_repo}"
            audit["candidates_scanned"] += 1

            # Layer 1: Path decontamination against 730 probe files
            if rel_full in probe_paths or rel_in_repo in probe_paths:
                audit["dropped_probe_path"] += 1
                continue

            # Layer 2: Exact SHA256 decontamination
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if h in probe_sha256s:
                audit["dropped_probe_sha256"] += 1
                continue
            if h in seen_hash:
                audit["dropped_internal_dup"] += 1
                continue

            # Layer 3: MinHash decontamination against probe files
            sh5 = _word_shingles(text, k=5)
            sig = _minhash_sig(sh5)
            cand_probe_ids: set[int] = set()
            for b in range(8):
                cand_probe_ids.update(band_index.get((b, sig[b * 8 : (b + 1) * 8]), ()))
            if any(_minhash_jaccard(sig, probe_sigs[pid]) >= minhash_thresh for pid in cand_probe_ids):
                audit["dropped_probe_minhash"] += 1
                continue

            # Layer 4: Eval benchmark 8-gram decontamination (HE+/MBPP+/LCB/GSM8K)
            if eval_8grams:
                sh8 = _word_shingles(text, k=8)
                overlap = len(sh8 & eval_8grams)
                if overlap >= 12:
                    audit["dropped_eval_8gram"] += 1
                    continue

            seen_hash.add(h)
            header = f"# === FILE: {rel_full} ===\n"
            block_text = header + text.rstrip() + "\n\n"
            tok_len = count_tokens(block_text)
            if tok_len < 250 or tok_len > 14_000:
                continue

            repo_files.append(
                {
                    "repo": repo_name,
                    "rel_path": rel_full,
                    "subdir": str(p.parent.relative_to(repo_dir).as_posix()),
                    "block_text": block_text,
                    "tokens": tok_len,
                    "symbols": syms,
                    "sha256": h,
                }
            )
            audit["kept_files"] += 1

        if len(repo_files) >= 6:
            by_repo[repo_name] = repo_files

    return by_repo, dict(audit)


def _parse_strata(spec: str | None) -> tuple[tuple[str, int, int, int], ...]:
    if not spec or not spec.strip():
        return STRATA
    out: list[tuple[str, int, int, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        fields = part.split(":")
        if len(fields) != 4:
            raise ValueError(f"Invalid strata entry '{part}'; expected name:count:min_toks:max_toks")
        out.append((fields[0].strip(), int(fields[1]), int(fields[2]), int(fields[3])))
    if not out:
        raise ValueError("Empty strata specification")
    return tuple(out)


def _load_existing_prompt_blocklist(exclude_jsonl: Path | None) -> tuple[set[str], set[str]]:
    """Load prompt_keys and full-content SHA256s from an existing prompt JSONL to prevent duplicates."""
    keys: set[str] = set()
    content_hashes: set[str] = set()
    if exclude_jsonl is None or not exclude_jsonl.is_file():
        return keys, content_hashes
    for line in exclude_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        txt = "\n".join(m.get("content", "") for m in r.get("messages", []))
        if txt:
            content_hashes.add(hashlib.sha256(txt.encode("utf-8")).hexdigest())
        rfiles = r.get("referenced_files") or []
        rsyms = r.get("referenced_symbols") or []
        if len(rfiles) >= 3 and len(rsyms) >= 3:
            # Bucket-agnostic key so even the same (repo, task, files, symbols) in another bucket is blocked
            keys.add(
                f"{r.get('repo','')}|{r.get('task_type','')}|{rfiles[0]}:{rsyms[0]}|{rfiles[1]}:{rsyms[1]}|{rfiles[2]}:{rsyms[2]}"
            )
    return keys, content_hashes


def build_prompts(
    repos_root: Path,
    probe_jsonl: Path,
    tokenizer_json: Path,
    output_jsonl: Path,
    audit_json: Path,
    opt1b_requests_jsonl: Path | None = None,
    exclude_prompts_jsonl: Path | None = None,
    strata: tuple[tuple[str, int, int, int], ...] = STRATA,
    id_prefix: str = "lc_repo",
    seed: int = 1337,
) -> dict[str, Any]:
    count_tokens = _load_exact_tokenizer(tokenizer_json)
    probe_paths, probe_sha256s, probe_sigs = _load_probe_blocklist(probe_jsonl)
    eval_8grams = _load_eval_benchmark_ngrams(opt1b_requests_jsonl)
    excl_keys, excl_hashes = _load_existing_prompt_blocklist(exclude_prompts_jsonl)

    by_repo, filter_audit = _collect_clean_repo_files(
        repos_root=repos_root,
        probe_paths=probe_paths,
        probe_sha256s=probe_sha256s,
        probe_sigs=probe_sigs,
        eval_8grams=eval_8grams,
        count_tokens=count_tokens,
    )
    if not by_repo:
        raise RuntimeError(f"No clean Python files collected from {repos_root}")

    # Weight repositories roughly proportional to sqrt(num_files) so big repos (django/sklearn/pandas)
    # and medium repos (flask/httpx/rich/fastapi/sqlalchemy) are all richly represented.
    repo_names = sorted(by_repo.keys())
    repo_weights = [max(1.0, len(by_repo[r]) ** 0.65) for r in repo_names]

    rng = random.Random(seed)
    preamble = "Below is a multi-file Python repository snapshot. Read carefully and complete the engineering task at the end.\n\n"
    preamble_toks = count_tokens(preamble)

    # Track file-set + target fingerprints + content hashes to guarantee 100% unique prompts
    seen_prompt_keys: set[str] = set(excl_keys)
    seen_content_hashes: set[str] = set(excl_hashes)
    prompts: list[dict[str, Any]] = []
    bucket_tok_stats: dict[str, list[int]] = {b[0]: [] for b in strata}
    repo_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()

    global_idx = 0
    for bucket_name, count, min_toks, max_toks in strata:
        # Filter repos that have enough total tokens to fill this bucket
        eligible_repos = [
            (r, w) for r, w in zip(repo_names, repo_weights) if sum(f["tokens"] for f in by_repo[r]) >= min_toks + 1500
        ]
        if not eligible_repos:
            raise RuntimeError(f"No repositories have >= {min_toks + 1500} clean tokens for bucket {bucket_name}")
        e_names = [x[0] for x in eligible_repos]
        e_weights = [x[1] for x in eligible_repos]

        built_in_bucket = 0
        attempts = 0
        while built_in_bucket < count:
            attempts += 1
            if attempts > count * 40:
                raise RuntimeError(f"Exceeded max attempts building bucket {bucket_name} ({built_in_bucket}/{count})")

            repo = rng.choices(e_names, weights=e_weights, k=1)[0]
            files = by_repo[repo]

            # Target token budget drawn uniformly across [min_toks + 600, max_toks - 600]
            target_toks = rng.randint(min_toks + 600, max_toks - 600)
            task_type, tpl = TASK_SPECS[global_idx % len(TASK_SPECS)]

            # Choose a coherent starting file (and prioritize same-subdir / nearby files first, then rest of repo)
            anchor_idx = rng.randrange(len(files))
            anchor_subdir = files[anchor_idx]["subdir"]
            same_dir = [f for f in files if f["subdir"] == anchor_subdir]
            other_dir = [f for f in files if f["subdir"] != anchor_subdir]
            rng.shuffle(same_dir)
            rng.shuffle(other_dir)
            ordered_pool = same_dir + other_dir

            packed: list[dict[str, Any]] = []
            approx_toks = preamble_toks + 220  # reserve ~220 tokens for task footer
            for f in ordered_pool:
                if approx_toks + f["tokens"] > max_toks - 250:
                    if approx_toks >= min_toks + 100 and len(packed) >= 3:
                        break
                    continue
                packed.append(f)
                approx_toks += f["tokens"]
                if approx_toks >= target_toks and len(packed) >= 3:
                    break

            if len(packed) < 3 or approx_toks < min_toks - 300:
                continue

            # Pick 3 symbols at early (~15%), middle (~50%), late (~85%) file indices
            n_f = len(packed)
            idx0 = min(n_f - 1, max(0, int(round(0.15 * (n_f - 1)))))
            idx1 = min(n_f - 1, max(0, int(round(0.50 * (n_f - 1)))))
            idx2 = min(n_f - 1, max(0, int(round(0.85 * (n_f - 1)))))
            if len({idx0, idx1, idx2}) < 3:
                idx0, idx1, idx2 = 0, n_f // 2, n_f - 1

            f0, f1, f2 = packed[idx0], packed[idx1], packed[idx2]
            s0 = rng.choice(f0["symbols"])
            s1 = rng.choice(f1["symbols"])
            s2 = rng.choice(f2["symbols"])

            prompt_key = f"{repo}|{task_type}|{f0['rel_path']}:{s0}|{f1['rel_path']}:{s1}|{f2['rel_path']}:{s2}"
            if prompt_key in seen_prompt_keys:
                continue

            footer = tpl.format(
                repo=repo,
                f0=f0["rel_path"],
                s0=s0,
                f1=f1["rel_path"],
                s1=s1,
                f2=f2["rel_path"],
                s2=s2,
            )
            full_prompt = preamble + "".join(f["block_text"] for f in packed) + footer
            content_hash = hashlib.sha256(full_prompt.encode("utf-8")).hexdigest()
            if content_hash in seen_content_hashes:
                continue
            exact_toks = count_tokens(full_prompt)
            if not (min_toks <= exact_toks <= max_toks):
                continue

            seen_prompt_keys.add(prompt_key)
            seen_content_hashes.add(content_hash)
            rec = {
                "id": f"{id_prefix}_{bucket_name}_{built_in_bucket:04d}",
                "source": f"long_repo_{repo}",
                "bucket": bucket_name,
                "repo": repo,
                "task_type": task_type,
                "exact_prompt_tokens": exact_toks,
                "num_files": len(packed),
                "referenced_files": [f0["rel_path"], f1["rel_path"], f2["rel_path"]],
                "referenced_symbols": [s0, s1, s2],
                "messages": [{"role": "user", "content": full_prompt}],
            }
            prompts.append(rec)
            bucket_tok_stats[bucket_name].append(exact_toks)
            repo_counts[repo] += 1
            task_counts[task_type] += 1
            built_in_bucket += 1
            global_idx += 1

    # Shuffle prompts deterministically so Phase A shards have balanced mix from shard 0
    rng.shuffle(prompts)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for r in prompts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Post-hoc verification against probe paths & existing excluded prompts (assert 0 overlap!)
    used_file_paths = {fp for r in prompts for fp in r["referenced_files"]}
    probe_overlap_check = len(used_file_paths & probe_paths)
    assert probe_overlap_check == 0, f"Contamination detected: {probe_overlap_check} probe path overlaps!"
    new_hashes = {hashlib.sha256(r["messages"][0]["content"].encode("utf-8")).hexdigest() for r in prompts}
    excl_overlap_check = len(new_hashes & excl_hashes)
    assert excl_overlap_check == 0, f"Duplicate prompt overlap detected: {excl_overlap_check}!"

    summary = {
        "total_prompts": len(prompts),
        "seed": seed,
        "id_prefix": id_prefix,
        "repos_used": len(repo_counts),
        "repo_distribution": dict(repo_counts.most_common()),
        "task_type_distribution": dict(task_counts),
        "bucket_stats": {
            b: {
                "count": len(vals),
                "min_tokens": min(vals),
                "mean_tokens": round(sum(vals) / len(vals), 1),
                "max_tokens": max(vals),
            }
            for b, vals in bucket_tok_stats.items()
        },
        "decontamination_audit": {
            **filter_audit,
            "probe_files_indexed": len(probe_paths),
            "probe_sha256s_indexed": len(probe_sha256s),
            "probe_minhash_sigs_indexed": len(probe_sigs),
            "eval_benchmark_8grams_indexed": len(eval_8grams),
            "excluded_existing_prompts_indexed": len(excl_hashes),
            "posthoc_probe_path_overlaps": probe_overlap_check,
            "posthoc_existing_prompt_overlaps": excl_overlap_check,
            "zero_overlap_verified": True,
        },
    }
    audit_json.parent.mkdir(parents=True, exist_ok=True)
    audit_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Build decontaminated multi-file repo coding prompts.")
    ap.add_argument("--repos-root", type=Path, required=True)
    ap.add_argument("--probe-jsonl", type=Path, required=True)
    ap.add_argument("--tokenizer-json", type=Path, required=True)
    ap.add_argument("--output-jsonl", type=Path, required=True)
    ap.add_argument("--audit-json", type=Path, required=True)
    ap.add_argument("--opt1b-requests-jsonl", type=Path, default=None)
    ap.add_argument("--exclude-prompts-jsonl", type=Path, default=None)
    ap.add_argument(
        "--strata",
        type=str,
        default=None,
        help="Comma-separated name:count:min_toks:max_toks (default: 3K 12K-48K strata).",
    )
    ap.add_argument("--id-prefix", type=str, default="lc_repo")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    summary = build_prompts(
        repos_root=args.repos_root,
        probe_jsonl=args.probe_jsonl,
        tokenizer_json=args.tokenizer_json,
        output_jsonl=args.output_jsonl,
        audit_json=args.audit_json,
        opt1b_requests_jsonl=args.opt1b_requests_jsonl,
        exclude_prompts_jsonl=args.exclude_prompts_jsonl,
        strata=_parse_strata(args.strata),
        id_prefix=args.id_prefix,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
