#!/usr/bin/env python3
"""Build a deterministic, zero-repetition real-code long-context probe set (32K-240K tokens).

Packs 100% unique, mutually disjoint real Python repository source files (stdlib +
scientific/ML libraries + project source) into 20 coding-agent prompts across 4
exact token-length buckets:
  - 32k  (5 prompts, target ~32,000 tokens, range 30,000-34,000)
  - 64k  (5 prompts, target ~64,000 tokens, range 62,000-66,000)
  - 128k (5 prompts, target ~128,000 tokens, range 126,000-130,000)
  - 230k (5 prompts, target ~230,000 tokens, range 220,000-240,000)

Each prompt parses real top-level functions/classes via Python's ``ast`` at early
(~15%), middle (~50%), and late (~85%) depths of the packed codebase and asks a
concrete multi-file coding-agent task (refactor, edge-case hardening, or
integration wrapper + unit tests) referencing those exact symbols and files.

Zero repeated filler text and zero cross-prompt file reuse (preventing artificial
prefix-cache hits across prompts).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import sys
import sysconfig
from pathlib import Path
from typing import Any


BUCKETS: tuple[tuple[str, int, int, int, int], ...] = (
    # (name, count, target_tokens, min_tokens, max_tokens)
    ("32k", 5, 32_000, 30_000, 34_000),
    ("64k", 5, 64_000, 62_000, 66_000),
    ("128k", 5, 128_000, 126_000, 130_000),
    ("230k", 5, 230_000, 220_000, 240_000),
)

TASK_TEMPLATES: tuple[str, ...] = (
    (
        "You are a senior Python software engineer auditing the multi-file repository snapshot above.\n"
        "Inspect these three components located at different depths in the repository:\n"
        "  1. Early module `{f0}` — symbol `{s0}`\n"
        "  2. Middle module `{f1}` — symbol `{s1}`\n"
        "  3. Late module `{f2}` — symbol `{s2}`\n\n"
        "Tasks:\n"
        "1. Briefly explain the exact signature, responsibilities, and failure/edge-case modes of `{s0}`, `{s1}`, and `{s2}` based strictly on the code above.\n"
        "2. Write a clean, self-contained Python adapter module (`repo_diagnostics.py`) that defines a typed dataclass `AuditReport` and three helper wrappers validating inputs and catching edge-case exceptions for `{s0}`, `{s1}`, and `{s2}`.\n"
        "3. Write concise `pytest` unit tests covering normal execution and boundary/error handling for your wrappers."
    ),
    (
        "You are a coding agent performing a cross-module reliability refactor on the repository snapshot above.\n"
        "Focus on these three symbols from separate modules:\n"
        "  - `{s0}` in `{f0}`\n"
        "  - `{s1}` in `{f1}`\n"
        "  - `{s2}` in `{f2}`\n\n"
        "Deliverables:\n"
        "1. Summarize how `{s0}`, `{s1}`, and `{s2}` handle invalid arguments, state transitions, or return types in the source above (cite exact parameter names).\n"
        "2. Propose and implement a refactored, backward-compatible Python wrapper layer (`safe_facade.py`) with strict type annotations, structured logging hooks, and deterministic validation around these three interfaces.\n"
        "3. Provide a targeted `pytest` suite testing both happy paths and defensive edge cases."
    ),
    (
        "You are preparing a technical design & regression-test PR for the repository snapshot above.\n"
        "Examine the following three definitions across the codebase:\n"
        "  - `{f0}` :: `{s0}`\n"
        "  - `{f1}` :: `{s1}`\n"
        "  - `{f2}` :: `{s2}`\n\n"
        "Please produce:\n"
        "1. A concise per-symbol contract specification (inputs, invariants, side effects, and potential pitfalls) grounded strictly in the code shown.\n"
        "2. A clean Python utility module (`contract_checks.py`) implementing reusable pre-condition/post-condition validators matching the actual signatures of `{s0}`, `{s1}`, and `{s2}`.\n"
        "3. A complete `pytest` test file verifying each validator with realistic fixtures."
    ),
    (
        "You are debugging a production incident spanning multiple modules in the repository snapshot above.\n"
        "Trace and analyze these three definitions:\n"
        "  - Early: `{s0}` (`{f0}`)\n"
        "  - Middle: `{s1}` (`{f1}`)\n"
        "  - Late: `{s2}` (`{f2}`)\n\n"
        "Provide:\n"
        "1. Exact parameter/attribute analysis for each of `{s0}`, `{s1}`, and `{s2}` and any subtle bugs, mutability hazards, or unhandled edge cases you spot.\n"
        "2. Clean, drop-in Python patch implementations for improved helper variants (`{s0}_checked`, `{s1}_checked`, `{s2}_checked`) preserving the original APIs.\n"
        "3. Minimal, runnable `pytest` regression tests covering each edge case."
    ),
    (
        "You are extending the repository snapshot above with a unified observability & instrumentation layer.\n"
        "Target these three existing definitions located across the codebase:\n"
        "  1. `{f0}` -> `{s0}`\n"
        "  2. `{f1}` -> `{s1}`\n"
        "  3. `{f2}` -> `{s2}`\n\n"
        "Output:\n"
        "1. An accurate summary of each target's exact signature and behavior from the source code above.\n"
        "2. A complete Python module (`instrumented_ops.py`) implementing lightweight timing, input-shape/type checks, and structured error reporting wrappers for `{s0}`, `{s1}`, and `{s2}`.\n"
        "3. Clean `pytest` unit tests validating metrics collection and exception propagation."
    ),
)


def _load_tokenizer(model_id: str):
    """Load exact HF tokenizer (tokenizers.Tokenizer or transformers AutoTokenizer)."""
    try:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        tok_path = hf_hub_download(model_id, filename="tokenizer.json")
        tok = Tokenizer.from_file(tok_path)
        return lambda text: len(tok.encode(text, add_special_tokens=False).ids), "hf_tokenizers_exact"
    except Exception:
        pass
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    return lambda text: len(tok.encode(text, add_special_tokens=False)), "transformers_exact"


def _extract_symbols(source: str) -> list[str]:
    """Extract clean public top-level class/function names via AST."""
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


def _collect_source_files(repo_root: Path, venv_root: Path) -> list[dict[str, Any]]:
    roots: list[tuple[str, Path]] = [
        ("repo", repo_root),
        ("stdlib", Path(sysconfig.get_path("stdlib"))),
        ("site", venv_root / "lib"),
    ]
    seen_real: set[Path] = set()
    seen_hash: set[str] = set()
    entries: list[dict[str, Any]] = []

    for label, base in roots:
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.py")):
            if any(
                part in ("__pycache__", ".git", "tests", "test", "testing", "_vendor")
                for part in p.parts
            ):
                continue
            try:
                rp = p.resolve()
                if rp in seen_real:
                    continue
                sz = rp.stat().st_size
                if not (1_200 <= sz <= 28_000):
                    continue
                text = rp.read_text(encoding="utf-8", errors="strict")
            except Exception:
                continue
            syms = _extract_symbols(text)
            if not syms:
                continue
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if h in seen_hash:
                continue
            seen_real.add(rp)
            seen_hash.add(h)
            try:
                rel = f"{label}/{p.relative_to(base).as_posix()}"
            except Exception:
                rel = f"{label}/{p.name}"
            entries.append(
                {
                    "rel_path": rel,
                    "text": text,
                    "symbols": syms,
                    "bytes": sz,
                }
            )
    return entries


def build_probe(
    *,
    output_path: Path,
    model_id: str = "thinkingmachines/Inkling-2-Mini",
    seed: int = 42,
) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    venv_root = repo_root / ".venv"
    count_tokens, tok_backend = _load_tokenizer(model_id)

    pool = _collect_source_files(repo_root, venv_root)
    if len(pool) < 500:
        raise RuntimeError(f"Expected >= 500 unique Python files, found only {len(pool)}.")

    rng = random.Random(seed)
    rng.shuffle(pool)

    # Precompute exact token counts lazily as we consume files disjointly from pool.
    cursor = 0
    rows: list[dict[str, Any]] = []
    bucket_stats: dict[str, list[int]] = {}

    for b_name, b_count, target_toks, min_toks, max_toks in BUCKETS:
        bucket_stats[b_name] = []
        for idx in range(b_count):
            packed: list[dict[str, Any]] = []
            packed_toks = 0
            # Reserve ~450 tokens for header + task instructions + chat template overhead
            code_budget = target_toks - 450

            while packed_toks < code_budget and cursor < len(pool):
                cand = pool[cursor]
                cursor += 1
                block = f"# === FILE: {cand['rel_path']} ===\n{cand['text'].rstrip()}\n\n"
                btoks = count_tokens(block)
                # If adding this file overshoots max_toks - 500, try trimming cleanly at a newline only
                # if we're already close, otherwise skip oversized single file if we have room.
                if packed_toks + btoks > (max_toks - 450):
                    if packed_toks >= (min_toks - 150) and len(packed) >= 4:
                        break
                    # Skip overly large file and take a smaller one instead
                    continue
                packed.append(
                    {
                        "rel_path": cand["rel_path"],
                        "symbols": cand["symbols"],
                        "block": block,
                        "tokens": btoks,
                        "start_tok": packed_toks,
                    }
                )
                packed_toks += btoks

            if len(packed) < 3:
                raise RuntimeError(f"Failed to pack >= 3 files for {b_name}_{idx}; cursor={cursor}/{len(pool)}")

            # Pick 3 anchor modules near 15%, 50%, and 85% token depth
            total_code_toks = max(1, packed_toks)
            anchors = []
            depths = []
            for frac in (0.15, 0.50, 0.85):
                target_pos = frac * total_code_toks
                best_item = min(
                    packed,
                    key=lambda it: abs((it["start_tok"] + 0.5 * it["tokens"]) - target_pos),
                )
                # Ensure distinct modules when possible
                if best_item in anchors:
                    for it in packed:
                        if it not in anchors:
                            best_item = it
                            break
                anchors.append(best_item)
                depths.append(round((best_item["start_tok"] + 0.5 * best_item["tokens"]) / total_code_toks, 3))

            f0, f1, f2 = anchors[0]["rel_path"], anchors[1]["rel_path"], anchors[2]["rel_path"]
            s0, s1, s2 = anchors[0]["symbols"][0], anchors[1]["symbols"][0], anchors[2]["symbols"][0]

            header = (
                "Below is a multi-file Python repository snapshot. Read carefully and complete the engineering task at the end.\n\n"
            )
            task_body = TASK_TEMPLATES[idx % len(TASK_TEMPLATES)].format(
                f0=f0, f1=f1, f2=f2, s0=s0, s1=s1, s2=s2
            )
            prompt = header + "".join(it["block"] for it in packed) + "\n---\n\n" + task_body
            exact_toks = count_tokens(prompt)
            if not (min_toks <= exact_toks <= max_toks):
                raise RuntimeError(
                    f"Prompt lc_{b_name}_{idx} exact_toks={exact_toks} outside [{min_toks}, {max_toks}]"
                )

            tid = f"lc_{b_name}_{idx}"
            rows.append(
                {
                    "task_id": tid,
                    "bucket": b_name,
                    "exact_prompt_tokens": exact_toks,
                    "num_files": len(packed),
                    "referenced_files": [f0, f1, f2],
                    "referenced_symbols": [s0, s1, s2],
                    "needle_depths": depths,
                    "messages": [{"role": "user", "content": prompt}],
                }
            )
            bucket_stats[b_name].append(exact_toks)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    summary = {
        "output_path": str(output_path),
        "model_id": model_id,
        "tokenizer_backend": tok_backend,
        "seed": seed,
        "num_prompts": len(rows),
        "total_unique_files_used": sum(r["num_files"] for r in rows),
        "pool_size": len(pool),
        "buckets": {
            k: {
                "count": len(v),
                "min_tokens": min(v),
                "mean_tokens": round(sum(v) / len(v), 1),
                "max_tokens": max(v),
                "tokens": v,
            }
            for k, v in bucket_stats.items()
        },
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Build deterministic 32K-240K real-code long-context probe set")
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("/Users/shaun/.gemini/antigravity/brain/9733320f-a834-4a99-b22f-84ee60c27fce/scratch/long_context_probe/long_context_256k.jsonl"),
    )
    ap.add_argument("--model-id", type=str, default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    summary = build_probe(output_path=args.output, model_id=args.model_id, seed=args.seed)
    meta_path = args.output.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
