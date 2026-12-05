"""Unit tests for Gate 2 multi-dir --extra-traces-dir and --exclude-prompts-jsonl / --strata."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.build_long_repo_prompts import _load_existing_prompt_blocklist, _parse_strata
from src.train_lilicorr import (
    LengthAwareMixedBatchSampler,
    MixedTraceDataset,
    ParquetTraceDataset,
    parse_args,
)


def _write_shard(path: Path, rows: list[tuple[list[int], list[int]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "prompt_token_ids": [r[0] for r in rows],
            "completion_token_ids": [r[1] for r in rows],
        }
    )
    pq.write_table(table, path)


def test_parquet_trace_dataset_accepts_comma_separated_multi_dirs(tmp_path: Path) -> None:
    d1 = tmp_path / "pool_3k"
    d2 = tmp_path / "pool_5k"
    _write_shard(d1 / "shard_0000.parquet", [([1, 2, 3], [4, 5]), ([10, 11], [12, 13])])
    _write_shard(d2 / "shard_0000.parquet", [([20, 21, 22, 23], [24, 25]), ([30, 31], [32, 33, 34])])
    _write_shard(d2 / "shard_0001.parquet", [([40, 41], [42])])

    # Single dir string still works
    ds_single = ParquetTraceDataset(d1, max_prompts=100)
    assert len(ds_single) == 2

    # Comma-separated multi-dir string loads all shards from both dirs
    multi_spec = f"{d1}, {d2}"
    ds_multi = ParquetTraceDataset(multi_spec, max_prompts=100)
    assert len(ds_multi) == 5

    # Respects max_prompts cap cleanly across dirs
    ds_capped = ParquetTraceDataset(multi_spec, max_prompts=3)
    assert len(ds_capped) == 3

    # CLI parse_args accepts comma-separated --extra-traces-dir cleanly
    args = parse_args(["--extra-traces-dir", multi_spec, "--extra-traces-ratio", "0.30"])
    assert args.extra_traces_dir == multi_spec
    assert abs(args.extra_traces_ratio - 0.30) < 1e-6


def test_mixed_replay_30_70_over_multidir_extra_pool(tmp_path: Path) -> None:
    prim_dir = tmp_path / "prim"
    ex1_dir = tmp_path / "ex1"
    ex2_dir = tmp_path / "ex2"
    _write_shard(prim_dir / "shard_0000.parquet", [([1] * 20, [2] * 10) for _ in range(100)])
    _write_shard(ex1_dir / "shard_0000.parquet", [([3] * 200, [4] * 40) for _ in range(15)])
    _write_shard(ex2_dir / "shard_0000.parquet", [([5] * 300, [6] * 40) for _ in range(25)])

    prim = ParquetTraceDataset(prim_dir, max_prompts=1000)
    extra = ParquetTraceDataset(f"{ex1_dir},{ex2_dir}", max_prompts=1000)
    assert len(extra) == 40
    mixed = MixedTraceDataset(primary=prim, extra=extra)
    assert len(mixed) == 140

    sampler = LengthAwareMixedBatchSampler(
        lengths=[30] * len(prim) + [240] * 15 + [340] * 25,
        primary_indices=list(range(len(prim))),
        extra_indices=list(range(len(prim), len(mixed))),
        short_batch_size=2,
        global_batch_size=64,
        extra_ratio=0.30,
        long_seq_threshold=100,
        seed=42,
    )
    # 30% of 64 = 19 extra (B=1 each -> 19 micro-batches) + 45 primary (B=2 -> 23 micro-batches)
    batches = list(sampler)
    # Verify exact GBS=64 on step 0
    step_samples = []
    for b in batches:
        step_samples.extend(b)
        if len(step_samples) >= 64:
            break
    assert len(step_samples) == 64
    n_extra = sum(1 for idx in step_samples if idx >= len(prim))
    assert n_extra == 19


def test_parse_strata_and_exclude_prompt_blocklist(tmp_path: Path) -> None:
    strata = _parse_strata("20k_32k:1000:20000:32000,32k_48k:2000:32000:48000,48k_60k:2000:48000:60000")
    assert strata == (
        ("20k_32k", 1000, 20000, 32000),
        ("32k_48k", 2000, 32000, 48000),
        ("48k_60k", 2000, 48000, 60000),
    )

    excl = tmp_path / "existing.jsonl"
    rec = {
        "repo": "django",
        "task_type": "bug_fix",
        "referenced_files": ["a.py", "b.py", "c.py"],
        "referenced_symbols": ["foo", "bar", "baz"],
        "messages": [{"role": "user", "content": "hello world prompt"}],
    }
    excl.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    keys, hashes = _load_existing_prompt_blocklist(excl)
    assert "django|bug_fix|a.py:foo|b.py:bar|c.py:baz" in keys
    assert len(hashes) == 1
