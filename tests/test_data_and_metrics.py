"""Unit tests for Stage 1 curation/decontam, Stage 3 shard resume, and Stage 2/5 metrics & stats."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.benchmark_vllm import (
    compute_spec_decode_deltas,
    compute_spec_decode_metrics,
    parse_prometheus_metrics,
    verify_token_accounting,
)
from src.compare_runs import (
    check_metadata_parity,
    check_zero_padded_tokens,
    paired_bootstrap_ci,
)
from src.curate_prompts import (
    build_contamination_index,
    check_contaminated,
    deduplicate_records,
    extract_ngrams,
    hydrate_ocr2_records,
    normalize_prompt,
    parse_args,
)
from src.generate_traces import find_completed_shards


# ---------------------------------------------------------------------------
# 1. src/curate_prompts.py
# ---------------------------------------------------------------------------


def test_normalize_prompt_and_extract_ngrams() -> None:
    raw = "Please solve the following:\n```python\n\\text{Return}   A + B\n```"
    norm = normalize_prompt(raw)
    assert norm == "return a + b"

    text = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
    ng13 = extract_ngrams(text, n=13)
    assert len(ng13) == 2
    assert "one two three four five six seven eight nine ten eleven twelve thirteen" in ng13
    assert extract_ngrams("too short prompt", n=13) == set()


def test_contamination_index_exact_and_ngram() -> None:
    eval_prompt = (
        "Write a function that takes a list of integers and returns the longest strictly "
        "increasing subsequence length in O(n log n) time complexity."
    )
    index = build_contamination_index([eval_prompt], ngram_size=13, jaccard_threshold=0.70)

    # Exact match (even with wrapper & casing changes)
    hit_exact, reason_exact = check_contaminated("Question: " + eval_prompt.upper(), index)
    assert hit_exact is True
    assert reason_exact == "exact_hash"

    # 13-gram overlap embedded inside a longer prompt
    overlapping = (
        "Here is an unrelated intro paragraph about graphs. "
        "Write a function that takes a list of integers and returns the longest strictly "
        "increasing subsequence length in O(n log n) time complexity. And add tests."
    )
    hit_ng, reason_ng = check_contaminated(overlapping, index)
    assert hit_ng is True
    assert reason_ng in ("13gram_overlap", "10gram_overlap")

    # Completely unrelated coding prompt must pass cleanly
    clean = "Implement a thread-safe LRU cache in C++17 using std::list and std::unordered_map."
    hit_clean, reason_clean = check_contaminated(clean, index)
    assert hit_clean is False
    assert reason_clean is None


def test_deduplicate_records() -> None:
    records = [
        {"id": "1", "problem_id": "cf:100A", "messages": [{"role": "user", "content": "Solve minimum spanning tree using Kruskal algorithm in Python."}]},
        # Duplicate problem_id
        {"id": "2", "problem_id": "cf:100A", "messages": [{"role": "user", "content": "Different text but same problem id."}]},
        # Exact duplicate text
        {"id": "3", "problem_id": "cf:101B", "messages": [{"role": "user", "content": "SOLVE MINIMUM SPANNING TREE USING KRUSKAL ALGORITHM IN PYTHON."}]},
        # Distinct record
        {"id": "4", "problem_id": "cf:202C", "messages": [{"role": "user", "content": "Build an HTTP/1.1 chunked transfer encoding parser in Rust."}]},
    ]
    kept, stats = deduplicate_records(records, jaccard_threshold=0.85)
    assert len(kept) == 2
    assert [r["id"] for r in kept] == ["1", "4"]
    assert stats["dropped_problem_id"] == 1
    assert stats["dropped_exact"] == 1

    # Verify optional sig_cache + precomputed_sig reuse matches uncached check_contaminated
    sig_cache: dict[str, object] = {}
    kept_cached, _ = deduplicate_records(records, jaccard_threshold=0.85, sig_cache=sig_cache)
    assert [r["id"] for r in kept_cached] == ["1", "4"]
    assert set(sig_cache.keys()) == {"1", "4"}
    eval_idx = build_contamination_index(
        ["Solve minimum spanning tree using Kruskal algorithm in Python with edge weights."],
        ngram_size=13,
        jaccard_threshold=0.60,
    )
    for rec in kept_cached:
        text = rec["messages"][0]["content"]
        assert check_contaminated(text, eval_idx, precomputed_sig=sig_cache[rec["id"]]) == check_contaminated(
            text, eval_idx
        )


def test_hydrate_ocr2_records_rejects_placeholders() -> None:
    raw_rows = [
        {"dataset": "codeforces", "id": "100A", "lang": "python", "question": "-"},
        {"dataset": "codeforces", "id": "100A", "lang": "cpp", "question": "-"},  # cross-split dup pid
        {"dataset": "atcoder", "id": "abc001", "lang": "cpp", "question": "-"},
    ]
    lookup = {
        ("codeforces", "100A"): "Given N integers, compute the maximum subarray sum modulo 10^9+7.",
        ("atcoder", "abc001"): "Find the shortest path in a weighted directed acyclic graph with N nodes.",
    }
    hydrated, stats = hydrate_ocr2_records(raw_rows, lookup, min_hit_rate=0.95)
    assert len(hydrated) == 2  # cross-split duplicate 100A deduplicated
    assert stats["hit_rate"] == 1.0
    assert stats["dropped_cross_split_dup_pid"] == 1
    assert all("-" != r["messages"][0]["content"].strip() for r in hydrated)

    # Unresolved "-" placeholders below min_hit_rate must raise RuntimeError
    bad_rows = [
        {"dataset": "codeforces", "id": "999Z", "lang": "python", "question": "-"},
        {"dataset": "codeforces", "id": "998Y", "lang": "python", "question": "-"},
    ]
    with pytest.raises(RuntimeError, match="hydration hit rate"):
        hydrate_ocr2_records(bad_rows, {}, min_hit_rate=0.95)


def test_hydrate_ocr2_records_dataset_split_index_lookup() -> None:
    # Live OCR-2 schema: `split` is the upstream split ('train'/'test'/'valid'), NOT language!
    raw_rows = [
        {
            "dataset": "taco",
            "split": "train",
            "index": "20120",
            "id": "md5_taco_20120",
            "question_id": "md5_taco_20120",
            "lang": "cpp",
            "question": "-",
        },
        {
            # Cross-split duplicate of the same problem in python split
            "dataset": "taco",
            "split": "train",
            "index": "20120",
            "id": "md5_taco_20120",
            "question_id": "md5_taco_20120",
            "lang": "python",
            "question": "-",
        },
        {
            "dataset": "apps",
            "split": "test",
            "index": 42,
            "id": "md5_apps_42",
            "question_id": "md5_apps_42",
            "lang": "python",
            "question": "-",
        },
        {
            "dataset": "code_contests",
            "split": "valid",
            "index": "7",
            "id": "md5_cc_7",
            "question_id": "md5_cc_7",
            "lang": "cpp",
            "question": "-",
        },
    ]
    lookup = {
        ("taco", "train", "20120"): "Given a tree with N vertices, compute the diameter in linear time.",
        ("apps", "test", "42"): "Determine the minimum number of operations to sort an array of length N.",
        ("code_contests", "valid", "7"): "Find the number of valid bracket sequences of length 2N modulo 998244353.",
    }

    hydrated, stats = hydrate_ocr2_records(raw_rows, lookup, min_hit_rate=0.95)
    assert len(hydrated) == 3
    assert stats["hit_rate"] == 1.0
    assert stats["dropped_cross_split_dup_pid"] == 1
    assert hydrated[0]["lang"] == "cpp"
    assert "C++" in hydrated[0]["messages"][0]["content"]
    assert "diameter in linear time" in hydrated[0]["messages"][0]["content"]
    assert hydrated[1]["lang"] == "python"
    assert "minimum number of operations" in hydrated[1]["messages"][0]["content"]
    assert hydrated[2]["lang"] == "cpp"
    assert "valid bracket sequences" in hydrated[2]["messages"][0]["content"]


def test_hydrate_ocr2_records_deduplicates_on_question_id_not_per_row_id() -> None:
    # Regression test: in live OCR-2, `id` is a per-solution MD5 while `question_id`
    # (and `(dataset, split, index)`) identifies the unique problem across python & cpp splits.
    raw_rows = [
        {
            "dataset": "taco",
            "split": "train",
            "index": "20120",
            "id": "per_row_solution_md5_python_1111",
            "question_id": "shared_problem_md5_aaaa",
            "lang": "python",
            "question": "-",
        },
        {
            "dataset": "taco",
            "split": "train",
            "index": "20120",
            "id": "per_row_solution_md5_cpp_2222",
            "question_id": "shared_problem_md5_aaaa",
            "lang": "cpp",
            "question": "-",
        },
        {
            # No question_id: must deduplicate on (dataset, split, index) instead of per-row id
            "dataset": "apps",
            "split": "test",
            "index": "99",
            "id": "per_row_solution_md5_python_3333",
            "lang": "python",
            "question": "-",
        },
        {
            "dataset": "apps",
            "split": "test",
            "index": "99",
            "id": "per_row_solution_md5_cpp_4444",
            "lang": "cpp",
            "question": "-",
        },
    ]
    lookup = {
        ("taco", "train", "20120"): "Given a tree with N vertices, compute the diameter in linear time.",
        ("apps", "test", "99"): "Compute the shortest path in a grid with obstacles using BFS.",
    }

    hydrated, stats = hydrate_ocr2_records(raw_rows, lookup, min_hit_rate=0.95)
    assert len(hydrated) == 2
    assert stats["unique_problems"] == 2
    assert stats["dropped_cross_split_dup_pid"] == 2
    assert stats["hit_rate"] == 1.0
    assert hydrated[0]["problem_id"] == "taco:shared_problem_md5_aaaa"
    assert hydrated[1]["problem_id"] == "apps:test:99"


def test_hydrate_ocr2_missing_diagnostics_and_cli_min_hit_rate() -> None:
    raw_rows = [
        {"dataset": "taco", "split": "train", "index": "1", "lang": "python", "question": "-"},
        {"dataset": "taco", "split": "train", "index": "2", "lang": "python", "question": "-"},
        {"dataset": "codeforces", "split": "test", "index": "99", "lang": "cpp", "question": "-"},
    ]
    lookup = {
        ("taco", "train", "1"): "Compute the sum of an array of N integers in linear time.",
        ("taco", "train", "2"): "Find the maximum element in a binary search tree.",
    }
    hydrated, stats = hydrate_ocr2_records(raw_rows, lookup, min_hit_rate=0.60)
    assert len(hydrated) == 2
    assert stats["dropped_placeholder"] == 1
    assert stats["missing_by_dataset_split"] == {"codeforces:test": 1}

    with pytest.raises(RuntimeError, match=r"codeforces:test"):
        hydrate_ocr2_records(raw_rows, lookup, min_hit_rate=0.95)

    args_default = parse_args([])
    assert args_default.ocr2_min_hit_rate == pytest.approx(0.90)
    args_custom = parse_args(["--ocr2-min-hit-rate", "0.92"])
    assert args_custom.ocr2_min_hit_rate == pytest.approx(0.92)


# ---------------------------------------------------------------------------
# 2. src/generate_traces.py
# ---------------------------------------------------------------------------


def test_find_completed_shards_resume_logic(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()

    # Empty dir returns clean defaults
    paths, ids, next_idx = find_completed_shards(traces_dir)
    assert paths == []
    assert ids == set()
    assert next_idx == 0

    # Write 2 valid shards + 1 corrupt shard + 1 unrelated file
    pq.write_table(pa.Table.from_pylist([{"prompt_id": "p0"}, {"prompt_id": "p1"}]), traces_dir / "shard_0000.parquet")
    pq.write_table(pa.Table.from_pylist([{"prompt_id": "p2"}, {"prompt_id": "p3"}]), traces_dir / "shard_0001.parquet")
    (traces_dir / "shard_0002.parquet").write_bytes(b"corrupt-not-parquet")
    (traces_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

    paths, ids, next_idx = find_completed_shards(traces_dir)
    assert [p.name for p in paths] == ["shard_0000.parquet", "shard_0001.parquet"]
    assert ids == {"p0", "p1", "p2", "p3"}
    assert next_idx == 2


# ---------------------------------------------------------------------------
# 3. src/benchmark_vllm.py
# ---------------------------------------------------------------------------


def test_prometheus_parsing_and_spec_decode_metrics() -> None:
    pre_text = """
# HELP vllm:spec_decode_num_drafts_total Total drafts
vllm:spec_decode_num_drafts_total{model_name="inkling2"} 10.0
vllm:spec_decode_num_draft_tokens_total{model_name="inkling2"} 70.0
vllm:spec_decode_num_accepted_tokens_total{model_name="inkling2"} 30.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name="inkling2",position="0"} 8.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name="inkling2",position="1"} 5.0
vllm:prefix_cache_hits_total{model_name="inkling2"} 100.0
vllm:prefix_cache_queries_total{model_name="inkling2"} 200.0
vllm:num_requests_running{model_name="inkling2"} 0.0
"""
    post_text = """
vllm:spec_decode_num_drafts_total{model_name="inkling2"} 110.0
vllm:spec_decode_num_draft_tokens_total{model_name="inkling2"} 770.0
vllm:spec_decode_num_accepted_tokens_total{model_name="inkling2"} 380.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name="inkling2",position="0"} 98.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name="inkling2",position="1"} 75.0
vllm:prefix_cache_hits_total{model_name="inkling2"} 250.0
vllm:prefix_cache_queries_total{model_name="inkling2"} 400.0
vllm:num_requests_running{model_name="inkling2"} 0.0
"""
    pre = parse_prometheus_metrics(pre_text)
    post = parse_prometheus_metrics(post_text)

    deltas = compute_spec_decode_deltas(pre, post)
    assert deltas["delta_drafts"] == pytest.approx(100.0)
    assert deltas["delta_draft_tokens"] == pytest.approx(700.0)
    assert deltas["delta_accepted_tokens"] == pytest.approx(350.0)

    metrics = compute_spec_decode_metrics(pre, post, is_ar=False)
    # tau = 1 + dA / dD = 1 + 350 / 100 = 4.5
    # alpha = dA / dP = 350 / 700 = 0.5
    assert metrics["tau"] == pytest.approx(4.5)
    assert metrics["alpha"] == pytest.approx(0.5)
    assert metrics["tau"] != metrics["alpha"]
    assert metrics["per_position_acceptance"]["0"] == pytest.approx(0.90)
    assert metrics["per_position_acceptance"]["1"] == pytest.approx(0.70)
    assert metrics["prefix_cache_hit_rate"] == pytest.approx(150.0 / 200.0)

    # AR mode must report tau == 1.0 and alpha == 0.0
    ar_metrics = compute_spec_decode_metrics(pre, post, is_ar=True)
    assert ar_metrics["tau"] == 1.0
    assert ar_metrics["alpha"] == 0.0


def test_verify_token_accounting_pass_and_fail() -> None:
    # dA + dD = 350 + 100 = 450; sum(L_i - 1) = (201-1) + (251-1) = 450 -> 0% error
    ok, err = verify_token_accounting(350.0, 100.0, [201, 251], tolerance=0.02)
    assert ok is True
    assert math.isclose(err, 0.0, abs_tol=1e-9)

    # 10% discrepancy must fail 2% tolerance
    ok_bad, err_bad = verify_token_accounting(300.0, 100.0, [201, 251], tolerance=0.02)
    assert ok_bad is False
    assert err_bad > 0.02


# ---------------------------------------------------------------------------
# 4. src/compare_runs.py
# ---------------------------------------------------------------------------


def test_check_metadata_parity_pass_and_fail() -> None:
    meta_a = {"gpu_name": "NVIDIA RTX PRO 6000", "compute_capability": "12.0", "reasoning_effort": "high"}
    meta_b = {"gpu_name": "NVIDIA RTX PRO 6000", "compute_capability": "12.0", "reasoning_effort": "high"}
    meta_c_bad = {"gpu_name": "NVIDIA H100 80GB HBM3", "compute_capability": "9.0", "reasoning_effort": "high"}

    res_ok = check_metadata_parity(meta_a, meta_b)
    assert res_ok["passed"] is True
    assert res_ok["issues"] == []

    res_bad = check_metadata_parity(meta_a, meta_b, meta_c_bad)
    assert res_bad["passed"] is False
    assert any("GPU SKU mismatch" in msg for msg in res_bad["issues"])


def test_check_metadata_parity_serving_config_fields() -> None:
    base = {
        "gpu_name": "NVIDIA RTX PRO 6000",
        "compute_capability": "12.0",
        "reasoning_effort": "high",
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "max_tokens": 12288,
        "max_model_len": 16384,
        "max_num_batched_tokens": 2048,
        "gpu_memory_utilization": 0.90,
        "concurrency": 1,
        "seed": 42,
    }
    assert check_metadata_parity(base, dict(base), dict(base))["passed"] is True

    for field, bad_val in [
        ("cudagraph_mode", "PIECEWISE"),
        ("max_tokens", 6144),
        ("max_model_len", 8192),
        ("max_num_batched_tokens", 4096),
        ("gpu_memory_utilization", 0.85),
        ("concurrency", 4),
        ("seed", 99),
    ]:
        bad = {**base, field: bad_val}
        res = check_metadata_parity(base, dict(base), bad)
        assert res["passed"] is False, f"Expected mismatch failure for {field}"
        assert any(field in msg for msg in res["issues"])


def test_load_suite_tasks_fails_loudly_when_missing_non_smoke(tmp_path: Path) -> None:
    import json
    from src.benchmark_vllm import load_suite_tasks

    # Missing datasets must raise RuntimeError when smoke=False (zero silent toy fallbacks)
    with pytest.raises(RuntimeError, match="Missing real dataset for suite 'multiturn'"):
        load_suite_tasks("multiturn", tmp_path, smoke=False)
    with pytest.raises(RuntimeError, match="Missing real dataset for suite 'lcb_self_repair'"):
        load_suite_tasks("lcb_self_repair", tmp_path, smoke=False)

    # Smoke mode still permits synthetic fallback for unit tests / offline dry-runs
    smoke_mt = load_suite_tasks("multiturn", tmp_path, smoke=True)
    assert len(smoke_mt) == 5

    # Deterministic cap on lcb_code_gen via max_tasks_per_suite (0 = uncapped)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    lcb_file = data_dir / "lcb_code_gen.jsonl"
    with lcb_file.open("w", encoding="utf-8") as f:
        for i in range(250):
            f.write(json.dumps({"task_id": f"lcb_{i}", "prompt": f"Solve problem {i}"}) + "\n")
    assert len(load_suite_tasks("lcb_code_gen", tmp_path, smoke=False, max_tasks_per_suite=200)) == 200
    assert len(load_suite_tasks("lcb_code_gen", tmp_path, smoke=False, max_tasks_per_suite=0)) == 250


def test_smoke_run_does_not_overwrite_canonical_multiturn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import json
    import sys
    import types
    import src.benchmark_vllm as bv

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_mt = data_dir / "heldout_multiturn_200.jsonl"
    raw_mt.write_text(
        json.dumps({"id": "mt_0", "messages": [{"role": "user", "content": "Build a stack."}]}) + "\n",
        encoding="utf-8",
    )
    canon_mt = data_dir / "heldout_multiturn_200_canonical.jsonl"
    assert not canon_mt.exists()

    class _FakeResp:
        def __init__(self, payload: object) -> None:
            self._payload = payload

        async def __aenter__(self) -> "_FakeResp":
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        async def json(self) -> object:
            return self._payload

        async def text(self) -> str:
            return str(self._payload)

    class _FakeSession:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def __aenter__(self) -> "_FakeSession":
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def get(self, url: str) -> _FakeResp:
            if url.endswith("/v1/models"):
                return _FakeResp({"data": [{"id": "thinkingmachines/Inkling-2-Mini"}]})
            return _FakeResp("vllm:num_requests_running 0.0\n")

    fake_aiohttp = types.ModuleType("aiohttp")
    fake_aiohttp.ClientTimeout = lambda **kwargs: kwargs  # type: ignore[attr-defined]
    fake_aiohttp.ClientSession = _FakeSession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "aiohttp", fake_aiohttp)

    async def _fake_stream(*args: object, **kwargs: object) -> dict[str, object]:
        return {
            "prompt_tokens": 10,
            "output_tokens": 12,
            "reasoning_tokens": 4,
            "content_tokens": 8,
            "finish_reason": "stop",
            "has_content_after_reasoning": True,
            "max_token_id": 100,
            "output_sha256": "abc",
            "ttft_ms": 10.0,
            "decode_time_s": 0.1,
            "e2e_time_s": 0.11,
            "decode_tps": 110.0,
            "e2e_tps": 109.0,
            "tpot_ms": 9.0,
            "reasoning_text": "think",
            "content_text": "class Stack: pass",
        }

    monkeypatch.setattr(bv, "stream_chat_completion", _fake_stream)

    args = bv.parse_args(
        [
            "--drive-root",
            str(tmp_path),
            "--arm",
            "run_a_ar",
            "--suites",
            "multiturn",
            "--regime",
            "greedy",
            "--warmup-prompts",
            "0",
            "--smoke",
        ]
    )
    rc = asyncio.run(bv.run_benchmark_async(args))
    assert rc == 0
    # Smoke run must NEVER create or overwrite heldout_multiturn_200_canonical.jsonl
    assert not canon_mt.exists()

    # Verify canonical metadata fields are recorded in run_metadata.json & summary.json
    meta = json.loads((tmp_path / "benchmarks" / "run_a_ar" / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["max_model_len"] == 16384
    assert meta["max_num_batched_tokens"] == 2048
    assert meta["gpu_memory_utilization"] == pytest.approx(0.90)
    assert meta["max_tokens"] == 12288
    assert meta["draft_sample_method"] is None


def test_paired_bootstrap_ci_deterministic_and_clustered() -> None:
    vals_a = [10.0, 12.0, 11.0, 13.0, 10.5, 11.5]
    vals_b = [15.0, 18.0, 16.5, 19.5, 15.75, 17.25]  # exact 1.5x ratio
    ratio_fn = lambda a, b: (sum(b) / len(b)) / (sum(a) / len(a))

    pt1, lo1, hi1 = paired_bootstrap_ci(vals_a, vals_b, ratio_fn, n_resamples=500, seed=42)
    pt2, lo2, hi2 = paired_bootstrap_ci(vals_a, vals_b, ratio_fn, n_resamples=500, seed=42)
    assert (pt1, lo1, hi1) == (pt2, lo2, hi2)
    assert pt1 == pytest.approx(1.5)
    assert lo1 == pytest.approx(1.5)
    assert hi1 == pytest.approx(1.5)

    # Clustered bootstrap determinism
    clusters = ["c1", "c1", "c2", "c2", "c3", "c3"]
    cpt1, clo1, chi1 = paired_bootstrap_ci(
        vals_a, vals_b, ratio_fn, n_resamples=500, seed=99, cluster_ids=clusters
    )
    cpt2, clo2, chi2 = paired_bootstrap_ci(
        vals_a, vals_b, ratio_fn, n_resamples=500, seed=99, cluster_ids=clusters
    )
    assert (cpt1, clo1, chi1) == (cpt2, clo2, chi2)


def test_check_zero_padded_tokens() -> None:
    ok_recs = [{"max_token_id": 150000}, {"max_token_id": 200057}]
    passed, count = check_zero_padded_tokens(ok_recs)
    assert passed is True
    assert count == 0

    bad_recs = [{"max_token_id": 150000}, {"max_token_id": 200058}, {"max_token_id": 201000}]
    passed_bad, count_bad = check_zero_padded_tokens(bad_recs)
    assert passed_bad is False
    assert count_bad == 2


def test_generate_traces_optimized_defaults() -> None:
    from src.generate_traces import parse_args as parse_trace_args

    args = parse_trace_args([])
    assert args.max_num_seqs == 128
    assert args.max_tokens == 12288
    assert args.max_model_len == 16384
    assert args.max_num_batched_tokens == 2048
    assert args.shard_size == 256
    assert args.gpu_memory_utilization is None
    assert args.kv_cache_dtype == "auto"
    assert args.reasoning_effort == "high"
    assert args.temperature == pytest.approx(1.0)
    assert args.top_p == pytest.approx(0.95)
    assert args.use_dspark is False
    assert args.cudagraph_mode == "FULL_AND_PIECEWISE"


def test_length_bucket_batch_sampler_reduces_padding_and_covers_all_indices() -> None:
    try:
        from src.train_lilicorr import LengthBucketBatchSampler, unwrap_module
    except ImportError:
        pytest.skip("torch not installed in local test environment")

    lengths = [256, 4096, 300, 3900, 280, 4000, 320, 3800] * 16  # 128 samples
    sampler = LengthBucketBatchSampler(lengths=lengths, batch_size=4, mega_batch_mult=16, seed=42)
    batches_ep0 = list(sampler)
    flat = [i for b in batches_ep0 for i in b]
    assert sorted(flat) == list(range(len(lengths)))
    assert len(batches_ep0) == len(sampler) == 32

    # Compute total padded tokens vs unbucketed sequential batches
    bucketed_padded = sum(max(lengths[i] for i in b) * len(b) for b in batches_ep0)
    unbucketed_padded = sum(
        max(lengths[k : k + 4]) * 4 for k in range(0, len(lengths), 4)
    )
    assert bucketed_padded < unbucketed_padded * 0.75

    # Epoch change deterministically changes batch order
    sampler.set_epoch(1)
    assert list(sampler) != batches_ep0

    # unwrap_module returns _orig_mod when wrapped
    class _Dummy:
        pass

    inner = _Dummy()
    wrapper = _Dummy()
    wrapper._orig_mod = inner  # type: ignore[attr-defined]
    assert unwrap_module(wrapper) is inner  # type: ignore[arg-type]
    assert unwrap_module(inner) is inner  # type: ignore[arg-type]
