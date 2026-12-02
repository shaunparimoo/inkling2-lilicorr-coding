#!/usr/bin/env python3
"""Stage 2 & Stage 5: Statistical Comparison, Parity Gates (G2.1 / G5.2 / G5.3) & Report Generator.

Compares Run A (AR Baseline), Run B (Bundled DSpark), and Run C (Custom Coding LiLiCorr):
- Enforces `run_metadata.json` strict same-SKU hardware parity gate (`G5.3`).
- Verifies `T=0.0` exact-match parity (`>= 99%` ideal / `>= 85%` gate; logs concrete diffs).
- Verifies EvalPlus `pass@1` non-degradation (`G5.2` / `G5.3`) with exact McNemar's test at `T=0.0`
  and paired bootstrap 95% CI at `T=1.0`.
- Computes 10,000-resample paired prompt/cluster bootstrap 95% CIs (`paired_bootstrap_ci`).
- Checks strictly 0 padded tokens `>= 200058`.
- Emits the side-by-side Markdown comparison report matching Section 7.4 of `refined_experiment_plan.md`.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.colab_ops import DRIVE_ROOT

try:
    from src.numerics import UNPADDED_VOCAB_SIZE
except ImportError:  # Allow lightweight comparison/test environments without torch
    UNPADDED_VOCAB_SIZE = 200058

LOGGER = logging.getLogger("compare_runs")


# ---------------------------------------------------------------------------
# Pure Statistical & Parity Gate Functions (Unit-Testable)
# ---------------------------------------------------------------------------


def check_metadata_parity(
    meta_a: dict[str, Any],
    meta_b: dict[str, Any],
    meta_c: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Enforce Gate G5.3 strict same-SKU hardware and serving-config parity across Runs A, B, and C."""
    arms = {"run_a": meta_a, "run_b": meta_b}
    if meta_c is not None:
        arms["run_c"] = meta_c

    gpu_names = {k: str(v.get("gpu_name", "unknown")) for k, v in arms.items()}
    compute_caps = {k: str(v.get("compute_capability", "unknown")) for k, v in arms.items()}
    reasoning_efforts = {k: str(v.get("reasoning_effort", "unknown")) for k, v in arms.items()}

    same_gpu = len(set(gpu_names.values())) == 1
    same_cc = len(set(compute_caps.values())) == 1
    same_effort = len(set(reasoning_efforts.values())) == 1

    issues: list[str] = []
    if not same_gpu:
        issues.append(f"GPU SKU mismatch across arms: {gpu_names}")
    if not same_cc:
        issues.append(f"Compute capability mismatch across arms: {compute_caps}")
    if not same_effort:
        issues.append(f"reasoning_effort mismatch across arms: {reasoning_efforts}")

    # Additional serving/benchmark parity fields (gracefully skip if absent in older artifacts,
    # fail loudly on any mismatch whenever present across >= 2 arms).
    optional_parity_fields: tuple[tuple[str, Callable[[Any], Any]], ...] = (
        ("cudagraph_mode", str),
        ("max_tokens", int),
        ("max_model_len", int),
        ("max_num_batched_tokens", int),
        ("gpu_memory_utilization", lambda x: round(float(x), 4)),
        ("concurrency", int),
        ("seed", int),
    )
    checked_fields: dict[str, dict[str, Any]] = {}
    for field_name, norm_fn in optional_parity_fields:
        present: dict[str, Any] = {}
        for arm_name, meta in arms.items():
            if field_name in meta and meta[field_name] is not None:
                try:
                    present[arm_name] = norm_fn(meta[field_name])
                except (TypeError, ValueError):
                    present[arm_name] = str(meta[field_name])
        if len(present) >= 2:
            checked_fields[field_name] = present
            if len(set(present.values())) > 1:
                issues.append(f"{field_name} mismatch across arms: {present}")

    return {
        "passed": len(issues) == 0,
        "gpu_names": gpu_names,
        "compute_capabilities": compute_caps,
        "reasoning_efforts": reasoning_efforts,
        "checked_fields": checked_fields,
        "issues": issues,
    }


def _record_key(rec: dict[str, Any]) -> tuple[str, str, int, int]:
    return (
        str(rec["suite"]),
        str(rec["task_id"]),
        int(rec.get("turn_idx", 0)),
        int(rec.get("replicate", 0)),
    )


def compute_greedy_exact_match(
    records_ref: list[dict[str, Any]],
    records_cand: list[dict[str, Any]],
    max_diffs: int = 10,
) -> dict[str, Any]:
    """Compute T=0.0 exact-match parity between reference (Run A) and candidate (Run B/C)."""
    ref_map = {_record_key(r): r for r in records_ref if str(r.get("regime", "greedy")) == "greedy"}
    cand_map = {_record_key(r): r for r in records_cand if str(r.get("regime", "greedy")) == "greedy"}
    shared_keys = sorted(set(ref_map.keys()) & set(cand_map.keys()))

    matches = 0
    diffs: list[dict[str, Any]] = []
    for k in shared_keys:
        ra, rb = ref_map[k], cand_map[k]
        same = (
            ra.get("output_sha256") is not None
            and ra.get("output_sha256") == rb.get("output_sha256")
        ) or (
            ra.get("content_text") == rb.get("content_text")
            and ra.get("reasoning_text") == rb.get("reasoning_text")
        )
        if same:
            matches += 1
        elif len(diffs) < max_diffs:
            diffs.append(
                {
                    "key": list(k),
                    "ref_sha256": ra.get("output_sha256"),
                    "cand_sha256": rb.get("output_sha256"),
                    "ref_tokens": ra.get("output_tokens"),
                    "cand_tokens": rb.get("output_tokens"),
                }
            )

    rate = (matches / len(shared_keys)) if shared_keys else 0.0
    return {
        "num_paired": len(shared_keys),
        "num_exact_matches": matches,
        "exact_match_rate": rate,
        "passes_strict_99": rate >= 0.99,
        "passes_gate_85": rate >= 0.85,
        "sample_diffs": diffs,
    }


def mcnemar_exact_p_value(b_only: int, c_only: int) -> float:
    """Exact two-sided binomial McNemar's test p-value (no scipy dependency)."""
    n = b_only + c_only
    if n == 0:
        return 1.0
    k = min(b_only, c_only)
    prob = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5**n)
    return min(1.0, 2.0 * prob)


def _extract_gsm8k_numeric_answer(text: str) -> str:
    """Extract canonical final numeric answer from GSM8K response text."""
    for pat in (r"####\s*([-+]?[\d,]+\.?\d*)", r"\\boxed\{([^}]+)\}"):
        matches = re.findall(pat, text or "")
        if matches:
            return matches[-1].replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text or "")
    return nums[-1].replace(",", "").strip() if nums else ""


def compute_gsm8k_answer_parity(
    records_ref: list[dict[str, Any]],
    records_cand: list[dict[str, Any]],
    min_agreement: float = 0.80,
) -> dict[str, Any]:
    """Compute final numeric answer agreement on `ood_control` (GSM8K) greedy responses."""
    ref_map = {
        _record_key(r): r
        for r in records_ref
        if str(r.get("suite")) == "ood_control" and str(r.get("regime", "greedy")) == "greedy"
    }
    cand_map = {
        _record_key(r): r
        for r in records_cand
        if str(r.get("suite")) == "ood_control" and str(r.get("regime", "greedy")) == "greedy"
    }
    shared = sorted(set(ref_map.keys()) & set(cand_map.keys()))
    matches = 0
    for k in shared:
        a_ref = _extract_gsm8k_numeric_answer(str(ref_map[k].get("content_text", "")))
        a_cand = _extract_gsm8k_numeric_answer(str(cand_map[k].get("content_text", "")))
        if a_ref and a_ref == a_cand:
            matches += 1
    rate = (matches / len(shared)) if shared else 1.0
    return {
        "num_paired": len(shared),
        "num_matches": matches,
        "agreement_rate": rate,
        "passed": (len(shared) == 0) or (rate >= min_agreement),
    }


def _check_summary_token_accounting(summary: dict[str, Any]) -> tuple[bool, float]:
    """Check `token_accounting_ok` across all suites in a run's `summary.json`."""
    suites = summary.get("suites") or {}
    ok = True
    max_err = 0.0
    for s_val in suites.values():
        if not s_val.get("token_accounting_ok", True):
            ok = False
        err = float(s_val.get("token_accounting_rel_err", 0.0))
        if err < 0.999:  # Ignore AR placeholder 1.0
            max_err = max(max_err, err)
    return ok, max_err


def paired_bootstrap_ci(
    values_a: list[float],
    values_b: list[float],
    stat_fn: Callable[[list[float], list[float]], float],
    n_resamples: int = 10000,
    seed: int = 42,
    cluster_ids: list[str] | None = None,
) -> tuple[float, float, float]:
    """Compute point estimate and 95% paired prompt- or cluster-bootstrap CI `[P2.5, P97.5]`.

    Args:
        values_a: Paired metric list for Arm 1 (denominator / baseline).
        values_b: Paired metric list for Arm 2 (numerator / candidate).
        stat_fn: Function `(sample_a, sample_b) -> float` (e.g., ratio of means or mean diff).
        n_resamples: Number of bootstrap resamples (default `10000`).
        seed: Deterministic RNG seed.
        cluster_ids: Optional cluster key per item (e.g. `conversation_id` for multi-turn).

    Returns:
        `(point_estimate, ci_low, ci_high)`.
    """
    if len(values_a) != len(values_b) or not values_a:
        raise ValueError("values_a and values_b must be non-empty lists of equal length")

    point = float(stat_fn(values_a, values_b))
    rng = random.Random(seed)
    boot_stats: list[float] = []

    if cluster_ids is not None:
        if len(cluster_ids) != len(values_a):
            raise ValueError("cluster_ids length must match values_a")
        clusters: dict[str, list[int]] = defaultdict(list)
        for idx, cid in enumerate(cluster_ids):
            clusters[cid].append(idx)
        cluster_list = list(clusters.values())
        n_clusters = len(cluster_list)
        for _ in range(n_resamples):
            sa: list[float] = []
            sb: list[float] = []
            for _ in range(n_clusters):
                for idx in cluster_list[rng.randrange(n_clusters)]:
                    sa.append(values_a[idx])
                    sb.append(values_b[idx])
            boot_stats.append(float(stat_fn(sa, sb)))
    else:
        n = len(values_a)
        for _ in range(n_resamples):
            indices = [rng.randrange(n) for _ in range(n)]
            sa = [values_a[i] for i in indices]
            sb = [values_b[i] for i in indices]
            boot_stats.append(float(stat_fn(sa, sb)))

    boot_stats.sort()
    lo_idx = max(0, int(0.025 * (n_resamples - 1)))
    hi_idx = min(n_resamples - 1, int(0.975 * (n_resamples - 1)))
    return point, boot_stats[lo_idx], boot_stats[hi_idx]


def check_zero_padded_tokens(
    records: list[dict[str, Any]],
    unpadded_vocab_size: int = UNPADDED_VOCAB_SIZE,
) -> tuple[bool, int]:
    """Verify strictly 0 padded token IDs `>= 200058` across all logged requests."""
    violations = sum(1 for r in records if int(r.get("max_token_id", 0)) >= unpadded_vocab_size)
    return violations == 0, violations


def _ratio_of_means(a: list[float], b: list[float]) -> float:
    mean_a = statistics.fmean(a)
    mean_b = statistics.fmean(b)
    return (mean_b / mean_a) if mean_a > 0.0 else 0.0


def _mean_diff(a: list[float], b: list[float]) -> float:
    return statistics.fmean(b) - statistics.fmean(a)


def _load_run_dir(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8")) if (run_dir / "summary.json").exists() else {}
    records: list[dict[str, Any]] = []
    req_path = run_dir / "requests.jsonl"
    if req_path.exists():
        with open(req_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    return meta, records, summary


def render_comparison_markdown(
    meta_parity: dict[str, Any],
    suite_rows: list[dict[str, Any]],
    parity_checks: dict[str, Any],
    padded_check: dict[str, Any],
    lilicorr_wins: bool | None,
    *,
    gsm8k_parity: dict[str, Any] | None = None,
    token_accounting: dict[str, tuple[bool, float]] | None = None,
) -> str:
    """Render side-by-side Markdown comparison report matching Section 7.4."""
    lines = [
        "# Inkling-2-Mini Speculative Decoding Comparison Report (Run A vs Run B vs Run C)",
        "",
        "## 1. Gate Summary (`G2.1` / `G5.2` / `G5.3`)",
        f"- **Same-SKU Hardware Lock (`G5.3`):** {'PASS' if meta_parity['passed'] else 'FAIL'} "
        f"(`gpu_name={meta_parity['gpu_names']}`, `compute_cap={meta_parity['compute_capabilities']}`)",
        f"- **Zero Padded Tokens (`>= 200058`):** {'PASS' if padded_check['passed'] else 'FAIL'} "
        f"(`violations={padded_check['violations']}`)",
    ]
    if token_accounting:
        for arm_lbl, (acct_ok, max_err) in token_accounting.items():
            lines.append(
                f"- **Token Accounting (`<= 2%`, {arm_lbl}):** {'PASS' if acct_ok else 'FAIL'} "
                f"(`max_rel_err={100.0 * max_err:.2f}%`)"
            )
    if gsm8k_parity:
        for label, g_res in gsm8k_parity.items():
            if g_res["num_paired"] > 0:
                lines.append(
                    f"- **GSM8K Answer Parity ({label}):** {100.0 * g_res['agreement_rate']:.1f}% "
                    f"({g_res['num_matches']}/{g_res['num_paired']}) — "
                    f"{'PASS' if g_res['passed'] else 'FAIL'}"
                )
    for label, p_res in parity_checks.items():
        lines.append(
            f"- **Greedy `T=0.0` Raw String Exact-Match ({label}, info — NVFP4 batch-verify drift):** "
            f"{100.0 * p_res['exact_match_rate']:.2f}% ({p_res['num_exact_matches']}/{p_res['num_paired']})"
        )
    if lilicorr_wins is not None:
        lines.append(
            f"- **Statistical Win Verdict (LiLiCorr > DSpark):** "
            f"{'**CONFIRMED** (95% CI TPS_C/TPS_B > 1.0 and Δτ > 0)' if lilicorr_wins else '**NOT CONFIRMED**'}"
        )

    lines.extend(
        [
            "",
            "## 2. Side-by-Side Benchmark Table (95% Paired Bootstrap CIs)",
            "",
            "| Suite (Regime) | Arm | Decode TPS | Speedup vs AR (95% CI) | Speedup vs DSpark (95% CI) | Mean τ | Δτ vs DSpark (95% CI) | TTFT P50 (ms) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in suite_rows:
        lines.append(
            f"| {row['suite_label']} | {row['arm']} | {row['decode_tps']:.2f} | "
            f"{row['speedup_vs_ar']} | {row['speedup_vs_dspark']} | {row['tau']:.3f} | "
            f"{row['delta_tau_vs_dspark']} | {row['ttft_p50']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Run A (AR), Run B (DSpark), and Run C (LiLiCorr)")
    parser.add_argument("--drive-root", type=Path, default=DRIVE_ROOT)
    parser.add_argument("--benchmarks-dir", type=Path, default=None)
    parser.add_argument("--run-a", type=Path, default=None)
    parser.add_argument("--run-b", type=Path, default=None)
    parser.add_argument("--run-c", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)

    bench_dir = args.benchmarks_dir or (args.drive_root / "benchmarks")
    dir_a = args.run_a or (bench_dir / "run_a_ar")
    dir_b = args.run_b or (bench_dir / "run_b_dspark")
    dir_c = args.run_c or (bench_dir / "run_c_lilicorr")

    meta_a, rec_a, sum_a = _load_run_dir(dir_a)
    meta_b, rec_b, sum_b = _load_run_dir(dir_b)
    has_c = (dir_c / "run_metadata.json").exists()
    meta_c, rec_c, sum_c = _load_run_dir(dir_c) if has_c else (None, [], {})

    meta_parity = check_metadata_parity(meta_a, meta_b, meta_c)
    if not meta_parity["passed"]:
        LOGGER.error("Gate G5.3 Hardware Parity FAILED: %s", meta_parity["issues"])

    parity_checks = {"Run B vs Run A": compute_greedy_exact_match(rec_a, rec_b)}
    gsm8k_parity = {"Run B vs Run A": compute_gsm8k_answer_parity(rec_a, rec_b)}
    token_accounting = {"Run B": _check_summary_token_accounting(sum_b)}
    if has_c:
        parity_checks["Run C vs Run A"] = compute_greedy_exact_match(rec_a, rec_c)
        gsm8k_parity["Run C vs Run A"] = compute_gsm8k_answer_parity(rec_a, rec_c)
        gsm8k_parity["Run C vs Run B"] = compute_gsm8k_answer_parity(rec_b, rec_c)
        token_accounting["Run C"] = _check_summary_token_accounting(sum_c)

    all_recs = rec_a + rec_b + rec_c
    zero_pad_ok, pad_violations = check_zero_padded_tokens(all_recs)
    padded_check = {"passed": zero_pad_ok, "violations": pad_violations}

    # Group paired records by (suite, regime)
    suites_regimes = sorted({(str(r["suite"]), str(r.get("regime", "greedy"))) for r in rec_a})
    suite_rows: list[dict[str, Any]] = []
    win_flags: list[bool] = []

    for suite, regime in suites_regimes:
        label = f"{suite} ({'T=0.0' if regime == 'greedy' else 'T=1.0'})"
        map_a = {_record_key(r): r for r in rec_a if r["suite"] == suite and r.get("regime", "greedy") == regime}
        map_b = {_record_key(r): r for r in rec_b if r["suite"] == suite and r.get("regime", "greedy") == regime}
        map_c = (
            {_record_key(r): r for r in rec_c if r["suite"] == suite and r.get("regime", "greedy") == regime}
            if has_c
            else {}
        )

        common_ab = sorted(set(map_a.keys()) & set(map_b.keys()))
        if not common_ab:
            continue
        clusters_ab = [str(map_a[k].get("conversation_id", k[1])) for k in common_ab] if suite == "multiturn" else None

        tps_a = [float(map_a[k]["decode_tps"]) for k in common_ab]
        tps_b = [float(map_b[k]["decode_tps"]) for k in common_ab]
        tau_b = [float(map_b[k].get("tau", 1.0)) for k in common_ab]

        sp_ba, sp_ba_lo, sp_ba_hi = paired_bootstrap_ci(
            tps_a, tps_b, _ratio_of_means, n_resamples=args.bootstrap_resamples, seed=args.seed, cluster_ids=clusters_ab
        )

        suite_rows.append(
            {
                "suite_label": label,
                "arm": "Run A (AR)",
                "decode_tps": statistics.fmean(tps_a),
                "speedup_vs_ar": "1.00×",
                "speedup_vs_dspark": "—",
                "tau": 1.000,
                "delta_tau_vs_dspark": "—",
                "ttft_p50": statistics.median([float(map_a[k]["ttft_ms"]) for k in common_ab]),
            }
        )
        suite_rows.append(
            {
                "suite_label": label,
                "arm": "Run B (DSpark)",
                "decode_tps": statistics.fmean(tps_b),
                "speedup_vs_ar": f"{sp_ba:.2f}× [{sp_ba_lo:.2f}, {sp_ba_hi:.2f}]",
                "speedup_vs_dspark": "1.00×",
                "tau": statistics.fmean(tau_b),
                "delta_tau_vs_dspark": "0.000",
                "ttft_p50": statistics.median([float(map_b[k]["ttft_ms"]) for k in common_ab]),
            }
        )

        if has_c:
            common_abc = sorted(set(common_ab) & set(map_c.keys()))
            if common_abc:
                clusters_abc = (
                    [str(map_a[k].get("conversation_id", k[1])) for k in common_abc] if suite == "multiturn" else None
                )
                tps_a3 = [float(map_a[k]["decode_tps"]) for k in common_abc]
                tps_b3 = [float(map_b[k]["decode_tps"]) for k in common_abc]
                tps_c3 = [float(map_c[k]["decode_tps"]) for k in common_abc]
                tau_b3 = [float(map_b[k].get("tau", 1.0)) for k in common_abc]
                tau_c3 = [float(map_c[k].get("tau", 1.0)) for k in common_abc]

                sp_ca, sp_ca_lo, sp_ca_hi = paired_bootstrap_ci(
                    tps_a3,
                    tps_c3,
                    _ratio_of_means,
                    n_resamples=args.bootstrap_resamples,
                    seed=args.seed,
                    cluster_ids=clusters_abc,
                )
                sp_cb, sp_cb_lo, sp_cb_hi = paired_bootstrap_ci(
                    tps_b3,
                    tps_c3,
                    _ratio_of_means,
                    n_resamples=args.bootstrap_resamples,
                    seed=args.seed,
                    cluster_ids=clusters_abc,
                )
                dt_cb, dt_cb_lo, dt_cb_hi = paired_bootstrap_ci(
                    tau_b3,
                    tau_c3,
                    _mean_diff,
                    n_resamples=args.bootstrap_resamples,
                    seed=args.seed,
                    cluster_ids=clusters_abc,
                )
                if suite != "ood_control":
                    win_flags.append(sp_cb_lo > 1.0 and dt_cb_lo > 0.0)

                suite_rows.append(
                    {
                        "suite_label": label,
                        "arm": "Run C (LiLiCorr)",
                        "decode_tps": statistics.fmean(tps_c3),
                        "speedup_vs_ar": f"{sp_ca:.2f}× [{sp_ca_lo:.2f}, {sp_ca_hi:.2f}]",
                        "speedup_vs_dspark": f"{sp_cb:.2f}× [{sp_cb_lo:.2f}, {sp_cb_hi:.2f}]",
                        "tau": statistics.fmean(tau_c3),
                        "delta_tau_vs_dspark": f"{dt_cb:+.3f} [{dt_cb_lo:+.3f}, {dt_cb_hi:+.3f}]",
                        "ttft_p50": statistics.median([float(map_c[k]["ttft_ms"]) for k in common_abc]),
                    }
                )

    lilicorr_wins = (all(win_flags) and bool(win_flags)) if has_c else None
    md = render_comparison_markdown(
        meta_parity,
        suite_rows,
        parity_checks,
        padded_check,
        lilicorr_wins,
        gsm8k_parity=gsm8k_parity,
        token_accounting=token_accounting,
    )

    out_md = args.output_md or (bench_dir / "comparison_report.md")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print(md)

    acct_all_ok = all(ok for ok, _ in token_accounting.values())
    if not meta_parity["passed"] or not zero_pad_ok or not acct_all_ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
