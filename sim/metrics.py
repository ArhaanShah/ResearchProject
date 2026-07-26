"""
Metrics for scheduling evaluation: JCT quantiles, gap computation, tables.
"""

import numpy as np
from typing import Dict, List, Tuple


def compute_metrics(jct_log: List[Tuple], label: str = "") -> Dict:
    """
    Compute JCT statistics from a log of (job_id, JCT) pairs.

    Returns a dict with mean, median, p95, p99, max, std, and job count.
    """
    jcts = np.array([jct for _, jct in jct_log])

    metrics = {
        "label": label,
        "n_jobs": len(jcts),
        "mean_JCT": float(np.mean(jcts)),
        "median_JCT": float(np.percentile(jcts, 50)),
        "p95_JCT": float(np.percentile(jcts, 95)),
        "p99_JCT": float(np.percentile(jcts, 99)),
        "max_JCT": float(np.max(jcts)),
        "std_JCT": float(np.std(jcts)),
    }

    print(f"\n{'=' * 48}")
    print(f"  {label}")
    print(f"{'=' * 48}")
    print(f"  Jobs:      {metrics['n_jobs']}")
    print(f"  Mean JCT:  {metrics['mean_JCT']:.1f}s")
    print(f"  Median JCT:{metrics['median_JCT']:.1f}s")
    print(f"  P95 JCT:   {metrics['p95_JCT']:.1f}s")
    print(f"  P99 JCT:   {metrics['p99_JCT']:.1f}s")
    print(f"  Max JCT:   {metrics['max_JCT']:.1f}s")
    print(f"{'=' * 48}")

    return metrics


def compute_gap(baseline: Dict, oracle: Dict) -> Dict:
    """
    Compute percentage improvement of oracle over baseline.
    Positive values = oracle is better (lower JCT).
    """
    def _gap(b_val: float, o_val: float) -> float:
        if b_val == 0:
            return 0.0
        return (b_val - o_val) / b_val * 100

    return {
        "gap_mean_pct": _gap(baseline["mean_JCT"], oracle["mean_JCT"]),
        "gap_p95_pct": _gap(baseline["p95_JCT"], oracle["p95_JCT"]),
        "gap_p99_pct": _gap(baseline["p99_JCT"], oracle["p99_JCT"]),
        "gap_median_pct": _gap(baseline["median_JCT"], oracle["median_JCT"]),
    }


def print_gap_table(baseline: Dict, results: Dict[str, Dict]) -> None:
    """
    Print a formatted gap table for paper results.
    baseline: the reference scheduler (typically FIFO)
    results: dict of other schedulers to compare
    """
    baseline_label = baseline.get("label", "Baseline")
    print(f"\n{'=' * 65}")
    print(f"{'Scheduler':<22} {'Mean':>10} {'P95':>10} {'P99':>10}  {'N':>5}")
    print(f"{'-' * 65}")
    print(f"{baseline_label + ' (baseline)':<22} {'—':>10} {'—':>10} {'—':>10}  {baseline['n_jobs']:>5}")
    for name, r in results.items():
        g = compute_gap(baseline, r)
        print(f"{name:<22} "
              f"{g['gap_mean_pct']:>+9.1f}% "
              f"{g['gap_p95_pct']:>+9.1f}% "
              f"{g['gap_p99_pct']:>+9.1f}%  {r['n_jobs']:>5}")
    print(f"{'=' * 65}")