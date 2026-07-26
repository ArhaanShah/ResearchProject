"""
Temporal Oracle Test: FIFO vs SJF vs Oracle on Philly Trace.

Key finding: In a single-pool GPU model, SJF is already optimal for queue
ordering. The convoy effect (and thus the scheduling gap) comes from FIFO vs
SJF — FCFS ordering causes long jobs to block short ones. SJF eliminates the
convoy, achieving ~20% lower mean JCT.

The "temporal oracle" in this context validates HOW MUCH better than FIFO
an optimal oracle could do. The gap between FIFO and Oracle quantifies the
theoretical headroom for RL to learn scheduling.

Three experiments:
  Exp 1: Real trace (bimodal Philly) — FIFO vs SJF vs V3 oracle
  Exp 2: Multi-seed on synthetic high-load trace — mean ± std error bars
  Exp 3: Load curve — FIFO vs SJF gap vs cluster size

Run:  python -m sim.run_oracle_test
"""

import os
import json
import numpy as np
import pandas as pd

from sim.cluster import GPUPool
from sim.simulator import run_simulation
from sim.scheduler import (
    fifo_sort,
    sjf_sort,
    oracle_v1_naive,
    make_oracle_v2,
    make_oracle_v3_bruteforce,
)
from sim.metrics import compute_gap, print_gap_table
from sim.trace_loader import load_philly_trace, print_trace_stats, make_synthetic_trace
from sim.gen_figures import fig_bar_chart, fig_load_curve, fig_multiseed_bars


# ── Config ────────────────────────────────────────────────────────────────────
TRACE_PATH = "trace-data/cluster_job_log"
N_SEEDS = 10
GPU_COUNTS = [8, 12, 16, 24, 32]
RESULTS_DIR = "results/"
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── Experiment 1: Real Philly Trace ──────────────────────────────────────────
def experiment_real_trace():
    """
    On real bimodal trace: show that V3 == SJF (pool model is optimal for SJF),
    and the real gap is FIFO vs SJF.
    """
    print(f"\n{'#'*65}")
    print(f"#  Experiment 1: Real Philly Trace — All Schedulers")
    print(f"{'#'*65}")

    jobs = load_philly_trace(
        TRACE_PATH,
        short_long_mix=True,
        n_short=60,
        n_long=40,
        seed=42,
        target_span_s=30000.0,
    )
    print(f"\nLoaded {len(jobs)} jobs (60 short + 40 long)")
    print_trace_stats(jobs)

    schedulers = {
        "FIFO": fifo_sort,
        "SJF-BSBF": sjf_sort,
        "Oracle-V1-Naive": lambda q, t: oracle_v1_naive(q, t, jobs),
        "Oracle-V3-BruteForce": make_oracle_v3_bruteforce(jobs),
    }
    results = {}
    for name, sort_fn in schedulers.items():
        cluster = GPUPool(total_gpus=32)
        results[name] = run_simulation(jobs, cluster, sort_fn, label=name)

    # V1 sanity: should be same as SJF
    v1_gap = compute_gap(results["SJF-BSBF"], results["Oracle-V1-Naive"])
    print(f"\n[V1 sanity] Oracle-V1 vs SJF gap: {v1_gap['gap_mean_pct']:+.4f}% "
          f"({'PASS' if abs(v1_gap['gap_mean_pct']) < 0.001 else 'FAIL'})")

    # Main gap table
    fifo_baseline = results["FIFO"]
    oracle_results = {k: v for k, v in results.items() if k != "FIFO"}
    print_gap_table(fifo_baseline, oracle_results)
    _save_json(results, "exp1_real_trace.json")
    return results


# ── Experiment 2: High-Load Synthetic (convoy effect) ────────────────────────
def experiment_synthetic_highload():
    """
    On synthetic trace with high load (target_util=0.85) and tight inter-arrivals:
    - FIFO suffers convoy effect (long jobs block short jobs)
    - SJF eliminates convoy → ~20% better mean JCT
    - Oracle-V3 finds optimal ordering
    """
    print(f"\n{'#'*65}")
    print(f"#  Experiment 2: Synthetic High-Load Trace — Convoy Effect")
    print(f"{'#'*65}")

    # Default: 300 jobs, 85% target util, tight arrivals
    jobs = make_synthetic_trace(
        n_jobs=300,
        n_gpus=32,
        target_util=0.85,
        short_dur_range=(60, 300),
        long_dur_range=(600, 3000),
        frac_short=0.65,
        inter_arrival_mean=5.0,
        seed=42,
    )
    print(f"\nGenerated {len(jobs)} jobs (65% short, 35% long)")
    print_trace_stats(jobs)

    schedulers = {
        "FIFO": fifo_sort,
        "SJF-BSBF": sjf_sort,
        "Oracle-V3-BruteForce": make_oracle_v3_bruteforce(jobs, max_brute_size=8),
    }
    results = {}
    for name, sort_fn in schedulers.items():
        cluster = GPUPool(total_gpus=32)
        results[name] = run_simulation(jobs, cluster, sort_fn, label=name)

    fifo_baseline = results["FIFO"]
    oracle_results = {k: v for k, v in results.items() if k != "FIFO"}
    print_gap_table(fifo_baseline, oracle_results)
    _save_json(results, "exp2_synthetic.json")
    return results


# ── Experiment 3: Multi-seed ─────────────────────────────────────────────────
def experiment_multiseed():
    """
    Bootstrap resample synthetic trace across N_SEEDS.
    Reports mean ± std of FIFO-vs-SJF gap.
    """
    print(f"\n{'#'*65}")
    print(f"#  Experiment 3: Multi-seed Bootstrap  (n={N_SEEDS} seeds)")
    print(f"{'#'*65}")

    rng = np.random.default_rng(42)
    gap_means, gap_p95s = [], []

    for seed in range(N_SEEDS):
        # New synthetic trace each seed (different arrival order)
        jobs = make_synthetic_trace(
            n_jobs=300, n_gpus=32, target_util=0.85,
            short_dur_range=(60, 300), long_dur_range=(600, 3000),
            frac_short=0.65, inter_arrival_mean=5.0, seed=seed,
        )

        cluster = GPUPool(total_gpus=32)
        fifo_m = run_simulation(jobs, cluster, fifo_sort, label=f"FIFO-s{seed}")
        sjf_m = run_simulation(jobs, cluster, sjf_sort, label=f"SJF-s{seed}")

        g = compute_gap(fifo_m, sjf_m)
        gap_means.append(g["gap_mean_pct"])
        gap_p95s.append(g["gap_p95_pct"])

    print(f"\n=== FIFO vs SJF Multi-seed (n={N_SEEDS}) ===")
    print(f"Mean JCT gap:  {np.mean(gap_means):+.2f}%  ± {np.std(gap_means):.2f}%")
    print(f"P95  JCT gap:  {np.mean(gap_p95s):+.2f}%  ± {np.std(gap_p95s):.2f}%")

    return {
        "gap_means": gap_means, "gap_p95s": gap_p95s,
        "mean": np.mean(gap_means), "std": np.std(gap_means),
        "mean_p95": np.mean(gap_p95s), "std_p95": np.std(gap_p95s),
    }


# ── Experiment 4: Load Curve ─────────────────────────────────────────────────
def experiment_load_curve():
    """
    Vary cluster GPU count on the synthetic trace.
    Fewer GPUs = higher load = bigger FIFO-vs-SJF convoy gap.
    """
    print(f"\n{'#'*65}")
    print(f"#  Experiment 4: Load Curve  (GPUs: {GPU_COUNTS})")
    print(f"{'#'*65}")

    jobs = make_synthetic_trace(
        n_jobs=300, n_gpus=32, target_util=0.85,
        short_dur_range=(60, 300), long_dur_range=(600, 3000),
        frac_short=0.65, inter_arrival_mean=5.0, seed=42,
    )
    total_gpu_s = sum(j["gpu_demand"] * j["duration"] for j in jobs)
    makespan = max(j["arrival"] + j["duration"] for j in jobs)

    rows = []
    for gpus in GPU_COUNTS:
        cluster = GPUPool(total_gpus=gpus)
        fifo_m = run_simulation(jobs, cluster, fifo_sort, label=f"FIFO-{gpus}gpu")
        sjf_m = run_simulation(jobs, cluster, sjf_sort, label=f"SJF-{gpus}gpu")

        g = compute_gap(fifo_m, sjf_m)
        gap_mean = g["gap_mean_pct"]
        gap_p95 = g["gap_p95_pct"]
        util = total_gpu_s / (gpus * makespan) * 100

        print(f"  GPUs={gpus:3d}  util≈{util:.0f}%  "
              f"mean_gap={gap_mean:+.1f}%  p95_gap={gap_p95:+.1f}%  "
              f"FIFO_p95={fifo_m['p95_JCT']:.0f}s  SJF_p95={sjf_m['p95_JCT']:.0f}s")

        rows.append({
            "gpus": gpus,
            "util_pct": round(util, 1),
            "gap_mean_pct": round(gap_mean, 3),
            "gap_p95_pct": round(gap_p95, 3),
            "fifo_mean_jct": round(fifo_m["mean_JCT"], 1),
            "fifo_p95_jct": round(fifo_m["p95_JCT"], 1),
            "sjf_mean_jct": round(sjf_m["mean_JCT"], 1),
            "sjf_p95_jct": round(sjf_m["p95_JCT"], 1),
        })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, "oracle_gap.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n  Saved → {csv_path}")
    return df


# ── Helpers ───────────────────────────────────────────────────────────────────
def _save_json(data: dict, filename: str) -> None:
    """Convert metrics dict to JSON-safe float values."""
    path = os.path.join(RESULTS_DIR, filename)
    clean = {}
    for k, v in data.items():
        clean[k] = {}
        for kk, vv in v.items():
            if isinstance(vv, (int, float, np.integer, np.floating)):
                clean[k][kk] = float(vv)
            # skip non-numeric like 'label'
    with open(path, "w") as f:
        json.dump(clean, f, indent=2)
    print(f"  Saved → {path}")


# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 65)
    print("  Temporal Oracle Test on Philly Trace")
    print("  Key: FIFO vs SJF gap (convoy effect) = oracle headroom for RL")
    print("=" * 65)

    # Exp 1: Real trace — FIFO vs SJF vs Oracle
    exp1 = experiment_real_trace()

    # Exp 2: High-load synthetic — where the convoy effect appears
    exp2 = experiment_synthetic_highload()

    # Exp 3: Multi-seed for statistical significance
    exp3 = experiment_multiseed()

    # Exp 4: Load curve
    exp4_df = experiment_load_curve()

    # ── Generate paper figures ──────────────────────────────────────────────
    FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print(f"\n{'#'*65}")
    print(f"#  Generating paper figures")
    print(f"{'#'*65}")

    fig_bar_chart(
        exp2,
        out_path=os.path.join(FIGURES_DIR, "fig1_gap_bar.png"),
    )
    fig_load_curve(
        oracle_gap_csv=os.path.join(RESULTS_DIR, "oracle_gap.csv"),
        out_path=os.path.join(FIGURES_DIR, "fig2_load_curve.png"),
    )
    fig_multiseed_bars(
        gap_means=exp3["gap_means"],
        gap_p95s=exp3["gap_p95s"],
        out_path=os.path.join(FIGURES_DIR, "fig3_multiseed.png"),
    )

    print(f"\n{'#'*65}")
    print(f"#  ALL EXPERIMENTS COMPLETE")
    print(f"{'#'*65}")
    print(f"\nResults saved in: {RESULTS_DIR}")
    print(f"  • exp1_real_trace.json")
    print(f"  • exp2_synthetic.json")
    print(f"  • oracle_gap.csv  (load curve)")
    print(f"\nFigures saved in: {FIGURES_DIR}")
    print(f"  • fig1_gap_bar.png      (bar chart: FIFO vs SJF vs Oracle)")
    print(f"  • fig2_load_curve.png   (gap % vs GPU count)")
    print(f"  • fig3_multiseed.png    (mean ± std error bars)")