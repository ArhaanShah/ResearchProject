"""
Capability ablation: how much can deferral (S4) and preemption (S1) improve
over SJF-BSBF on the Philly trace?

Three experiments:
  1. Toy   — corrected 5-GPU example from the hand-worked analysis
  2. Table  — ablation ladder on (a) bursty synthetic + (b) real Philly
  3. Curve  — gap(k) as arrival rate k increases (load sweep on real Philly)

Run:  python -m sim.run_ablation
"""

import json
import os

import numpy as np
import pandas as pd

from sim.cluster import PreemptablePool
from sim.ablation_sim import run_policy_sim
from sim.ablation_policies import (
    sjf_bsbf_policy,
    make_deferral_policy,
    make_srpt_policy,
    make_srpt_backfill_policy,
)
from sim.oracle_optimal import optimal_mean_jct, offline_proxy_bound
from sim.trace_loader import (
    load_philly_trace,
    make_synthetic_trace,
    make_bursty_trace,
    print_trace_stats,
)

RESULTS_DIR = "results/"
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
TRACE_PATH = "trace-data/cluster_job_log"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# Deferral window & preemption config for the ablation runs
W = 300.0        # look-ahead window seconds — roughly 5 min
CKPT = 0.0       # checkpoint cost (0 = free preemption, conservative first-pass)
MAX_P = 3        # max preemptions per job

GPUS = 32        # cluster size for main experiments


# ── helpers ──────────────────────────────────────────────────────────────────

def _pct(base, val):
    if base == 0:
        return 0.0
    return (base - val) / base * 100.0


def _run_ladder(jobs, total_gpus, W=W, ckpt=CKPT, max_p=MAX_P, verbose=True):
    """Run all four ablation policies and return a results dict."""
    pool = PreemptablePool(total_gpus)
    results = {}
    for label, policy in [
        ("SJF-BSBF",        sjf_bsbf_policy),
        (f"Deferral-W{int(W)}", make_deferral_policy(jobs, W=W)),
        ("SRPT",             make_srpt_policy(ckpt, max_p)),
        ("SRPT+Deferral",    make_srpt_backfill_policy(jobs, W=W, checkpoint_cost=ckpt, max_preempts=max_p)),
    ]:
        m = run_policy_sim(jobs, PreemptablePool(total_gpus), policy, label=label, checkpoint_cost=ckpt)
        results[label] = m
        if verbose:
            base = results["SJF-BSBF"]["mean_JCT"] if "SJF-BSBF" in results else m["mean_JCT"]
            print(f"  {label:<22}: mean={m['mean_JCT']:.1f}s  "
                  f"p99={m['p99_JCT']:.1f}s  "
                  f"mkspan={m['makespan']:.1f}s  "
                  f"Δ={_pct(base, m['mean_JCT']):+.1f}%  "
                  f"preempts={m['n_preempts']}")
    return results


def _print_gap_vs_base(results):
    base = results["SJF-BSBF"]["mean_JCT"]
    print(f"\n  {'Scheduler':<22} {'ΔmeanJCT':>10} {'Δp99':>10} {'Δmkspan':>10}  preempts")
    print(f"  {'-'*65}")
    for name, m in results.items():
        dmean = _pct(base, m["mean_JCT"])
        dp99  = _pct(results["SJF-BSBF"]["p99_JCT"], m["p99_JCT"])
        dmks  = _pct(results["SJF-BSBF"]["makespan"], m["makespan"])
        print(f"  {name:<22} {dmean:>+9.1f}% {dp99:>+9.1f}% {dmks:>+9.1f}%  {m['n_preempts']}")


# ── Experiment 1: Toy (corrected 5-GPU hand-worked example) ──────────────────

def experiment_toy():
    print("\n" + "#"*65)
    print("#  Exp 1: Toy example (corrected to 5 GPUs)")
    print("#"*65)

    jobs = [
        {"job_id": 0, "arrival": 0.0, "duration": 1.0, "gpu_demand": 3},  # A
        {"job_id": 1, "arrival": 0.0, "duration": 2.0, "gpu_demand": 1},  # B
        {"job_id": 2, "arrival": 0.0, "duration": 2.0, "gpu_demand": 1},  # C
        {"job_id": 3, "arrival": 0.1, "duration": 0.5, "gpu_demand": 1},  # D
    ]
    GPUS_TOY = 5

    results = _run_ladder(jobs, GPUS_TOY, W=0.2, ckpt=0.0, max_p=2)
    opt = optimal_mean_jct(jobs, GPUS_TOY)

    print(f"\n  Exact non-preemptive optimal: {opt:.4f}h")
    print()
    print(f"  {'Claim':<45}  {'Pass?'}")
    print(f"  {'-'*55}")
    sjf = results["SJF-BSBF"]["mean_JCT"]
    def_m = results["Deferral-W0"]["mean_JCT"] if "Deferral-W0" in results else \
            _run_ladder(jobs, GPUS_TOY, W=0.0, ckpt=0.0, verbose=False)["SJF-BSBF"]["mean_JCT"]
    print(f"  SJF-BSBF == 1.60h                              "
          f"  {'✓' if abs(sjf - 1.6) < 1e-4 else '✗'} ({sjf:.4f})")
    def_v = results["Deferral-W0.2"]["mean_JCT"] if "Deferral-W0.2" in results else results.get("Deferral-W300", {}).get("mean_JCT", "?")
    # just use the first deferral entry
    for k, v in results.items():
        if "Deferral" in k:
            print(f"  Deferral W>0 == 1.525h                         "
                  f"  {'✓' if abs(v['mean_JCT'] - 1.525) < 1e-4 else '✗'} ({v['mean_JCT']:.4f})")
            break
    print(f"  Optimal == 1.525h                              "
          f"  {'✓' if abs(opt - 1.525) < 1e-4 else '✗'} ({opt:.4f})")
    _print_gap_vs_base(results)


# ── Experiment 2: Ablation table (bursty synthetic + real Philly) ────────────

def experiment_ablation_table():
    print("\n" + "#"*65)
    print("#  Exp 2: Ablation table")
    print("#"*65)

    rows = []

    for workload_name, jobs in [
        ("bursty-synthetic", make_bursty_trace(n_waves=10, seed=42)),
        ("philly-real-k8",   load_philly_trace(TRACE_PATH, short_long_mix=True,
                                               n_short=60, n_long=40, seed=42,
                                               arrival_scale=8.0)),
    ]:
        print(f"\n  === {workload_name} ===")
        print_trace_stats(jobs)
        results = _run_ladder(jobs, GPUS)
        _print_gap_vs_base(results)

        base = results["SJF-BSBF"]
        for name, m in results.items():
            rows.append({
                "workload": workload_name,
                "scheduler": name,
                "mean_JCT": round(m["mean_JCT"], 2),
                "p99_JCT": round(m["p99_JCT"], 2),
                "makespan": round(m["makespan"], 2),
                "n_preempts": m["n_preempts"],
                "delta_mean_pct": round(_pct(base["mean_JCT"], m["mean_JCT"]), 2),
                "delta_p99_pct": round(_pct(base["p99_JCT"], m["p99_JCT"]), 2),
                "delta_mkspan_pct": round(_pct(base["makespan"], m["makespan"]), 2),
            })

    df = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, "ablation_table.csv")
    df.to_csv(path, index=False)
    print(f"\n  Saved → {path}")
    return df


# ── Experiment 3: Gap vs load (sweep arrival_scale k on real Philly) ─────────

def experiment_gap_vs_load():
    print("\n" + "#"*65)
    print("#  Exp 3: Gap vs load (arrival_scale sweep)")
    print("#"*65)

    K_VALUES = [1.0, 2.0, 4.0, 8.0, 16.0]
    rows = []

    base_jobs = load_philly_trace(TRACE_PATH, short_long_mix=True,
                                  n_short=60, n_long=40, seed=42,
                                  normalize_time=True, target_span_s=30000.0)

    for k in K_VALUES:
        # Compress arrivals by factor k → higher load
        jobs = [dict(j, arrival=j["arrival"] / k) for j in base_jobs]

        results = _run_ladder(jobs, GPUS, verbose=False)
        proxy = offline_proxy_bound(jobs, GPUS, w_grid=[0.0, W, W*3])

        base_mean = results["SJF-BSBF"]["mean_JCT"]
        row = {"k": k, "n_jobs": len(jobs)}
        for name, m in results.items():
            short = name.replace("Deferral-W300", "S4").replace("SRPT+Deferral", "S1+S4").replace("SRPT", "S1").replace("SJF-BSBF", "baseline")
            row[f"delta_{short}_pct"] = round(_pct(base_mean, m["mean_JCT"]), 2)
            row[f"mean_{short}"] = round(m["mean_JCT"], 1)
        if proxy:
            row["delta_proxy_pct"] = round(_pct(base_mean, proxy["mean_JCT"]), 2)
            row["proxy_label"] = proxy["label"]

        print(f"  k={k:4.0f}  "
              + "  ".join(f"Δ{sched}={row.get(f'delta_{sched}_pct', '?'):+.1f}%"
                          for sched in ["baseline", "S4", "S1", "S1+S4"])
              + (f"  Δproxy={row['delta_proxy_pct']:+.1f}%" if "delta_proxy_pct" in row else ""))
        rows.append(row)

    df = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, "ablation_gap_vs_load.csv")
    df.to_csv(path, index=False)
    print(f"\n  Saved → {path}")
    return df


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  Capability Ablation: SJF-BSBF vs Deferral (S4) vs SRPT (S1)")
    print("=" * 65)

    experiment_toy()
    df_table = experiment_ablation_table()
    df_curve = experiment_gap_vs_load()

    # Wire figures
    try:
        from sim.gen_figures import fig_ablation_bars, fig_gap_vs_load
        fig_ablation_bars(df_table, os.path.join(FIGURES_DIR, "fig_ablation_bars.png"))
        fig_gap_vs_load(df_curve, os.path.join(FIGURES_DIR, "fig_gap_vs_load.png"))
    except Exception as e:
        print(f"  [figures skipped: {e}]")

    print("\n" + "#"*65)
    print("#  ABLATION COMPLETE")
    print("#"*65)
    print(f"\nResults: {RESULTS_DIR}")
    print("  ablation_table.csv")
    print("  ablation_gap_vs_load.csv")
    print(f"\nFigures: {FIGURES_DIR}")
    print("  fig_ablation_bars.png")
    print("  fig_gap_vs_load.png")
