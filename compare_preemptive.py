"""
Head-to-head comparison: preemptive RL vs Pollux-preemptive.

Schedulers compared on the same contended Philly workloads:
  1. SJF-BSBF          – non-preemptive baseline
  2. SRPT              – best-known preemptive heuristic (oracle upper bound)
  3. Pollux-preemptive – Pollux goodput scoring + SRPT gate
  4. RL-preemptive     – trained candidate policy with preemption actions

Usage:
    PYTHONPATH=. .venv/bin/python compare_preemptive.py [--checkpoint PATH]

The script loads the best preemptive RL checkpoint found in models/gpu_rl/.
Pass --checkpoint to point at a specific .pt file.
"""
from __future__ import annotations

import argparse
import copy
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.env import TickEvent
from gpu_env.trace_loader import load_philly_trace
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_env.srpt_scheduler import srpt_schedule
from gpu_env.pollux_preemptive import pollux_preempt_schedule
from gpu_rl import FEATURE_DIM
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.rollout import run_episode


# ---------------------------------------------------------------------------
# Workload helpers
# ---------------------------------------------------------------------------

TRACE_PATH = "trace-data/parsed_philly.csv"


def contended_jobs(num_jobs: int, seed: int, compression: float) -> List:
    base = load_philly_trace(csv_path=TRACE_PATH, num_jobs=num_jobs, seed=seed)
    jobs = copy.deepcopy(base)
    for job in jobs:
        job.arrival_time = job.arrival_time * compression
    return jobs


def make_heuristic_env(jobs: List, scheduler_func, tick: float = 60.0) -> Environment:
    env = Environment(
        num_servers=4, gpus_per_server=4,
        scheduler=scheduler_func,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(0.0, TickEvent())
    return env


def make_rl_env(jobs: List) -> Environment:
    env = Environment(
        num_servers=4, gpus_per_server=4,
        scheduler=None,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
        auto_schedule_events=False,
    )
    env.jobs = copy.deepcopy(jobs)
    env.pending_jobs = []
    env.running_jobs = []
    env.finished_jobs = []
    env.wall_time = 0.0
    env.max_time = float("inf")
    env.timeline.reset()
    env.cluster.reset()
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(180.0, TickEvent())
    return env


# ---------------------------------------------------------------------------
# Run helpers
# ---------------------------------------------------------------------------

def run_heuristic(jobs: List, scheduler_func) -> Dict[str, float]:
    env = make_heuristic_env(jobs, scheduler_func)
    done = False
    while not done:
        _, _, done = env.step()
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    ms = max(j.completion_time for j in env.finished_jobs) if env.finished_jobs else 0.0
    return {
        "avg_jct": float(np.mean(jcts)) if jcts else 0.0,
        "p50_jct": float(np.percentile(jcts, 50)) if jcts else 0.0,
        "p90_jct": float(np.percentile(jcts, 90)) if jcts else 0.0,
        "makespan": ms,
        "jobs_finished": len(env.finished_jobs),
    }


def run_rl(jobs: List, policy, device) -> Dict[str, float]:
    _, summary, _ = run_episode(
        policy, make_rl_env(jobs),
        deterministic=True, collect=False, device=device,
    )
    return summary


# ---------------------------------------------------------------------------
# Checkpoint loader
# ---------------------------------------------------------------------------

def _load_policy(checkpoint: Optional[str], device) -> Optional[CandidateActorCritic]:
    candidates = [
        "models/gpu_rl/srpt_preemptive_best.pt",
        "models/gpu_rl/contended_best.pt",
        "models/gpu_rl/ppo_phase2_fixed_best.pt",
        "models/gpu_rl/bc_srpt_init.pt",
    ]
    if checkpoint:
        candidates = [checkpoint] + candidates
    for path in candidates:
        p = Path(path)
        if not p.exists():
            continue
        try:
            ckpt = torch.load(p, map_location=device, weights_only=False)
            policy = CandidateActorCritic(
                feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4,
                dropout=0.0, architecture="residual",
            ).to(device)
            policy.load_state_dict(ckpt["model_state_dict"])
            policy.eval()
            print(f"Loaded RL policy: {path}")
            return policy
        except Exception as exc:
            print(f"  skip {path}: {exc}")
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="",
                    help="Path to RL checkpoint (falls back to auto-detection).")
    ap.add_argument("--num-jobs", type=int, default=80)
    ap.add_argument("--seeds", type=int, nargs="+",
                    default=[101, 102, 103, 104, 105, 106, 107, 108])
    ap.add_argument("--compressions", type=float, nargs="+",
                    default=[0.15, 0.20, 0.30])
    ap.add_argument("--out-dir", type=str, default="results/preemptive_comparison")
    args = ap.parse_args()

    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rl_policy = _load_policy(args.checkpoint or None, device)

    schedulers = [
        ("SJF-BSBF",          sjf_bsbf_schedule,       False),
        ("SRPT",               srpt_schedule,            False),
        ("Pollux-preemptive",  pollux_preempt_schedule,  False),
    ]
    if rl_policy is not None:
        schedulers.append(("RL-preemptive", None, True))

    # --- per-workload results ---
    rows: List[Dict] = []
    header = f"{'Seed':>5} {'Comp':>6} | " + " | ".join(f"{'  ':>14}{name:<14}" for name, *_ in schedulers)
    print("\n" + "=" * (20 + 30 * len(schedulers)))
    print(f"{'Seed':>5} {'Comp':>6} | " + " | ".join(f"{name:>14}" for name, *_ in schedulers))
    print("-" * (20 + 30 * len(schedulers)))

    for seed in args.seeds:
        for comp in args.compressions:
            jobs = contended_jobs(args.num_jobs, seed, comp)
            row: Dict = {"seed": seed, "comp": comp}
            metrics_by_name: Dict[str, Dict] = {}

            for name, fn, is_rl in schedulers:
                t0 = time.time()
                if is_rl:
                    m = run_rl(jobs, rl_policy, device)
                else:
                    m = run_heuristic(jobs, fn)
                elapsed = time.time() - t0
                metrics_by_name[name] = m
                row[name + "_jct"] = m["avg_jct"]
                row[name + "_ms"] = m["makespan"]

            # Compute improvement vs SJF-BSBF
            sjf_jct = metrics_by_name["SJF-BSBF"]["avg_jct"]
            line = f"{seed:>5} {comp:>6.2f} | "
            for name, *_ in schedulers:
                jct = metrics_by_name[name]["avg_jct"]
                delta = (1 - jct / sjf_jct) * 100 if sjf_jct else 0.0
                row[name + "_d"] = delta
                line += f"{jct:>8.0f}s ({delta:+.1f}%) | "
            print(line)
            rows.append(row)

    # --- aggregate ---
    print("=" * (20 + 30 * len(schedulers)))
    print("\n--- AGGREGATE (mean over all workloads) ---")
    print(f"{'Scheduler':<22} {'mean JCT':>10} {'vs SJF':>9} {'mean MS':>10}")
    print("-" * 55)
    for name, *_ in schedulers:
        mean_jct = np.mean([r[name + "_jct"] for r in rows])
        mean_ms  = np.mean([r[name + "_ms"]  for r in rows])
        mean_d   = np.mean([r[name + "_d"]   for r in rows])
        print(f"  {name:<20} {mean_jct:>10.0f} {mean_d:>+8.1f}% {mean_ms:>10.0f}")

    # --- plot ---
    _plot(rows, schedulers, out_dir)
    print(f"\nPlot saved to {out_dir}/comparison.png")


def _plot(rows, schedulers, out_dir: Path):
    names = [name for name, *_ in schedulers]
    mean_jcts = [np.mean([r[n + "_jct"] for r in rows]) for n in names]
    sjf_jct = mean_jcts[0]  # SJF-BSBF is first

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: avg JCT bar chart
    ax = axes[0]
    colors = ["#5b9bd5", "#ed7d31", "#70ad47", "#e84646"]
    bars = ax.bar(names, mean_jcts, color=colors[: len(names)], edgecolor="black", linewidth=0.6)
    ax.axhline(sjf_jct, color="grey", linestyle="--", linewidth=0.8, label="SJF-BSBF")
    ax.set_ylabel("Mean Avg JCT (s)")
    ax.set_title("Mean JCT — Contended Workloads")
    for bar, jct in zip(bars, mean_jcts):
        d = (1 - jct / sjf_jct) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + sjf_jct * 0.005,
                f"{d:+.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(mean_jcts) * 1.15)
    ax.tick_params(axis="x", rotation=15)

    # Right: per-workload violin / box (improvement vs SJF-BSBF)
    ax = axes[1]
    deltas = [[r[n + "_d"] for r in rows] for n in names[1:]]  # skip SJF itself
    bplot = ax.boxplot(deltas, labels=names[1:], patch_artist=True)
    for patch, color in zip(bplot["boxes"], colors[1:]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8, label="SJF-BSBF")
    ax.set_ylabel("JCT improvement vs SJF-BSBF (%)")
    ax.set_title("Per-workload JCT improvement distribution")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_dir / "comparison.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
