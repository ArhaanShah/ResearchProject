"""
Direct comparison: Preemptive RL vs open-source Pollux scheduler.

Schedulers:
  1. SJF-BSBF          – non-preemptive baseline (our env)
  2. SRPT              – preemptive heuristic oracle (our env)
  3. Pollux            – open-source Pollux allocation algorithm
                         (standalone simulation, no sharing, no preemption)
  4. Pollux+SRPT       – Pollux goodput ranking + SRPT preemption gate (our env)
  5. RL-preemptive     – learned policy with sharing + preemption (our env)

All schedulers run on the same contended Philly workloads so JCT numbers
are directly comparable. Pollux runs its own event-driven sim loop
(gpu_env.pollux.run_pollux_workload) — identical to the open-source
AdaptDL scheduling logic.

Usage:
    PYTHONPATH=. .venv/bin/python test_preemptive_vs_pollux.py
    PYTHONPATH=. .venv/bin/python test_preemptive_vs_pollux.py --checkpoint models/gpu_rl/srpt_preemptive_best.pt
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
from gpu_env.pollux import run_pollux_workload
from gpu_rl import FEATURE_DIM
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.rollout import run_episode

TRACE_PATH = "trace-data/parsed_philly.csv"
NUM_SERVERS = 4
GPUS_PER_SERVER = 4


# ---------------------------------------------------------------------------
# Workload helpers
# ---------------------------------------------------------------------------

def contended_jobs(num_jobs: int, seed: int, compression: float) -> List:
    base = load_philly_trace(csv_path=TRACE_PATH, num_jobs=num_jobs, seed=seed)
    jobs = copy.deepcopy(base)
    for job in jobs:
        job.arrival_time = job.arrival_time * compression
    return jobs


def make_env_heuristic(jobs: List, scheduler_fn) -> Environment:
    env = Environment(
        num_servers=NUM_SERVERS, gpus_per_server=GPUS_PER_SERVER,
        scheduler=scheduler_fn,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(0.0, TickEvent())
    return env


def make_env_rl(jobs: List) -> Environment:
    env = Environment(
        num_servers=NUM_SERVERS, gpus_per_server=GPUS_PER_SERVER,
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
# Runners — each returns a unified metrics dict
# ---------------------------------------------------------------------------

def _env_metrics(env: Environment) -> Dict[str, float]:
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    preempts = sum(j.preempt_count for j in env.finished_jobs)
    ms = max(j.completion_time for j in env.finished_jobs) if env.finished_jobs else 0.0
    return {
        "avg_jct": float(np.mean(jcts)) if jcts else 0.0,
        "p50_jct": float(np.percentile(jcts, 50)) if jcts else 0.0,
        "p90_jct": float(np.percentile(jcts, 90)) if jcts else 0.0,
        "makespan": ms,
        "jobs_finished": len(env.finished_jobs),
        "preemptions": preempts,
    }


def run_heuristic(jobs: List, scheduler_fn) -> Dict[str, float]:
    env = make_env_heuristic(jobs, scheduler_fn)
    done = False
    while not done:
        _, _, done = env.step()
    return _env_metrics(env)


def run_pollux(jobs: List) -> Dict[str, float]:
    """Run the open-source Pollux allocation algorithm (standalone sim loop)."""
    result = run_pollux_workload(
        jobs,
        num_servers=NUM_SERVERS,
        gpus_per_server=GPUS_PER_SERVER,
    )
    jcts = [j.completion_time - j.arrival_time
            for j in result["env"].jobs if j.completion_time >= 0]
    ms = max((j.completion_time for j in result["env"].jobs if j.completion_time >= 0), default=0.0)
    return {
        "avg_jct": float(np.mean(jcts)) if jcts else 0.0,
        "p50_jct": float(np.percentile(jcts, 50)) if jcts else 0.0,
        "p90_jct": float(np.percentile(jcts, 90)) if jcts else 0.0,
        "makespan": ms,
        "jobs_finished": len(jcts),
        "preemptions": 0,
    }


def run_rl(jobs: List, policy, device) -> Dict[str, float]:
    _, summary, env = run_episode(
        policy, make_env_rl(jobs),
        deterministic=True, collect=False, device=device,
    )
    preempts = sum(j.preempt_count for j in env.finished_jobs)
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    summary["p50_jct"] = float(np.percentile(jcts, 50)) if jcts else 0.0
    summary["p90_jct"] = float(np.percentile(jcts, 90)) if jcts else 0.0
    summary["preemptions"] = preempts
    return summary


# ---------------------------------------------------------------------------
# Checkpoint loader
# ---------------------------------------------------------------------------

def load_policy(checkpoint: str, device) -> Optional[CandidateActorCritic]:
    search = [
        checkpoint,
        "models/gpu_rl/srpt_preemptive_best.pt",
        "models/gpu_rl/philly_32gpu_best.pt",
        "models/gpu_rl/ppo_phase2_fixed_best.pt",
        "models/gpu_rl/bc_srpt_init.pt",
    ]
    for path in search:
        if not path or not Path(path).exists():
            continue
        try:
            ckpt = torch.load(path, map_location=device, weights_only=False)
            policy = CandidateActorCritic(
                feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4,
                dropout=0.0, architecture="residual",
            ).to(device)
            policy.load_state_dict(ckpt["model_state_dict"])
            policy.eval()
            print(f"Loaded RL policy: {path}")
            return policy
        except Exception as e:
            print(f"  skip {path}: {e}")
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="")
    ap.add_argument("--num-jobs", type=int, default=40)
    ap.add_argument("--seeds", type=int, nargs="+",
                    default=[101, 102, 103, 104, 105, 106, 107, 108])
    ap.add_argument("--compressions", type=float, nargs="+",
                    default=[0.15, 0.20, 0.30])
    ap.add_argument("--out-dir", type=str, default="results/preemptive_vs_pollux")
    args = ap.parse_args()

    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    policy = load_policy(args.checkpoint, device)

    # Scheduler registry: (display_name, runner_fn)
    schedulers: List[Tuple[str, callable]] = [
        ("SJF-BSBF",      lambda j: run_heuristic(j, sjf_bsbf_schedule)),
        ("SRPT",          lambda j: run_heuristic(j, srpt_schedule)),
        ("Pollux",        run_pollux),
        ("Pollux+SRPT",   lambda j: run_heuristic(j, pollux_preempt_schedule)),
    ]
    if policy is not None:
        schedulers.append(("RL-preemptive", lambda j: run_rl(j, policy, device)))

    # -----------------------------------------------------------------------
    # Run all schedulers on every (seed, compression) workload
    # -----------------------------------------------------------------------
    rows: List[Dict] = []
    col_w = 14
    header = f"{'Seed':>5} {'Comp':>5} | " + " | ".join(f"{n:>{col_w}}" for n, _ in schedulers)
    sep = "=" * len(header)
    print(f"\n{sep}")
    print(header)
    print("-" * len(header))

    for seed in args.seeds:
        for comp in args.compressions:
            jobs = contended_jobs(args.num_jobs, seed, comp)
            row: Dict = {"seed": seed, "comp": comp}
            metrics_map: Dict[str, Dict] = {}

            for name, fn in schedulers:
                t0 = time.time()
                m = fn(jobs)
                row[name] = m
                metrics_map[name] = m

            sjf_jct = metrics_map["SJF-BSBF"]["avg_jct"]
            line = f"{seed:>5} {comp:>5.2f} | "
            for name, _ in schedulers:
                jct = metrics_map[name]["avg_jct"]
                delta = (1 - jct / sjf_jct) * 100 if sjf_jct else 0.0
                row[name + "_d"] = delta
                line += f"{jct:>7.0f}s({delta:+.1f}%) | "
            print(line)
            rows.append(row)

    # -----------------------------------------------------------------------
    # Aggregate summary
    # -----------------------------------------------------------------------
    print(sep)
    print(f"\n{'Scheduler':<20} {'mean JCT':>10} {'vs SJF':>9} {'p90 JCT':>10} {'makespan':>10} {'preempts':>9}")
    print("-" * 72)
    for name, _ in schedulers:
        mean_jct  = np.mean([r[name]["avg_jct"]    for r in rows])
        mean_p90  = np.mean([r[name]["p90_jct"]    for r in rows])
        mean_ms   = np.mean([r[name]["makespan"]   for r in rows])
        mean_pre  = np.mean([r[name]["preemptions"] for r in rows])
        mean_d    = np.mean([r[name + "_d"]         for r in rows])
        print(f"  {name:<18} {mean_jct:>10.0f} {mean_d:>+8.1f}% {mean_p90:>10.0f} {mean_ms:>10.0f} {mean_pre:>9.1f}")

    # -----------------------------------------------------------------------
    # Plot
    # -----------------------------------------------------------------------
    _plot(rows, schedulers, out_dir)
    print(f"\nPlot saved → {out_dir}/comparison.png")


def _plot(rows, schedulers, out_dir: Path):
    names = [n for n, _ in schedulers]
    colors = ["#5b9bd5", "#ed7d31", "#a9d18e", "#70ad47", "#e84646"]

    mean_jcts = [np.mean([r[n]["avg_jct"]  for r in rows]) for n in names]
    mean_p90s = [np.mean([r[n]["p90_jct"]  for r in rows]) for n in names]
    sjf_jct   = mean_jcts[0]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # — Mean avg JCT bar —
    ax = axes[0]
    bars = ax.bar(names, mean_jcts, color=colors[:len(names)],
                  edgecolor="black", linewidth=0.6)
    ax.axhline(sjf_jct, color="grey", linestyle="--", linewidth=0.8)
    for bar, jct in zip(bars, mean_jcts):
        d = (1 - jct / sjf_jct) * 100
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + sjf_jct * 0.01,
                f"{d:+.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Mean Avg JCT (s)")
    ax.set_title("Mean Avg JCT — Contended Workloads")
    ax.set_ylim(0, max(mean_jcts) * 1.18)
    ax.tick_params(axis="x", rotation=20)

    # — P90 JCT bar —
    ax = axes[1]
    bars = ax.bar(names, mean_p90s, color=colors[:len(names)],
                  edgecolor="black", linewidth=0.6)
    ax.axhline(mean_p90s[0], color="grey", linestyle="--", linewidth=0.8)
    for bar, p90 in zip(bars, mean_p90s):
        d = (1 - p90 / mean_p90s[0]) * 100
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + mean_p90s[0] * 0.01,
                f"{d:+.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Mean P90 JCT (s)")
    ax.set_title("P90 JCT (tail latency) — Contended Workloads")
    ax.set_ylim(0, max(mean_p90s) * 1.18)
    ax.tick_params(axis="x", rotation=20)

    # — Per-workload improvement distribution boxplot —
    ax = axes[2]
    non_sjf = names[1:]
    deltas = [[r[n + "_d"] for r in rows] for n in non_sjf]
    bplot = ax.boxplot(deltas, tick_labels=non_sjf, patch_artist=True)
    for patch, color in zip(bplot["boxes"], colors[1:]):
        patch.set_facecolor(color); patch.set_alpha(0.75)
    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8, label="SJF-BSBF")
    ax.set_ylabel("JCT improvement vs SJF-BSBF (%)")
    ax.set_title("Per-workload JCT improvement distribution")
    ax.legend(fontsize=8)
    ax.tick_params(axis="x", rotation=20)

    plt.suptitle("Preemptive RL vs Pollux (open-source) — Contended Philly Workloads",
                 fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(out_dir / "comparison.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
