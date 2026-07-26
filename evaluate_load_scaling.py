"""
Evaluate scheduling algorithms across load factors using the real Philly trace.

Heuristics (Tiresias, SJF-FFS, SJF-BSBF) always run.
RL-BSBF is included if a trained checkpoint is found; otherwise skipped.
"""

import copy
import sys
import os
from pathlib import Path
from typing import List, Tuple, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.env import TickEvent
from gpu_env.trace_loader import load_philly_trace
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_env.sjf_ffs import schedule as sjf_ffs_schedule
from tiresias import tiresias_schedule
from train_highload import scale_trace_arrivals, make_philly_env


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utilization(env: Environment, total_gpus: int = 16) -> float:
    if not env.finished_jobs:
        return 0.0
    makespan = (max(j.completion_time for j in env.finished_jobs)
                - min(j.arrival_time for j in env.finished_jobs))
    total_gpu_time = sum(
        (j.completion_time - j.start_time) * j.num_gpus
        for j in env.finished_jobs
    )
    return total_gpu_time / (makespan * total_gpus) if makespan > 0 else 0.0


def run_heuristic(jobs: List, scheduler_func) -> Tuple[float, float]:
    is_tiresias = scheduler_func.__name__ == "tiresias_schedule"
    env = Environment(
        num_servers=4,
        gpus_per_server=4,
        scheduler=scheduler_func,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
        tick_interval=30.0 if is_tiresias else None,
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    # Seed an initial tick so the scheduler fires even before the first arrival.
    env.timeline.push(0.0, TickEvent())

    done = False
    while not done:
        _, _, done = env.step()

    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    avg_jct = sum(jcts) / len(jcts) if jcts else 0.0
    return avg_jct, _utilization(env)


def run_rl_bsbf(jobs: List, policy) -> Tuple[float, float]:
    import torch
    from gpu_rl.rollout import run_episode

    env = make_philly_env(jobs, k_factor=1.0)
    env.jobs = copy.deepcopy(jobs)
    env.pending_jobs = []
    env.running_jobs = []
    env.finished_jobs = []
    env.wall_time = 0.0
    env.timeline.reset()
    env.cluster.reset()
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(env.wall_time + 30.0, TickEvent())

    device = torch.device("cpu")
    _, summary, env_out = run_episode(
        policy, env,
        deterministic=True,
        collect=False,
        device=device,
    )
    return summary["avg_jct"], _utilization(env_out)


def _load_rl_policy():
    """Return a loaded RL policy or None if no checkpoint is available."""
    try:
        import torch
        from gpu_rl.policy import CandidateActorCritic
    except ImportError:
        return None

    checkpoint_candidates = [
        Path("models/gpu_rl/ppo_phase2_fixed_best.pt"),
        Path("models/gpu_rl/ppo_phase2_best.pt"),
        Path("models/gpu_rl/best_bimodal.pt"),
        Path("models/gpu_rl/contended_best.pt"),
        Path("models/gpu_rl/best.pt"),
        Path("models/gpu_rl/best_highload.pt"),
        Path("models/gpu_rl/best_deep.pt"),
    ]
    policy_path = next((p for p in checkpoint_candidates if p.exists()), None)
    if policy_path is None:
        return None

    try:
        policy = CandidateActorCritic()
        ckpt = torch.load(policy_path, map_location="cpu", weights_only=False)
        policy.load_state_dict(ckpt["model_state_dict"])
        policy.eval()
        print(f"Loaded RL policy from {policy_path}")
        return policy
    except Exception as e:
        print(f"Could not load RL policy ({e}); skipping RL-BSBF.")
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    trace_path = "trace-data/parsed_philly.csv"
    if not os.path.exists(trace_path):
        print(f"Trace not found at {trace_path}. Run parse_trace.py first.")
        sys.exit(1)

    print(f"Loading Philly trace from {trace_path} ...")
    base_jobs = load_philly_trace(csv_path=trace_path, num_jobs=100, seed=42)
    print(f"  Loaded {len(base_jobs)} jobs | "
          f"arrival span {(max(j.arrival_time for j in base_jobs) - min(j.arrival_time for j in base_jobs))/3600:.1f}h")

    rl_policy = _load_rl_policy()

    load_multipliers = [1.5, 1.2, 1.0, 0.8, 0.6, 0.4, 0.3]

    jct_tiresias, jct_sjf_bsbf, jct_sjf_ffs, jct_rl_bsbf = [], [], [], []

    header = (f"{'k':>5s} | {'Tiresias':>12s} | {'SJF-FFS':>12s} | "
              f"{'SJF-BSBF':>12s}" +
              (f" | {'RL-BSBF':>12s} | {'Δ vs SJF':>10s}" if rl_policy else ""))
    print(f"\n{header}")
    print("-" * len(header))

    for k in load_multipliers:
        jobs = scale_trace_arrivals(base_jobs, k)

        jct_t, _ = run_heuristic(jobs, tiresias_schedule)
        jct_ffs, _ = run_heuristic(jobs, sjf_ffs_schedule)
        jct_s, _ = run_heuristic(jobs, sjf_bsbf_schedule)

        row = f"{k:5.1f} | {jct_t:10.2f}s | {jct_ffs:10.2f}s | {jct_s:10.2f}s"

        if rl_policy is not None:
            jct_r, _ = run_rl_bsbf(jobs, rl_policy)
            red_sjf = (1 - jct_r / jct_s) * 100 if jct_s > 0 else 0.0
            row += f" | {jct_r:10.2f}s | {red_sjf:+8.1f}%"
            jct_rl_bsbf.append(jct_r)
        else:
            jct_rl_bsbf.append(None)

        print(row)
        jct_tiresias.append(jct_t)
        jct_sjf_ffs.append(jct_ffs)
        jct_sjf_bsbf.append(jct_s)

    # Normalised load axis: k=1.5 → 67%, k=1.0 → 100%, k=0.3 → 333%
    normalized_loads = [round(100.0 / k) for k in load_multipliers]

    plt.figure(figsize=(9, 6))
    plt.plot(normalized_loads, jct_tiresias, label="Tiresias",
             marker="o", color="red",        linewidth=2)
    plt.plot(normalized_loads, jct_sjf_ffs,  label="SJF-FFS",
             marker="v", color="tab:orange", linewidth=2)
    plt.plot(normalized_loads, jct_sjf_bsbf, label="SJF-BSBF",
             marker="s", color="darkorange", linewidth=2)
    if any(v is not None for v in jct_rl_bsbf):
        plt.plot(normalized_loads, jct_rl_bsbf, label="RL-BSBF",
                 marker="^", color="blue",       linewidth=2)

    plt.axvline(x=100, color="green",  linestyle="--", alpha=0.6, label="Nominal Load (100%)")
    plt.axvline(x=167, color="purple", linestyle="--", alpha=0.6, label="High Load Inflection (167%)")

    plt.title("Queueing Curve: Avg JCT vs Cluster Load\n(Philly Trace, 16-GPU Cluster)",
              fontsize=13, fontweight="bold")
    plt.xlabel("Normalised Cluster Load (%)", fontsize=12)
    plt.ylabel("Average Job Completion Time (s)", fontsize=12)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    plt.legend(fontsize=11, loc="upper left")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig("load_sweep.png", dpi=300)
    print("\nSaved load_sweep.png")
