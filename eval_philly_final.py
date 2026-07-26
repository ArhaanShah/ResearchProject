"""
Final evaluation sweep for paper:
  - Compares RL vs SJF-BSBF vs SRPT across k values (0.04 – 1.0)
  - Uses consistent auto_schedule_events=False for RL, auto=True for baselines
  - Saves results to results/philly_final_results.csv + generates figures

Usage:
    .venv/bin/python eval_philly_final.py [--checkpoint path]
    .venv/bin/python eval_philly_final.py --checkpoint models/gpu_rl/philly_32gpu_best.pt
"""
import argparse
import copy
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.env import TickEvent
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_env.srpt_scheduler import srpt_schedule
from gpu_env.trace_loader import load_philly_trace
from gpu_rl import FEATURE_DIM
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.rollout import run_episode

BASE_JOBS = None

K_VALUES = [0.04, 0.0625, 0.08, 0.10, 0.125, 0.15, 0.20, 0.30, 0.50, 1.0]
NUM_GPUS = 32
SERVERS   = 8
GPUS_PER  = 4


def scale_trace(base_jobs, k: float):
    jobs = copy.deepcopy(base_jobs)
    for i in range(1, len(jobs)):
        delta = base_jobs[i].arrival_time - base_jobs[i-1].arrival_time
        jobs[i].arrival_time = jobs[i-1].arrival_time + delta * k
    return jobs


def run_baseline(jobs, scheduler) -> dict:
    jobs = copy.deepcopy(jobs)
    env = Environment(
        num_servers=SERVERS, gpus_per_server=GPUS_PER,
        scheduler=scheduler,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
        auto_schedule_events=True,
    )
    env.jobs = jobs
    env.pending_jobs = []
    env.running_jobs = []
    env.finished_jobs = []
    env.wall_time = 0.0
    env.max_time = float("inf")
    env.timeline.reset()
    env.cluster.reset()
    for job in jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(0.0, TickEvent())
    done = False
    while not done:
        _, _, done = env.step()
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    makespan = max(j.completion_time for j in env.finished_jobs) if env.finished_jobs else 0.0
    return {
        "avg_jct": sum(jcts) / len(jcts) if jcts else 0.0,
        "p90_jct": float(np.percentile(jcts, 90)) if jcts else 0.0,
        "makespan": makespan,
    }


def make_rl_env(jobs):
    jobs = copy.deepcopy(jobs)
    env = Environment(
        num_servers=SERVERS, gpus_per_server=GPUS_PER,
        scheduler=None,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
        auto_schedule_events=False,
    )
    env.jobs = jobs
    env.pending_jobs = []
    env.running_jobs = []
    env.finished_jobs = []
    env.wall_time = 0.0
    env.max_time = float("inf")
    env.timeline.reset()
    env.cluster.reset()
    for job in jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(env.wall_time + 60.0, TickEvent())
    return env


def eval_rl(policy, jobs, device) -> dict:
    env = make_rl_env(jobs)
    _, summary, _ = run_episode(
        policy, env,
        deterministic=True, collect=False,
        device=device,
    )
    # Get p90
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    summary["p90_jct"] = float(np.percentile(jcts, 90)) if jcts else 0.0
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/gpu_rl/philly_32gpu_best.pt")
    parser.add_argument("--csv", default="results/philly_final_results.csv")
    parser.add_argument("--fig", default="results/philly_final_plot.png")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)

    # Load trace
    base_jobs = load_philly_trace("trace-data/parsed_philly.csv", num_jobs=100, seed=42)
    print(f"Loaded {len(base_jobs)} Philly jobs")

    # Load RL checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    policy = CandidateActorCritic(
        feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4,
        dropout=0.0, architecture="residual",
    )
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()
    if device.type == "cuda":
        policy = policy.to(device)
    ep = ckpt.get("episode", "?")
    print(f"Checkpoint: ep={ep}, best_jct={ckpt.get('best_eval_jct', '?')}")
    print()

    rows = []
    print(f"  {'k':>6}  {'util%':>6}  {'SJF':>8}  {'SRPT':>8}  {'RL':>8}  {'ΔRL-SJF':>9}  {'ΔSRPT-SJF':>10}")
    print("  " + "-"*65)

    for k in K_VALUES:
        jobs = scale_trace(base_jobs, k)

        # Approximate utilization
        total_work = sum(j.num_iters * j.t_iter_solo() for j in jobs)
        total_span = max(j.arrival_time for j in jobs) - min(j.arrival_time for j in jobs)
        util = (total_work / max(total_span, 1.0)) / NUM_GPUS * 100 if total_span > 0 else 0.0

        sjf  = run_baseline(jobs, sjf_bsbf_schedule)
        srpt = run_baseline(jobs, srpt_schedule)
        rl   = eval_rl(policy, jobs, device)

        d_rl   = (1.0 - rl["avg_jct"]   / sjf["avg_jct"]) * 100
        d_srpt = (1.0 - srpt["avg_jct"] / sjf["avg_jct"]) * 100

        print(f"  {k:>6.4f}  {util:>5.0f}%  {sjf['avg_jct']:>8.0f}s  "
              f"{srpt['avg_jct']:>8.0f}s  {rl['avg_jct']:>8.0f}s  "
              f"{d_rl:>+8.1f}%  {d_srpt:>+9.1f}%")

        rows.append({
            "k": k,
            "util_pct": util,
            "sjf_avg_jct": sjf["avg_jct"],
            "sjf_p90_jct": sjf["p90_jct"],
            "sjf_makespan": sjf["makespan"],
            "srpt_avg_jct": srpt["avg_jct"],
            "srpt_p90_jct": srpt["p90_jct"],
            "srpt_makespan": srpt["makespan"],
            "rl_avg_jct": rl["avg_jct"],
            "rl_p90_jct": rl["p90_jct"],
            "rl_makespan": rl["makespan"],
            "rl_gain_pct": d_rl,
            "srpt_gain_pct": d_srpt,
        })

    df = pd.DataFrame(rows)
    df.to_csv(args.csv, index=False)
    print(f"\nSaved to {args.csv}")

    # Paper-quality figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.plot(df["k"], df["sjf_avg_jct"],  "o-", label="SJF-BSBF", color="gray", linewidth=2)
    ax.plot(df["k"], df["srpt_avg_jct"], "s--", label="SRPT (oracle)", color="green", linewidth=2)
    ax.plot(df["k"], df["rl_avg_jct"],   "^-", label="RL (ours)", color="royalblue", linewidth=2)
    ax.set_xlabel("Arrival compression factor k")
    ax.set_ylabel("Mean JCT (s)")
    ax.set_title("Mean JCT vs Load (Philly trace, 32 GPUs)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale("log")

    ax = axes[1]
    ax.axhline(0, color="gray", linestyle="-", linewidth=1)
    ax.axhline(15, color="red", linestyle="--", linewidth=1, label="15% target")
    ax.plot(df["k"], df["rl_gain_pct"],   "^-", label="RL gain vs SJF", color="royalblue", linewidth=2)
    ax.plot(df["k"], df["srpt_gain_pct"], "s--", label="SRPT gain vs SJF", color="green", linewidth=2, alpha=0.7)
    ax.fill_between(df["k"], df["rl_gain_pct"], 0,
                    where=(df["rl_gain_pct"] > 0), alpha=0.15, color="royalblue")
    ax.set_xlabel("Arrival compression factor k")
    ax.set_ylabel("JCT improvement vs SJF-BSBF (%)")
    ax.set_title("JCT Gain vs Load")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale("log")

    plt.tight_layout()
    plt.savefig(args.fig, dpi=150, bbox_inches="tight")
    print(f"Figure saved to {args.fig}")

    # Print summary for paper
    k08 = df[df["k"] == 0.08].iloc[0]
    print(f"\n=== Paper headline numbers (k=0.08, {NUM_GPUS} GPUs) ===")
    print(f"  SJF-BSBF: {k08['sjf_avg_jct']:.0f}s")
    print(f"  SRPT:     {k08['srpt_avg_jct']:.0f}s  ({k08['srpt_gain_pct']:+.1f}% vs SJF)")
    print(f"  RL:       {k08['rl_avg_jct']:.0f}s  ({k08['rl_gain_pct']:+.1f}% vs SJF)")


if __name__ == "__main__":
    main()
