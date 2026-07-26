"""
Benchmark: compare scheduling policies on real Qwen2.5-0.5B multi-LoRA training.

Runs the same set of GSM8K jobs under each scheduler and measures:
  - mean_jct   (mean job completion time — the primary metric)
  - makespan   (total wall time)
  - mean_reward (task performance)

Usage:
    cd /home/devarsh/Work/ResearchProject
    .venv/bin/python -m real_clora.benchmark

The workload uses heterogeneous job lengths (half short=5 steps, half long=20)
so SRPT's advantage is clearly visible.  On a uniform workload all schedulers
give identical JCT (as expected).
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, List

import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num-jobs",      type=int, default=6,
                   help="Number of concurrent LoRA jobs")
    p.add_argument("--short-steps",   type=int, default=4,
                   help="PPO steps for short jobs")
    p.add_argument("--long-steps",    type=int, default=12,
                   help="PPO steps for long jobs")
    p.add_argument("--schedulers",    nargs="+",
                   default=["RoundRobin", "FIFO", "SRPT", "LoadAdaptive"],
                   help="Which schedulers to benchmark")
    p.add_argument("--seed",          type=int, default=42)
    p.add_argument("--out-dir",       type=str, default="real_clora/results")
    p.add_argument("--stagger",       action="store_true",
                   help="Stagger job arrivals by 2s each (tests dynamic scheduling)")
    return p.parse_args()


def run_one_scheduler(scheduler, jobs_data, steps_per_job, stagger, device):
    """Run all jobs under one scheduler. Returns metrics dict."""
    from real_clora.runtime import MultiLoraRuntime

    runtime = MultiLoraRuntime(
        jobs_data=copy.deepcopy(jobs_data),
        total_steps_per_job=None,   # heterogeneous: set per-job below
        stagger_arrivals=stagger,
        device=device,
    )
    # Override total_steps per job for heterogeneous workload
    for job, steps in zip(runtime.jobs, steps_per_job):
        job.total_steps = steps

    print(f"\n  Running {scheduler.name()} ...")
    step_log = []
    wall_start = time.time()
    idle_count = 0

    while not runtime.done():
        job_id = scheduler.next_job(runtime)
        if job_id is None:
            time.sleep(0.05)
            idle_count += 1
            if idle_count > 200:
                print("  WARNING: scheduler idle for too long, breaking")
                break
            continue
        idle_count = 0
        result = runtime.step(job_id)
        step_log.append({
            "job_id": job_id,
            "steps_done": result["steps_done"],
            "reward": result["reward"],
            "step_time_s": result["step_time_s"],
            "wall_s": time.time() - wall_start,
        })
        j = runtime.jobs[job_id]
        status = "DONE" if j.is_done() else f"{j.steps_done}/{j.total_steps}"
        print(f"    job={job_id} {status} reward={result['reward']:+.1f} "
              f"step_time={result['step_time_s']:.1f}s")

    m = runtime.metrics()
    m["step_log"] = step_log
    m["scheduler"] = scheduler.name()
    return m


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load data once (shared across all scheduler runs for fair comparison)
    print("Loading GSM8K ...")
    from real_clora.data_utils import make_heterogeneous_jobs
    jobs_data, steps_per_job = make_heterogeneous_jobs(
        num_jobs=args.num_jobs,
        short_steps=args.short_steps,
        long_steps=args.long_steps,
        seed=args.seed,
    )
    print(f"Jobs: {args.num_jobs}  steps={steps_per_job}")

    # Build scheduler instances
    from real_clora.schedulers import (
        RoundRobinScheduler, FIFOScheduler, SRPTScheduler, LoadAdaptiveScheduler
    )
    scheduler_map = {
        "RoundRobin":    RoundRobinScheduler(),
        "FIFO":          FIFOScheduler(),
        "SRPT":          SRPTScheduler(),
        "LoadAdaptive":  LoadAdaptiveScheduler(),
    }
    schedulers = [scheduler_map[s] for s in args.schedulers if s in scheduler_map]

    all_results: Dict[str, dict] = {}
    for scheduler in schedulers:
        results = run_one_scheduler(
            scheduler, jobs_data, steps_per_job, args.stagger, device
        )
        all_results[scheduler.name()] = results
        # Save incrementally
        with open(out_dir / "benchmark_results.json", "w") as f:
            # strip step_log for the summary file (keep in separate file)
            summary = {k: {kk: vv for kk, vv in v.items() if kk != "step_log"}
                       for k, v in all_results.items()}
            json.dump(summary, f, indent=2)

    _print_table(all_results)
    _save_and_plot(all_results, out_dir)


def _print_table(results: Dict[str, dict]):
    print("\n" + "=" * 60)
    print(f"{'Scheduler':15s}  {'mean_jct':>10s}  {'makespan':>10s}  {'mean_reward':>12s}")
    print("-" * 60)
    # Sort by mean_jct ascending (lower is better)
    for name, m in sorted(results.items(), key=lambda x: x[1].get("mean_jct", 9e9)):
        jct  = m.get("mean_jct", 0)
        ms   = m.get("makespan", 0)
        rew  = m.get("mean_reward", 0)
        print(f"{name:15s}  {jct:10.1f}s  {ms:10.1f}s  {rew:12.3f}")
    print("=" * 60)

    # Print relative improvement vs RoundRobin
    rr_jct = results.get("RoundRobin", {}).get("mean_jct", None)
    if rr_jct and rr_jct > 0:
        print("\nImprovement vs RoundRobin (lower mean_jct is better):")
        for name, m in results.items():
            if name == "RoundRobin":
                continue
            pct = 100 * (rr_jct - m.get("mean_jct", rr_jct)) / rr_jct
            print(f"  {name}: {pct:+.1f}%")


def _save_and_plot(results: Dict[str, dict], out_dir: Path):
    try:
        import matplotlib.pyplot as plt
        import numpy as np

        names = list(results.keys())
        jcts  = [results[n].get("mean_jct", 0) for n in names]
        rews  = [results[n].get("mean_reward", 0) for n in names]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

        colors = ["#e74c3c", "#f39c12", "#2ecc71", "#3498db"][:len(names)]
        ax1.bar(names, jcts, color=colors)
        ax1.set_ylabel("Mean JCT (seconds)")
        ax1.set_title("Mean Job Completion Time\n(lower is better)")
        ax1.tick_params(axis="x", rotation=15)

        ax2.bar(names, rews, color=colors)
        ax2.set_ylabel("Mean Reward (GSM8K accuracy proxy)")
        ax2.set_title("Training Performance\n(higher is better)")
        ax2.tick_params(axis="x", rotation=15)

        plt.tight_layout()
        plt.savefig(out_dir / "benchmark_comparison.png", dpi=120)
        print(f"\nPlot saved → {out_dir}/benchmark_comparison.png")
        plt.close()
    except Exception as e:
        print(f"Plotting skipped: {e}")


if __name__ == "__main__":
    main()
