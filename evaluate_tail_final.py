"""
Final evaluation script for tail-aware RL training.

Reports per load avg / p95 / p99 JCT for RL vs SJF-BSBF and deltas on:
1. 240-job fixed eval set
2. N random 90-job windows (mean ± std for significance)

Usage:
    python evaluate_tail_final.py
"""
import copy
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.env import TickEvent
from gpu_env.job import DDLJob
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_rl import FEATURE_DIM
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.rollout import run_episode

from train_final_rl import dict_to_job, load_json_jobs

EVAL_XIS = [0.8, 1.0, 1.2, 1.5, 1.8, 2.2]
NUM_RANDOM_WINDOWS = 20


def scale_jobs_load(jobs: List[DDLJob], xi: float) -> List[DDLJob]:
    compression = 1.0 / max(0.1, xi)
    scaled = copy.deepcopy(jobs)
    for j in scaled:
        j.arrival_time *= compression
    return scaled


def make_env(jobs: List[DDLJob]) -> Environment:
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=None,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs), auto_schedule_events=False,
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


def sjf_bsbf_run(jobs: List[DDLJob]) -> Tuple[float, float, List[float]]:
    """Run SJF-BSBF and return (avg_jct, makespan, sorted_jcts)."""
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=sjf_bsbf_schedule,
        interference_model=PaperMeasuredInterference(), num_jobs=len(jobs),
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(180.0, TickEvent())
    done = False
    while not done:
        _, _, done = env.step()
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    avg = sum(jcts) / len(jcts) if jcts else 0.0
    ms = max(jcts, default=0.0)
    return avg, ms, sorted(jcts)


def rl_run(policy, jobs: List[DDLJob], device) -> Tuple[float, float, List[float]]:
    """Run RL policy and return (avg_jct, makespan, sorted_jcts)."""
    _, summ, env = run_episode(
        policy, make_env(jobs), deterministic=True, collect=False, device=device,
    )
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    return summ["avg_jct"], summ["makespan"], sorted(jcts)


def percentile(arr: List[float], p: float) -> float:
    if not arr:
        return 0.0
    idx = int(np.ceil(p / 100.0 * len(arr))) - 1
    idx = max(0, min(idx, len(arr) - 1))
    return arr[idx]


def evaluate_on_jobs(policy, jobs, device) -> dict:
    """Evaluate RL vs SJF-BSBF on a single job set, return deltas."""
    sjf_avg, sjf_ms, sjf_jcts = sjf_bsbf_run(jobs)
    rl_avg, rl_ms, rl_jcts = rl_run(policy, jobs, device)

    return {
        "sjf_avg": sjf_avg, "rl_avg": rl_avg,
        "sjf_p95": percentile(sjf_jcts, 95), "rl_p95": percentile(rl_jcts, 95),
        "sjf_p99": percentile(sjf_jcts, 99), "rl_p99": percentile(rl_jcts, 99),
        "avg_djct": (1 - rl_avg / sjf_avg) * 100 if sjf_avg > 0 else 0.0,
        "p95_djct": (1 - percentile(rl_jcts, 95) / percentile(sjf_jcts, 95)) * 100 if percentile(sjf_jcts, 95) > 0 else 0.0,
        "p99_djct": (1 - percentile(rl_jcts, 99) / percentile(sjf_jcts, 99)) * 100 if percentile(sjf_jcts, 99) > 0 else 0.0,
    }


def check_success_criteria(res_240: Dict[str, float]) -> Tuple[bool, List[Tuple[str, bool, str]]]:
    """Check if results meet success criteria."""
    checks = []

    p99_checks = [v for k, v in res_240.items() if "_p99" in k and "mean" not in k and "min" not in k]
    avg_checks = [v for k, v in res_240.items() if "_avg" in k and "mean" not in k and "min" not in k]

    p99_pass = all(v >= 10.0 for v in p99_checks)
    checks.append(("p99 >= +10% at all loads", p99_pass, f"min={min(p99_checks):+.1f}%"))

    avg_pass = all(-2.0 <= v <= 5.0 for v in avg_checks)
    checks.append(("avg within [-2%, +5%] at all loads", avg_pass, f"min={min(avg_checks):+.1f}%, max={max(avg_checks):+.1f}%"))

    return all(p for _, p, _ in checks), checks


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load policy
    policy = CandidateActorCritic(feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4).to(device)
    ckpt_path = "models/gpu_rl/ppo_phase2_fixed_best.pt"
    if not Path(ckpt_path).exists():
        print(f"ERROR: Checkpoint {ckpt_path} not found. Train first with train_phase2_fixed.py")
        return
    ckpt = torch.load(ckpt_path, map_location=device)
    policy.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    policy.eval()
    print(f"Loaded checkpoint from {ckpt_path}")

    # Load eval data
    with open("trace-data/philly_eval_240.json") as f:
        val_jobs_240 = [dict_to_job(j) for j in json.load(f)]
    windows = load_json_jobs("trace-data/philly_windows_50_100.json")

    # =====================================================================
    # FIXED 240-JOB EVALUATION SET
    # =====================================================================
    print("\n" + "=" * 100)
    print("FIXED 240-JOB EVALUATION SET")
    print("=" * 100)
    print(f"{'Load':<8} {'SJF-Avg':<10} {'RL-Avg':<10} {'dAvg%':<10} {'SJF-p95':<10} {'RL-p95':<10} {'dp95%':<10} {'SJF-p99':<10} {'RL-p99':<10} {'dp99%':<10}")
    print("-" * 100)

    results_240 = {}
    for xi in EVAL_XIS:
        jobs = scale_jobs_load(val_jobs_240, xi)
        res = evaluate_on_jobs(policy, jobs, device)
        results_240[f"xi={xi:.1f}_avg"] = res["avg_djct"]
        results_240[f"xi={xi:.1f}_p95"] = res["p95_djct"]
        results_240[f"xi={xi:.1f}_p99"] = res["p99_djct"]
        print(f"{xi:<8.1f} {res['sjf_avg']:<10.2f} {res['rl_avg']:<10.2f} {res['avg_djct']:<+10.2f} "
              f"{res['sjf_p95']:<10.2f} {res['rl_p95']:<10.2f} {res['p95_djct']:<+10.2f} "
              f"{res['sjf_p99']:<10.2f} {res['rl_p99']:<10.2f} {res['p99_djct']:<+10.2f}")

    # Aggregate stats for 240-job set
    avg_vals = [v for k, v in results_240.items() if "_avg" in k]
    p95_vals = [v for k, v in results_240.items() if "_p95" in k]
    p99_vals = [v for k, v in results_240.items() if "_p99" in k]
    results_240["mean_avg"] = float(np.mean(avg_vals))
    results_240["mean_p95"] = float(np.mean(p95_vals))
    results_240["mean_p99"] = float(np.mean(p99_vals))
    results_240["min_avg"] = float(np.min(avg_vals))
    results_240["min_p95"] = float(np.min(p95_vals))
    results_240["min_p99"] = float(np.min(p99_vals))

    print("-" * 100)
    print(f"{'Aggregate':<8} {'':<10} {'':<10} {results_240['mean_avg']:<+10.2f} "
          f"{'':<10} {'':<10} {results_240['mean_p95']:<+10.2f} "
          f"{'':<10} {'':<10} {results_240['mean_p99']:<+10.2f}")
    print(f"{'MIN':<8} {'':<10} {'':<10} {results_240['min_avg']:<+10.2f} "
          f"{'':<10} {'':<10} {results_240['min_p95']:<+10.2f} "
          f"{'':<10} {'':<10} {results_240['min_p99']:<+10.2f}")

    # =====================================================================
    # RANDOM 90-JOB WINDOWS FOR SIGNIFICANCE
    # =====================================================================
    print("\n" + "=" * 100)
    print(f"RANDOM {NUM_RANDOM_WINDOWS} x 90-JOB WINDOWS (mean ± std)")
    print("=" * 100)

    random.seed(42)
    all_results = []
    for i in range(NUM_RANDOM_WINDOWS):
        w = random.choice(windows)
        xi = random.uniform(0.8, 2.2)
        subset = random.sample(w, min(90, len(w)))
        jobs = scale_jobs_load(subset, xi)
        res = evaluate_on_jobs(policy, jobs, device)
        all_results.append(res)

    # Aggregate
    metrics = ["avg_djct", "p95_djct", "p99_djct"]
    print(f"{'Metric':<12} {'Mean':<12} {'Std':<12} {'Min':<12} {'Max':<12}")
    print("-" * 60)
    for m in metrics:
        vals = [r[m] for r in all_results]
        print(f"{m:<12} {np.mean(vals):>+10.2f} ± {np.std(vals):<10.2f}  "
              f"min={np.min(vals):+.2f} max={np.max(vals):+.2f}")

    # =====================================================================
    # SUCCESS CRITERIA CHECK
    # =====================================================================
    print("\n" + "=" * 100)
    print("SUCCESS CRITERIA CHECK")
    print("=" * 100)
    success, checks = check_success_criteria(results_240)
    for name, passed, detail in checks:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}: {name} — {detail}")

    print()
    if success:
        print("*** ALL SUCCESS CRITERIA MET ***")
    else:
        print("*** SOME SUCCESS CRITERIA NOT MET ***")


if __name__ == "__main__":
    main()