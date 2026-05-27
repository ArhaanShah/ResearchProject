#!/usr/bin/env python3
"""Compare GPU RL policy vs Pollux simulator results."""

from __future__ import annotations

import argparse
import random
import statistics
from typing import Dict, List, Tuple

import torch

from gpu_rl import FEATURE_DIM
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.ppo import run_policy_episode
from pollux_config import POISSON_LAMBDA, SIMULATION_TIME, NUM_GPUS
from pollux_sched import PolluxSched
from pollux_cluster_sim import ClusterSimulator
from pollux_rl_cluster_sim import ClusterSimulatorRL


def parse_args():
    parser = argparse.ArgumentParser(description="Compare GPU RL policy with Pollux simulator.")
    parser.add_argument("--gpu-rl-checkpoint", type=str, default="models/gpu_rl/best.pt")
    parser.add_argument("--gpu-rl-num-jobs", type=int, default=5000)
    parser.add_argument("--gpu-rl-num-servers", type=int, default=4)
    parser.add_argument("--gpu-rl-gpus-per-server", type=int, default=4)
    parser.add_argument("--gpu-rl-mean-arrival", type=float, default=71.0)
    parser.add_argument("--gpu-rl-seeds", type=int, nargs="+", default=[2001, 2002, 2003])
    parser.add_argument("--gpu-rl-immediate", action="store_true")

    parser.add_argument("--pollux-mode", type=str, choices=["rl", "pollux"], default="rl")
    parser.add_argument("--pollux-num-gpus", type=int, default=NUM_GPUS)
    parser.add_argument("--pollux-lambda", type=float, default=POISSON_LAMBDA)
    parser.add_argument("--pollux-total-time", type=float, default=SIMULATION_TIME)
    parser.add_argument("--pollux-target-jobs", type=int, default=0)
    parser.add_argument("--pollux-seeds", type=int, nargs="+", default=[1000, 2000, 3000])

    return parser.parse_args()


def _load_gpu_rl_policy(checkpoint_path: str) -> Tuple[CandidateActorCritic, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    hidden_dim = int(checkpoint.get("hidden_dim", 128))
    feature_dim = int(checkpoint.get("feature_dim", FEATURE_DIM))
    policy = CandidateActorCritic(feature_dim=feature_dim, hidden_dim=hidden_dim).to(device)
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()
    return policy, device


def _aggregate_metrics(trials: List[Dict[str, float]]) -> Dict[str, float]:
    if not trials:
        return {}
    keys = trials[0].keys()
    aggregated = {}
    for key in keys:
        values = [t[key] for t in trials]
        if isinstance(values[0], (int, float)):
            aggregated[f"{key}_mean"] = statistics.mean(values)
            aggregated[f"{key}_stddev"] = statistics.stdev(values) if len(values) > 1 else 0.0
    return aggregated


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(len(ordered) * pct)
    if idx >= len(ordered):
        idx = len(ordered) - 1
    return ordered[idx]


def run_gpu_rl(args) -> Dict[str, Dict]:
    policy, device = _load_gpu_rl_policy(args.gpu_rl_checkpoint)
    trials = []
    for seed in args.gpu_rl_seeds:
        _, metrics, _ = run_policy_episode(
            policy,
            seed=seed,
            num_jobs=args.gpu_rl_num_jobs,
            num_servers=args.gpu_rl_num_servers,
            gpus_per_server=args.gpu_rl_gpus_per_server,
            with_poisson_arrivals=not args.gpu_rl_immediate,
            mean_arrival=args.gpu_rl_mean_arrival,
            deterministic=True,
            device=device,
            collect=False,
        )
        trials.append(metrics)
    return {
        "trials": trials,
        "statistics": _aggregate_metrics(trials),
    }


def _pollux_simulation_time(args) -> float:
    if args.pollux_target_jobs and args.pollux_lambda > 0:
        return float(args.pollux_target_jobs) / args.pollux_lambda
    return args.pollux_total_time


def _compute_pollux_metrics(results: Dict[str, object]) -> Dict[str, float]:
    jct_values = results.get("jct_values", [])
    avg_jct = results.get("avg_jct", 0.0)
    if not avg_jct and jct_values:
        avg_jct = statistics.mean(jct_values)
    return {
        "num_completed": len(jct_values),
        "avg_jct": avg_jct,
        "p50_jct": _percentile(jct_values, 0.50),
        "p99_jct": _percentile(jct_values, 0.99),
        "cluster_goodput": float(results.get("cluster_goodput", 0.0)),
        "total_samples": float(results.get("total_samples", 0.0)),
    }


def run_pollux(args) -> Dict[str, Dict]:
    total_time = _pollux_simulation_time(args)
    trials = []
    for seed in args.pollux_seeds:
        random.seed(seed)
        if args.pollux_mode == "rl":
            simulator = ClusterSimulatorRL(num_gpus=args.pollux_num_gpus)
        else:
            scheduler = PolluxSched(num_gpus=args.pollux_num_gpus)
            simulator = ClusterSimulator(num_gpus=args.pollux_num_gpus, scheduler=scheduler)
        results = simulator.simulate(total_time, args.pollux_lambda)
        trials.append(_compute_pollux_metrics(results))
    return {
        "trials": trials,
        "statistics": _aggregate_metrics(trials),
        "total_time": total_time,
    }


def print_comparison(gpu_rl: Dict[str, Dict], pollux: Dict[str, Dict], pollux_mode: str):
    pollux_label = "pollux-rl" if pollux_mode == "rl" else "pollux"
    metrics = ["avg_jct", "p50_jct", "p99_jct", "cluster_goodput"]
    print("\n" + "=" * 96)
    print("GPU RL vs Pollux Comparison")
    print("=" * 96)
    print(f"{'Metric':<22} {'GPU_RL':>24} {pollux_label.upper():>24}")
    print("-" * 96)
    for metric in metrics:
        gpu_mean = gpu_rl["statistics"].get(f"{metric}_mean", 0.0)
        gpu_std = gpu_rl["statistics"].get(f"{metric}_stddev", 0.0)
        pollux_mean = pollux["statistics"].get(f"{metric}_mean", 0.0)
        pollux_std = pollux["statistics"].get(f"{metric}_stddev", 0.0)
        print(f"{metric:<22} {gpu_mean:>10.2f}±{gpu_std:<10.2f} {pollux_mean:>10.2f}±{pollux_std:<10.2f}")
    print("=" * 96)


def main():
    args = parse_args()
    gpu_rl_results = run_gpu_rl(args)
    pollux_results = run_pollux(args)

    print_comparison(gpu_rl_results, pollux_results, args.pollux_mode)
    print(f"\nPollux total_time={pollux_results['total_time']:.1f}s lambda={args.pollux_lambda}")
    if args.pollux_target_jobs:
        print(f"Pollux target_jobs={args.pollux_target_jobs}")


if __name__ == "__main__":
    main()
