"""
Comprehensive scheduler comparison with RL model evaluation.
Evaluates FCFS, SJF-BSBF, Pollux, and RL across multiple job counts and seeds.
"""

from __future__ import annotations

import argparse
import copy
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt

from fifo import build_exact_workload, fifo_schedule, run_workload
from gpu_env import schedule as sjf_bsbf_schedule
from gpu_env.pollux import run_pollux_workload
from gpu_rl import FEATURE_DIM
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.ppo import run_policy_episode

METRIC_FIELDS = ["jobs_finished", "avg_jct", "makespan", "min_jct", "max_jct"]
ROW_FIELDS = ["scheduler", "seed", "num_jobs"] + METRIC_FIELDS


def parse_args():
    parser = argparse.ArgumentParser(
        description="Comprehensive scheduler comparison: FCFS, SJF-BSBF, Pollux, and RL"
    )
    parser.add_argument("--checkpoint", type=str, default="models/gpu_rl_full/best.pt")
    parser.add_argument("--job-counts", type=int, nargs="+", default=[10, 30, 100, 500])
    parser.add_argument("--num-servers", type=int, default=4)
    parser.add_argument("--gpus-per-server", type=int, default=4)
    parser.add_argument("--mean-arrival", type=float, default=71.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104])
    parser.add_argument("--result-dir", type=str, default="results/scheduler_comparison")
    return parser.parse_args()


def _load_policy(path: Path, device: torch.device) -> Tuple[Optional[CandidateActorCritic], Optional[Dict]]:
    if not path.exists():
        print(f"Warning: Checkpoint not found at {path}")
        return None, None
    
    checkpoint = torch.load(str(path), map_location=device)
    hidden_dim = int(checkpoint.get("hidden_dim", 128))
    feature_dim = int(checkpoint.get("feature_dim", FEATURE_DIM))
    model_state = checkpoint["model_state_dict"]
    architecture = checkpoint.get("architecture")
    
    if architecture is None:
        architecture = "legacy" if "encoder.0.weight" in model_state else "residual"
    
    policy = CandidateActorCritic(
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        num_layers=int(checkpoint.get("policy_layers", 4)),
        dropout=float(checkpoint.get("dropout", 0.0)),
        architecture=architecture,
    ).to(device)
    
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()
    return policy, checkpoint


def _metrics_only(metrics: Dict) -> Dict[str, float]:
    values = {field: float(metrics[field]) for field in METRIC_FIELDS if field in metrics}
    values["jobs_finished"] = int(values["jobs_finished"])
    return values


def _add_row(rows: List[Dict], scheduler: str, seed: int, num_jobs: int, metrics: Dict) -> None:
    row: Dict = {"scheduler": scheduler, "seed": seed, "num_jobs": num_jobs}
    row.update(_metrics_only(metrics))
    rows.append(row)


def evaluate_schedulers(
    job_counts: List[int],
    seeds: List[int],
    num_servers: int = 4,
    gpus_per_server: int = 4,
    mean_arrival: float = 71.0,
    checkpoint_path: Optional[Path] = None,
) -> Tuple[List[Dict], Dict]:
    """Evaluate all schedulers across job counts and seeds."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy, checkpoint_data = _load_policy(checkpoint_path, device) if checkpoint_path else (None, None)
    
    rl_skipped = policy is None
    uses_legacy_features = bool(checkpoint_data) and int(checkpoint_data.get("feature_dim", FEATURE_DIM)) != FEATURE_DIM
    candidate_mode = "expanded"
    feature_mode = "expanded"
    
    if checkpoint_data is not None:
        candidate_mode = str(checkpoint_data.get("candidate_mode", "baseline" if uses_legacy_features else "expanded"))
        feature_mode = str(checkpoint_data.get("feature_mode", "legacy24" if uses_legacy_features else "expanded"))

    rows: List[Dict] = []
    total_evals = len(job_counts) * len(seeds)
    current = 0

    for num_jobs in job_counts:
        for seed in seeds:
            current += 1
            print(f"[{current}/{total_evals}] Evaluating {num_jobs} jobs with seed {seed}")
            
            jobs = build_exact_workload(
                seed=seed,
                with_poisson_arrivals=False,
                mean_arrival=mean_arrival,
                num_jobs=num_jobs,
            )

            print(f"  → FCFS", end=" ", flush=True)
            fcfs_result = run_workload(copy.deepcopy(jobs), fifo_schedule, num_servers, gpus_per_server)
            _add_row(rows, "fcfs", seed, num_jobs, fcfs_result)
            print("✓", flush=True)

            print(f"  → SJF-BSBF", end=" ", flush=True)
            sjf_bsbf_result = run_workload(copy.deepcopy(jobs), sjf_bsbf_schedule, num_servers, gpus_per_server)
            _add_row(rows, "sjf_bsbf", seed, num_jobs, sjf_bsbf_result)
            print("✓", flush=True)

            print(f"  → Pollux", end=" ", flush=True)
            pollux_result = run_pollux_workload(copy.deepcopy(jobs), num_servers, gpus_per_server)
            _add_row(rows, "pollux", seed, num_jobs, pollux_result)
            print("✓", flush=True)

            if policy is not None:
                print(f"  → RL", end=" ", flush=True)
                _, rl_metrics, _ = run_policy_episode(
                    policy,
                    seed=seed,
                    num_jobs=num_jobs,
                    num_servers=num_servers,
                    gpus_per_server=gpus_per_server,
                    with_poisson_arrivals=False,
                    mean_arrival=mean_arrival,
                    deterministic=True,
                    device=device,
                    collect=False,
                    candidate_mode=candidate_mode,
                    feature_mode=feature_mode,
                )
                _add_row(rows, "rl", seed, num_jobs, rl_metrics)
                print("✓", flush=True)

    metadata = {
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "rl_skipped": rl_skipped,
        "rl_skip_reason": None if not rl_skipped else f"checkpoint not found: {checkpoint_path}",
    }

    return rows, metadata


def write_results(rows: List[Dict], result_dir: Path) -> Path:
    """Write results to CSV."""
    result_dir.mkdir(parents=True, exist_ok=True)
    csv_path = result_dir / "scheduler_comparison.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ROW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"✓ Results written to {csv_path}")
    return csv_path


def group_by_scheduler_and_jobs(rows: List[Dict]) -> Dict[Tuple[str, int], List[float]]:
    grouped = defaultdict(list)
    for row in rows:
        key = (row["scheduler"], row["num_jobs"])
        grouped[key].append(row["avg_jct"])
    return grouped


def plot_avg_jct_vs_jobs(rows: List[Dict], result_dir: Path) -> None:
    schedulers = sorted(set(row["scheduler"] for row in rows))
    job_counts = sorted(set(row["num_jobs"] for row in rows))
    grouped = group_by_scheduler_and_jobs(rows)
    
    plt.figure(figsize=(10, 6))
    colors = {"fcfs": "C0", "sjf_bsbf": "C1", "pollux": "C2", "rl": "C3"}
    
    for scheduler in schedulers:
        means = []
        stds = []
        counts = []
        
        for num_jobs in job_counts:
            values = grouped.get((scheduler, num_jobs), [])
            if values:
                means.append(np.mean(values))
                stds.append(np.std(values))
                counts.append(num_jobs)
        
        if means:
            plt.errorbar(counts, means, yerr=stds, marker="o", label=scheduler, 
                        color=colors.get(scheduler), capsize=5, capthick=2, linewidth=2)
    
    plt.xscale("log")
    plt.xlabel("Number of Jobs", fontsize=12)
    plt.ylabel("Average JCT (seconds)", fontsize=12)
    plt.title("Average JCT vs Number of Jobs", fontsize=14, fontweight="bold")
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    output_path = result_dir / "avg_jct_vs_jobs.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved {output_path}")


def plot_makespan_vs_jobs(rows: List[Dict], result_dir: Path) -> None:
    schedulers = sorted(set(row["scheduler"] for row in rows))
    job_counts = sorted(set(row["num_jobs"] for row in rows))
    
    grouped = defaultdict(list)
    for row in rows:
        key = (row["scheduler"], row["num_jobs"])
        grouped[key].append(row["makespan"])
    
    plt.figure(figsize=(10, 6))
    colors = {"fcfs": "C0", "sjf_bsbf": "C1", "pollux": "C2", "rl": "C3"}
    
    for scheduler in schedulers:
        means = []
        stds = []
        counts = []
        
        for num_jobs in job_counts:
            values = grouped.get((scheduler, num_jobs), [])
            if values:
                means.append(np.mean(values))
                stds.append(np.std(values))
                counts.append(num_jobs)
        
        if means:
            plt.errorbar(counts, means, yerr=stds, marker="s", label=scheduler,
                        color=colors.get(scheduler), capsize=5, capthick=2, linewidth=2)
    
    plt.xscale("log")
    plt.xlabel("Number of Jobs", fontsize=12)
    plt.ylabel("Makespan (seconds)", fontsize=12)
    plt.title("Makespan vs Number of Jobs", fontsize=14, fontweight="bold")
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    output_path = result_dir / "makespan_vs_jobs.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved {output_path}")


def plot_avg_jct_boxplots(rows: List[Dict], result_dir: Path) -> None:
    job_counts = sorted(set(row["num_jobs"] for row in rows))
    schedulers = sorted(set(row["scheduler"] for row in rows))
    
    if len(job_counts) > 4:
        job_counts = job_counts[-4:]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, num_jobs in enumerate(job_counts):
        ax = axes[idx]
        data_to_plot = []
        labels = []
        
        for scheduler in schedulers:
            values = [row["avg_jct"] for row in rows if row["scheduler"] == scheduler and row["num_jobs"] == num_jobs]
            if values:
                data_to_plot.append(values)
                labels.append(scheduler)
        
        if data_to_plot:
            bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True)
            colors_list = ["C0", "C1", "C2", "C3"]
            for patch, color in zip(bp["boxes"], colors_list[:len(bp["boxes"])]):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            ax.set_ylabel("Average JCT (seconds)", fontsize=11)
            ax.set_title(f"JCT Distribution ({num_jobs} jobs)", fontsize=12, fontweight="bold")
            ax.grid(True, alpha=0.3, axis="y")
    
    for idx in range(len(job_counts), 4):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    output_path = result_dir / "avg_jct_boxplots.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved {output_path}")


def plot_avg_jct_final_comparison(rows: List[Dict], result_dir: Path) -> None:
    job_counts = sorted(set(row["num_jobs"] for row in rows))
    largest_job_count = job_counts[-1]
    schedulers = sorted(set(row["scheduler"] for row in rows))
    
    data = {}
    for scheduler in schedulers:
        values = [row["avg_jct"] for row in rows if row["scheduler"] == scheduler and row["num_jobs"] == largest_job_count]
        if values:
            data[scheduler] = {"mean": np.mean(values), "std": np.std(values)}
    
    if not data:
        print("Warning: No data for final comparison")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    schedulers_list = sorted(data.keys())
    means = [data[s]["mean"] for s in schedulers_list]
    stds = [data[s]["std"] for s in schedulers_list]
    colors = ["C0", "C1", "C2", "C3"][:len(schedulers_list)]
    
    bars = ax.bar(schedulers_list, means, yerr=stds, capsize=8, color=colors, alpha=0.7, edgecolor="black", linewidth=1.5)
    
    for bar, mean in zip(bars, means):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height, f"{mean:.2f}",
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    
    ax.set_ylabel("Average JCT (seconds)", fontsize=12)
    ax.set_xlabel("Scheduler", fontsize=12)
    ax.set_title(f"Average JCT Comparison ({largest_job_count} Jobs)", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    output_path = result_dir / "avg_jct_final_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved {output_path}")


def main():
    args = parse_args()
    result_dir = Path(args.result_dir)
    checkpoint_path = Path(args.checkpoint)
    
    print("=" * 70)
    print("Comprehensive Scheduler Comparison: FCFS, SJF-BSBF, Pollux, RL")
    print("=" * 70)
    print(f"Job counts: {args.job_counts}")
    print(f"Seeds: {args.seeds}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Result directory: {args.result_dir}")
    print("=" * 70)
    
    rows, metadata = evaluate_schedulers(
        job_counts=args.job_counts,
        seeds=args.seeds,
        num_servers=args.num_servers,
        gpus_per_server=args.gpus_per_server,
        mean_arrival=args.mean_arrival,
        checkpoint_path=checkpoint_path,
    )
    
    print("\nWriting results...")
    write_results(rows, result_dir)
    
    print("\nGenerating plots...")
    plot_avg_jct_vs_jobs(rows, result_dir)
    plot_makespan_vs_jobs(rows, result_dir)
    plot_avg_jct_boxplots(rows, result_dir)
    plot_avg_jct_final_comparison(rows, result_dir)
    
    print("\n" + "=" * 70)
    if metadata["rl_skipped"]:
        print(f"Note: RL evaluation skipped ({metadata['rl_skip_reason']})")
    print(f"All results saved to {result_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
