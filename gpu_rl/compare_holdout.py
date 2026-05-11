from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set

import torch

from gpu_rl import FEATURE_DIM
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.ppo import baseline_results, run_policy_episode


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare a trained RL policy against FCFS/FIFO, SJF, and SJF-BSBF on held-out seeds."
    )
    parser.add_argument("--checkpoint", type=str, default="models/gpu_rl/best.pt")
    parser.add_argument("--num-jobs", type=int, default=30)
    parser.add_argument("--num-servers", type=int, default=4)
    parser.add_argument("--gpus-per-server", type=int, default=4)
    parser.add_argument("--mean-arrival", type=float, default=71.0)
    parser.add_argument("--holdout-start", type=int, default=50_000)
    parser.add_argument("--num-seeds", type=int, default=20)
    parser.add_argument("--training-metrics", type=str, default="results/gpu_rl/training_metrics.csv")
    parser.add_argument("--result-dir", type=str, default="results/gpu_rl")
    return parser.parse_args()


def load_checkpoint(path: str, device: torch.device):
    checkpoint = torch.load(path, map_location=device)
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


def load_training_seeds(metrics_path: str) -> Set[int]:
    path = Path(metrics_path)
    if not path.exists():
        return set()
    seeds: Set[int] = set()
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            value = row.get("seed")
            if not value:
                continue
            try:
                seeds.add(int(value))
            except ValueError:
                continue
    return seeds


def build_holdout_seeds(start: int, count: int, blocked: Set[int]) -> List[int]:
    seeds: List[int] = []
    candidate = start
    while len(seeds) < count:
        if candidate not in blocked:
            seeds.append(candidate)
        candidate += 1
    return seeds


def checkpoint_blocked_seeds(checkpoint: Dict[str, object]) -> Set[int]:
    blocked = set()
    args = checkpoint.get("args", {})
    if isinstance(args, dict) and "seed" in args:
        try:
            blocked.add(int(args["seed"]))
        except (TypeError, ValueError):
            pass
    # gpu_rl.train uses these fixed validation seeds for checkpoint selection.
    blocked.update({10_001, 10_002, 10_003})
    return blocked


def add_row(rows, scheduler: str, seed: int, arrival_mode: str, metrics: Dict[str, float]) -> None:
    row = {"scheduler": scheduler, "seed": seed, "arrival_mode": arrival_mode}
    row.update(metrics)
    rows.append(row)


def summarize(rows: Iterable[Dict[str, object]]) -> List[Dict[str, float]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["arrival_mode"], row["scheduler"])].append(row)

    summary = []
    for (arrival_mode, scheduler), values in sorted(grouped.items()):
        avg_jct = sum(float(row["avg_jct"]) for row in values) / len(values)
        makespan = sum(float(row["makespan"]) for row in values) / len(values)
        jobs_finished = sum(float(row["jobs_finished"]) for row in values) / len(values)
        summary.append(
            {
                "arrival_mode": arrival_mode,
                "scheduler": scheduler,
                "num_seeds": len(values),
                "mean_jobs_finished": jobs_finished,
                "mean_avg_jct": avg_jct,
                "mean_makespan": makespan,
            }
        )
    return summary


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy, checkpoint = load_checkpoint(args.checkpoint, device)
    uses_legacy_features = int(checkpoint.get("feature_dim", FEATURE_DIM)) != FEATURE_DIM
    candidate_mode = str(checkpoint.get("candidate_mode", "baseline" if uses_legacy_features else "expanded"))
    feature_mode = str(checkpoint.get("feature_mode", "legacy24" if uses_legacy_features else "expanded"))

    blocked = checkpoint_blocked_seeds(checkpoint)
    blocked.update(load_training_seeds(args.training_metrics))
    holdout_seeds = build_holdout_seeds(args.holdout_start, args.num_seeds, blocked)

    overlap = set(holdout_seeds) & blocked
    if overlap:
        raise RuntimeError(f"Holdout seeds overlap with known training/validation seeds: {sorted(overlap)}")

    result_dir = Path(args.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for arrival_mode, with_poisson in [("immediate", False), ("poisson", True)]:
        for seed in holdout_seeds:
            baselines = baseline_results(
                seed=seed,
                num_jobs=args.num_jobs,
                num_servers=args.num_servers,
                gpus_per_server=args.gpus_per_server,
                with_poisson_arrivals=with_poisson,
                mean_arrival=args.mean_arrival,
            )
            add_row(rows, "fcfs", seed, arrival_mode, baselines["fifo"])
            add_row(rows, "sjf", seed, arrival_mode, baselines["sjf"])
            add_row(rows, "sjf_bsbf", seed, arrival_mode, baselines["sjf_bsbf"])

            _, rl_metrics, _ = run_policy_episode(
                policy,
                seed=seed,
                num_jobs=args.num_jobs,
                num_servers=args.num_servers,
                gpus_per_server=args.gpus_per_server,
                with_poisson_arrivals=with_poisson,
                mean_arrival=args.mean_arrival,
                deterministic=True,
                device=device,
                collect=False,
                candidate_mode=candidate_mode,
                feature_mode=feature_mode,
            )
            add_row(rows, "rl", seed, arrival_mode, rl_metrics)

    summary = summarize(rows)
    payload = {
        "checkpoint": args.checkpoint,
        "holdout_seeds": holdout_seeds,
        "blocked_seed_count": len(blocked),
        "note": "Holdout seeds are generated after excluding training_metrics.csv seeds, checkpoint base seed, and checkpoint-selection validation seeds.",
        "summary": summary,
        "rows": rows,
    }

    json_path = result_dir / "holdout_comparison.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    csv_path = result_dir / "holdout_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["scheduler", "seed", "arrival_mode", "jobs_finished", "avg_jct", "makespan", "min_jct", "max_jct"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Holdout seeds: {holdout_seeds[0]}..{holdout_seeds[-1]} ({len(holdout_seeds)} seeds)")
    print(f"Excluded known train/validation seeds: {len(blocked)}")
    print("\nMean metrics over held-out seeds:")
    for item in summary:
        print(
            f"{item['arrival_mode']:9s} {item['scheduler']:8s} "
            f"jobs={item['mean_jobs_finished']:.1f} "
            f"avg_jct={item['mean_avg_jct']:.3f} "
            f"makespan={item['mean_makespan']:.3f}"
        )
    print(f"\nWrote {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
