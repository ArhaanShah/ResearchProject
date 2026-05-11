from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from gpu_rl import FEATURE_DIM
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.ppo import baseline_results, run_policy_episode


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a theorem-safe GPU scheduling RL policy.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num-jobs", type=int, default=30)
    parser.add_argument("--num-servers", type=int, default=4)
    parser.add_argument("--gpus-per-server", type=int, default=4)
    parser.add_argument("--mean-arrival", type=float, default=71.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2001, 2002, 2003])
    parser.add_argument("--result-dir", type=str, default="results/gpu_rl")
    return parser.parse_args()


def _load_policy(path: str, device: torch.device):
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


def _add_row(rows, scheduler, seed, arrival_mode, metrics):
    row = {"scheduler": scheduler, "seed": seed, "arrival_mode": arrival_mode}
    row.update(metrics)
    rows.append(row)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy, checkpoint = _load_policy(args.checkpoint, device)
    uses_legacy_features = int(checkpoint.get("feature_dim", FEATURE_DIM)) != FEATURE_DIM
    candidate_mode = str(checkpoint.get("candidate_mode", "baseline" if uses_legacy_features else "expanded"))
    feature_mode = str(checkpoint.get("feature_mode", "legacy24" if uses_legacy_features else "expanded"))
    result_dir = Path(args.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for arrival_mode, with_poisson in [("immediate", False), ("poisson", True)]:
        for seed in args.seeds:
            baselines = baseline_results(
                seed=seed,
                num_jobs=args.num_jobs,
                num_servers=args.num_servers,
                gpus_per_server=args.gpus_per_server,
                with_poisson_arrivals=with_poisson,
                mean_arrival=args.mean_arrival,
            )
            for name, metrics in baselines.items():
                _add_row(rows, name, seed, arrival_mode, metrics)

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
            _add_row(rows, "rl", seed, arrival_mode, rl_metrics)

    csv_path = result_dir / "evaluation_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["scheduler", "seed", "arrival_mode", "jobs_finished", "avg_jct", "makespan", "min_jct", "max_jct"],
        )
        writer.writeheader()
        writer.writerows(rows)

    json_path = result_dir / "evaluation_metrics.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)

    for row in rows:
        print(
            f"{row['arrival_mode']} seed={row['seed']} {row['scheduler']}: "
            f"jobs={row['jobs_finished']} avg_jct={row['avg_jct']:.3f} makespan={row['makespan']:.3f}"
        )


if __name__ == "__main__":
    main()

