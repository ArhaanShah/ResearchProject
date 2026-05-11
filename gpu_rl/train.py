from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from gpu_rl import FEATURE_DIM
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.ppo import baseline_results, ppo_update, run_policy_episode


def parse_args():
    parser = argparse.ArgumentParser(description="Train a theorem-safe GPU scheduling PPO policy.")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--num-jobs", type=int, default=30)
    parser.add_argument("--num-servers", type=int, default=4)
    parser.add_argument("--gpus-per-server", type=int, default=4)
    parser.add_argument("--mean-arrival", type=float, default=71.0)
    parser.add_argument("--immediate-arrivals", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--policy-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--architecture", choices=["residual", "legacy"], default="residual")
    parser.add_argument("--feature-mode", choices=["baseline", "expanded"], default="expanded")
    parser.add_argument("--candidate-mode", choices=["baseline", "expanded"], default="expanded")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--train-epochs", type=int, default=4)
    parser.add_argument("--reward-scale", type=float, default=1000.0)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--model-dir", type=str, default="models/gpu_rl")
    parser.add_argument("--result-dir", type=str, default="results/gpu_rl")
    return parser.parse_args()


def evaluate_policy(policy, args, device, seeds):
    rows = []
    for seed in seeds:
        _, metrics, _ = run_policy_episode(
            policy,
            seed=seed,
            num_jobs=args.num_jobs,
            num_servers=args.num_servers,
            gpus_per_server=args.gpus_per_server,
            with_poisson_arrivals=not args.immediate_arrivals,
            mean_arrival=args.mean_arrival,
            deterministic=True,
            reward_scale=args.reward_scale,
            device=device,
            collect=False,
            candidate_mode=args.candidate_mode,
            feature_mode=args.feature_mode,
        )
        rows.append(metrics)
    avg_jct = sum(row["avg_jct"] for row in rows) / max(1, len(rows))
    return avg_jct, rows


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path(args.model_dir)
    result_dir = Path(args.result_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    policy = CandidateActorCritic(
        feature_dim=FEATURE_DIM,
        hidden_dim=args.hidden_dim,
        num_layers=args.policy_layers,
        dropout=args.dropout,
        architecture=args.architecture,
    ).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    eval_seeds = [10_001, 10_002, 10_003]
    best_eval_jct = float("inf")
    metrics_path = result_dir / "training_metrics.csv"

    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "episode",
                "seed",
                "return",
                "jobs_finished",
                "avg_jct",
                "makespan",
                "loss",
                "policy_loss",
                "value_loss",
                "entropy",
                "eval_avg_jct",
                "feature_mode",
                "candidate_mode",
                "architecture",
            ],
        )
        writer.writeheader()

        for episode in range(1, args.episodes + 1):
            episode_seed = random.randint(0, 2**31 - 1)
            steps, summary, _ = run_policy_episode(
                policy,
                seed=episode_seed,
                num_jobs=args.num_jobs,
                num_servers=args.num_servers,
                gpus_per_server=args.gpus_per_server,
                with_poisson_arrivals=not args.immediate_arrivals,
                mean_arrival=args.mean_arrival,
                deterministic=False,
                reward_scale=args.reward_scale,
                device=device,
                collect=True,
                candidate_mode=args.candidate_mode,
                feature_mode=args.feature_mode,
            )
            update_metrics = ppo_update(
                policy,
                optimizer,
                steps,
                train_epochs=args.train_epochs,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                device=device,
            )

            eval_avg_jct = ""
            if episode == 1 or episode % args.eval_interval == 0 or episode == args.episodes:
                eval_avg_jct, _ = evaluate_policy(policy, args, device, eval_seeds)
                checkpoint = {
                    "model_state_dict": policy.state_dict(),
                    "args": vars(args),
                    "feature_dim": FEATURE_DIM,
                    "hidden_dim": args.hidden_dim,
                    "policy_layers": args.policy_layers,
                    "dropout": args.dropout,
                    "architecture": args.architecture,
                    "feature_mode": args.feature_mode,
                    "candidate_mode": args.candidate_mode,
                    "episode": episode,
                    "eval_avg_jct": eval_avg_jct,
                }
                torch.save(checkpoint, model_dir / "latest.pt")
                if eval_avg_jct < best_eval_jct:
                    best_eval_jct = eval_avg_jct
                    torch.save(checkpoint, model_dir / "best.pt")

            row = {
                "episode": episode,
                "seed": episode_seed,
                "return": sum(step.reward for step in steps),
                "jobs_finished": summary["jobs_finished"],
                "avg_jct": summary["avg_jct"],
                "makespan": summary["makespan"],
                "loss": update_metrics["loss"],
                "policy_loss": update_metrics["policy_loss"],
                "value_loss": update_metrics["value_loss"],
                "entropy": update_metrics["entropy"],
                "eval_avg_jct": eval_avg_jct,
                "feature_mode": args.feature_mode,
                "candidate_mode": args.candidate_mode,
                "architecture": args.architecture,
            }
            writer.writerow(row)
            handle.flush()
            print(
                f"episode={episode} jobs={summary['jobs_finished']} avg_jct={summary['avg_jct']:.3f} "
                f"loss={update_metrics['loss']:.4f} eval_avg_jct={eval_avg_jct}"
            )

    baseline = baseline_results(
        seed=eval_seeds[0],
        num_jobs=args.num_jobs,
        num_servers=args.num_servers,
        gpus_per_server=args.gpus_per_server,
        with_poisson_arrivals=not args.immediate_arrivals,
        mean_arrival=args.mean_arrival,
    )
    with (result_dir / "baseline_sample.json").open("w", encoding="utf-8") as handle:
        json.dump(baseline, handle, indent=2)


if __name__ == "__main__":
    main()

