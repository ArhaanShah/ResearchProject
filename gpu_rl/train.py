from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fifo import build_exact_workload
from gpu_rl import FEATURE_DIM
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.ppo import baseline_results, ppo_update, run_policy_episode
from gpu_env.pollux import run_pollux_workload


ARRIVAL_MODES = [("immediate", False), ("poisson", True)]


def _make_lr_scheduler(optimizer, total_updates: int, min_lr_factor: float = 0.05):
    """Cosine annealing schedule from lr -> lr * min_lr_factor over total_updates steps."""
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, total_updates),
        eta_min=optimizer.param_groups[0]["lr"] * min_lr_factor,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train a theorem-safe GPU scheduling PPO policy.")
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--num-jobs", type=int, default=30)
    parser.add_argument("--num-servers", type=int, default=4)
    parser.add_argument("--gpus-per-server", type=int, default=4)
    parser.add_argument("--mean-arrival", type=float, default=71.0)
    parser.add_argument("--immediate-arrivals", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--policy-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--architecture", choices=["residual", "legacy"], default="residual")
    parser.add_argument("--feature-mode", choices=["baseline", "expanded"], default="expanded")
    parser.add_argument("--candidate-mode", choices=["baseline", "expanded"], default="expanded")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--train-epochs", type=int, default=10)
    parser.add_argument("--reward-scale", type=float, default=100.0)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--episodes-per-update", type=int, default=8)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[10_001, 10_002, 10_003, 10_004, 10_005])
    parser.add_argument("--model-dir", type=str, default="models/gpu_rl")
    parser.add_argument("--result-dir", type=str, default="results/gpu_rl")
    parser.add_argument("--checkpoint", type=str, default="")
    return parser.parse_args()


def _mean(values):
    return sum(values) / max(1, len(values))


def _std(values):
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def _ci95(values):
    if len(values) <= 1:
        return 0.0
    return 1.96 * _std(values) / math.sqrt(len(values))


def _summarize_metric(rows, key):
    values = [float(row[key]) for row in rows]
    return {
        f"{key}_mean": _mean(values),
        f"{key}_std": _std(values),
        f"{key}_ci95": _ci95(values),
    }


def _empty_eval_summary():
    return {
        "eval_avg_jct_mean": "",
        "eval_avg_jct_std": "",
        "eval_avg_jct_ci95": "",
        "eval_makespan_mean": "",
        "eval_makespan_std": "",
        "eval_makespan_ci95": "",
        "eval_immediate_avg_jct_mean": "",
        "eval_poisson_avg_jct_mean": "",
        "baseline_fcfs_avg_jct_mean": "",
        "baseline_sjf_bsbf_avg_jct_mean": "",
        "baseline_pollux_avg_jct_mean": "",
        "baseline_fcfs_makespan_mean": "",
        "baseline_sjf_bsbf_makespan_mean": "",
        "baseline_pollux_makespan_mean": "",
        "improvement_vs_sjf_bsbf_pct": "",
        "best_eval_avg_jct": "",
        "checkpoint": "",
    }


def compute_baseline_reference(args, seeds):
    rows = {"fcfs": [], "sjf_bsbf": [], "pollux": []}
    for _mode, with_poisson in ARRIVAL_MODES:
        for seed in seeds:
            baselines = baseline_results(
                seed=seed,
                num_jobs=args.num_jobs,
                num_servers=args.num_servers,
                gpus_per_server=args.gpus_per_server,
                with_poisson_arrivals=with_poisson,
                mean_arrival=args.mean_arrival,
            )
            rows["fcfs"].append(baselines["fifo"])
            rows["sjf_bsbf"].append(baselines["sjf_bsbf"])

            jobs = build_exact_workload(
                seed=seed,
                with_poisson_arrivals=with_poisson,
                mean_arrival=args.mean_arrival,
                num_jobs=args.num_jobs,
            )
            pollux = run_pollux_workload(jobs, num_servers=args.num_servers, gpus_per_server=args.gpus_per_server)
            rows["pollux"].append({k: v for k, v in pollux.items() if k != "env"})

    return {
        "baseline_fcfs_avg_jct_mean": _mean([row["avg_jct"] for row in rows["fcfs"]]),
        "baseline_sjf_bsbf_avg_jct_mean": _mean([row["avg_jct"] for row in rows["sjf_bsbf"]]),
        "baseline_pollux_avg_jct_mean": _mean([row["avg_jct"] for row in rows["pollux"]]),
        "baseline_fcfs_makespan_mean": _mean([row["makespan"] for row in rows["fcfs"]]),
        "baseline_sjf_bsbf_makespan_mean": _mean([row["makespan"] for row in rows["sjf_bsbf"]]),
        "baseline_pollux_makespan_mean": _mean([row["makespan"] for row in rows["pollux"]]),
        "rows": rows,
    }


def evaluate_policy(policy, args, device, seeds):
    rows = []
    mode_rows = {}
    for arrival_mode, with_poisson in ARRIVAL_MODES:
        mode_rows[arrival_mode] = []
        for seed in seeds:
            _, metrics, _ = run_policy_episode(
                policy,
                seed=seed,
                num_jobs=args.num_jobs,
                num_servers=args.num_servers,
                gpus_per_server=args.gpus_per_server,
                with_poisson_arrivals=with_poisson,
                mean_arrival=args.mean_arrival,
                deterministic=True,
                reward_scale=args.reward_scale,
                device=device,
                collect=False,
                candidate_mode=args.candidate_mode,
                feature_mode=args.feature_mode,
            )
            metrics = dict(metrics)
            metrics["arrival_mode"] = arrival_mode
            metrics["seed"] = seed
            rows.append(metrics)
            mode_rows[arrival_mode].append(metrics)

    summary = {}
    summary.update({f"eval_{k}": v for k, v in _summarize_metric(rows, "avg_jct").items()})
    summary.update({f"eval_{k}": v for k, v in _summarize_metric(rows, "makespan").items()})
    for mode, values in mode_rows.items():
        summary[f"eval_{mode}_avg_jct_mean"] = _mean([row["avg_jct"] for row in values])
    return summary, rows


def collect_training_batch(policy, args, device, rng, episodes_to_collect):
    all_steps = []
    summaries = []
    seeds = []
    for _ in range(episodes_to_collect):
        episode_seed = rng.randint(0, 2**31 - 1)
        seeds.append(episode_seed)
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
        all_steps.extend(steps)
        summaries.append(summary)
    return all_steps, summaries, seeds


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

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
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    # Estimate total number of PPO updates for the cosine schedule
    _total_updates = math.ceil(args.episodes / max(1, args.episodes_per_update))
    lr_scheduler = _make_lr_scheduler(optimizer, _total_updates)
    eval_seeds = list(args.eval_seeds)
    baseline_reference = compute_baseline_reference(args, eval_seeds)
    best_eval_jct = float("inf")
    metrics_path = result_dir / "training_metrics.csv"

    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "episode",
                "update",
                "episodes_in_update",
                "seed",
                "return",
                "jobs_finished",
                "avg_jct",
                "avg_jct_std",
                "makespan",
                "makespan_std",
                "loss",
                "policy_loss",
                "value_loss",
                "entropy",
                "learning_rate",
                "eval_avg_jct_mean",
                "eval_avg_jct_std",
                "eval_avg_jct_ci95",
                "eval_makespan_mean",
                "eval_makespan_std",
                "eval_makespan_ci95",
                "eval_immediate_avg_jct_mean",
                "eval_poisson_avg_jct_mean",
                "baseline_fcfs_avg_jct_mean",
                "baseline_sjf_bsbf_avg_jct_mean",
                "baseline_pollux_avg_jct_mean",
                "baseline_fcfs_makespan_mean",
                "baseline_sjf_bsbf_makespan_mean",
                "baseline_pollux_makespan_mean",
                "improvement_vs_sjf_bsbf_pct",
                "best_eval_avg_jct",
                "checkpoint",
                "feature_mode",
                "candidate_mode",
                "architecture",
            ],
        )
        writer.writeheader()

        episode = 0
        update = 0
        while episode < args.episodes:
            update += 1
            episodes_to_collect = min(max(1, args.episodes_per_update), args.episodes - episode)
            steps, summaries, episode_seeds = collect_training_batch(
                policy,
                args,
                device,
                rng,
                episodes_to_collect,
            )
            episode += episodes_to_collect
            update_metrics = ppo_update(
                policy,
                optimizer,
                steps,
                train_epochs=args.train_epochs,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                device=device,
            )
            lr_scheduler.step()

            eval_summary = _empty_eval_summary()
            should_eval = update == 1 or episode % args.eval_interval == 0 or episode == args.episodes
            if should_eval:
                eval_summary, eval_rows = evaluate_policy(policy, args, device, eval_seeds)
                eval_avg_jct = float(eval_summary["eval_avg_jct_mean"])
                baseline_jct = float(baseline_reference["baseline_sjf_bsbf_avg_jct_mean"])
                eval_summary["baseline_fcfs_avg_jct_mean"] = baseline_reference["baseline_fcfs_avg_jct_mean"]
                eval_summary["baseline_sjf_bsbf_avg_jct_mean"] = baseline_reference["baseline_sjf_bsbf_avg_jct_mean"]
                eval_summary["baseline_pollux_avg_jct_mean"] = baseline_reference["baseline_pollux_avg_jct_mean"]
                eval_summary["baseline_fcfs_makespan_mean"] = baseline_reference["baseline_fcfs_makespan_mean"]
                eval_summary["baseline_sjf_bsbf_makespan_mean"] = baseline_reference["baseline_sjf_bsbf_makespan_mean"]
                eval_summary["baseline_pollux_makespan_mean"] = baseline_reference["baseline_pollux_makespan_mean"]
                eval_summary["improvement_vs_sjf_bsbf_pct"] = (
                    (baseline_jct - eval_avg_jct) / max(1e-9, baseline_jct) * 100.0
                )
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
                    "eval_summary": eval_summary,
                    "eval_rows": eval_rows,
                    "baseline_reference": {k: v for k, v in baseline_reference.items() if k != "rows"},
                }
                torch.save(checkpoint, model_dir / "latest.pt")
                if eval_avg_jct < best_eval_jct:
                    best_eval_jct = eval_avg_jct
                    eval_summary["checkpoint"] = "best"
                    torch.save(checkpoint, model_dir / "best.pt")
                else:
                    eval_summary["checkpoint"] = "latest"
                eval_summary["best_eval_avg_jct"] = best_eval_jct

            returns = [sum(step.reward for step in steps)]
            avg_jcts = [float(summary["avg_jct"]) for summary in summaries]
            makespans = [float(summary["makespan"]) for summary in summaries]
            jobs_finished = [float(summary["jobs_finished"]) for summary in summaries]
            current_lr = lr_scheduler.get_last_lr()[0]

            row = {
                "episode": episode,
                "update": update,
                "episodes_in_update": episodes_to_collect,
                "seed": ";".join(str(seed) for seed in episode_seeds),
                "return": returns[0],
                "jobs_finished": _mean(jobs_finished),
                "avg_jct": _mean(avg_jcts),
                "avg_jct_std": _std(avg_jcts),
                "makespan": _mean(makespans),
                "makespan_std": _std(makespans),
                "loss": update_metrics["loss"],
                "policy_loss": update_metrics["policy_loss"],
                "value_loss": update_metrics["value_loss"],
                "entropy": update_metrics["entropy"],
                "learning_rate": current_lr,
                "feature_mode": args.feature_mode,
                "candidate_mode": args.candidate_mode,
                "architecture": args.architecture,
            }
            row.update(eval_summary)
            writer.writerow(row)
            handle.flush()
            print(
                f"episode={episode} update={update} jobs={row['jobs_finished']:.1f} "
                f"train_avg_jct={row['avg_jct']:.3f} loss={update_metrics['loss']:.4f} "
                f"eval_avg_jct={eval_summary['eval_avg_jct_mean']}"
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
    with (result_dir / "validation_baselines.json").open("w", encoding="utf-8") as handle:
        json.dump({k: v for k, v in baseline_reference.items() if k != "rows"}, handle, indent=2)


if __name__ == "__main__":
    main()

