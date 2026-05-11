from __future__ import annotations

import argparse
import copy
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch

from fifo import build_exact_workload, fifo_schedule, run_workload
from gpu_env import schedule as sjf_bsbf_schedule
from gpu_env.pollux import run_pollux_workload
from gpu_rl import FEATURE_DIM
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.ppo import run_policy_episode


METRIC_FIELDS = ["jobs_finished", "avg_jct", "makespan", "min_jct", "max_jct"]
ROW_FIELDS = ["scheduler", "seed", "arrival_mode"] + METRIC_FIELDS


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare Pollux against FCFS, SJF-BSBF, and optional RL on GPU scheduling workloads."
    )
    parser.add_argument("--checkpoint", type=str, default="models/gpu_rl/best.pt")
    parser.add_argument("--num-jobs", type=int, default=30)
    parser.add_argument("--num-servers", type=int, default=4)
    parser.add_argument("--gpus-per-server", type=int, default=4)
    parser.add_argument("--mean-arrival", type=float, default=71.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[34])
    parser.add_argument("--arrival-modes", choices=["immediate", "poisson"], nargs="+", default=["immediate", "poisson"])
    parser.add_argument("--result-dir", type=str, default="results/pollux")
    return parser.parse_args()


def _metrics_only(metrics: Dict[str, object]) -> Dict[str, float]:
    values = {field: float(metrics[field]) for field in METRIC_FIELDS}
    values["jobs_finished"] = int(values["jobs_finished"])
    return values


def _add_row(rows: List[Dict[str, object]], scheduler: str, seed: int, arrival_mode: str, metrics: Dict[str, object]) -> None:
    row: Dict[str, object] = {"scheduler": scheduler, "seed": seed, "arrival_mode": arrival_mode}
    row.update(_metrics_only(metrics))
    rows.append(row)


def _load_policy(path: Path, device: torch.device) -> Tuple[Optional[CandidateActorCritic], Optional[Dict[str, object]]]:
    if not path.exists():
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


def build_rows(
    seeds: Iterable[int],
    num_jobs: int = 30,
    num_servers: int = 4,
    gpus_per_server: int = 4,
    mean_arrival: float = 71.0,
    arrival_modes: Iterable[str] = ("immediate", "poisson"),
    checkpoint: str = "models/gpu_rl/best.pt",
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(checkpoint)
    policy, checkpoint_data = _load_policy(checkpoint_path, device)
    rl_skipped = policy is None
    uses_legacy_features = bool(checkpoint_data) and int(checkpoint_data.get("feature_dim", FEATURE_DIM)) != FEATURE_DIM
    candidate_mode = "expanded"
    feature_mode = "expanded"
    if checkpoint_data is not None:
        candidate_mode = str(checkpoint_data.get("candidate_mode", "baseline" if uses_legacy_features else "expanded"))
        feature_mode = str(checkpoint_data.get("feature_mode", "legacy24" if uses_legacy_features else "expanded"))

    rows: List[Dict[str, object]] = []
    for arrival_mode in arrival_modes:
        with_poisson = arrival_mode == "poisson"
        for seed in seeds:
            jobs = build_exact_workload(
                seed=seed,
                with_poisson_arrivals=with_poisson,
                mean_arrival=mean_arrival,
                num_jobs=num_jobs,
            )
            fcfs = run_workload(copy.deepcopy(jobs), fifo_schedule, num_servers, gpus_per_server)
            sjf_bsbf = run_workload(copy.deepcopy(jobs), sjf_bsbf_schedule, num_servers, gpus_per_server)
            pollux = run_pollux_workload(copy.deepcopy(jobs), num_servers, gpus_per_server)

            _add_row(rows, "fcfs", seed, arrival_mode, fcfs)
            _add_row(rows, "sjf_bsbf", seed, arrival_mode, sjf_bsbf)
            _add_row(rows, "pollux", seed, arrival_mode, pollux)

            if policy is not None:
                _, rl_metrics, _ = run_policy_episode(
                    policy,
                    seed=seed,
                    num_jobs=num_jobs,
                    num_servers=num_servers,
                    gpus_per_server=gpus_per_server,
                    with_poisson_arrivals=with_poisson,
                    mean_arrival=mean_arrival,
                    deterministic=True,
                    device=device,
                    collect=False,
                    candidate_mode=candidate_mode,
                    feature_mode=feature_mode,
                )
                _add_row(rows, "rl", seed, arrival_mode, rl_metrics)

    metadata = {
        "checkpoint": str(checkpoint_path),
        "rl_skipped": rl_skipped,
        "rl_skip_reason": None if not rl_skipped else f"checkpoint not found: {checkpoint_path}",
    }
    return rows, metadata


def summarize(rows: Iterable[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["arrival_mode"], row["scheduler"])].append(row)

    summary: List[Dict[str, object]] = []
    for (arrival_mode, scheduler), values in sorted(grouped.items()):
        item: Dict[str, object] = {
            "arrival_mode": arrival_mode,
            "scheduler": scheduler,
            "num_seeds": len(values),
        }
        for field in METRIC_FIELDS:
            item[f"mean_{field}"] = sum(float(row[field]) for row in values) / len(values)
        summary.append(item)
    return summary


def write_results(rows: List[Dict[str, object]], metadata: Dict[str, object], result_dir: Path) -> Tuple[Path, Path]:
    result_dir.mkdir(parents=True, exist_ok=True)
    csv_path = result_dir / "pollux_comparison.csv"
    json_path = result_dir / "pollux_comparison.json"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ROW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    payload = dict(metadata)
    payload["summary"] = summarize(rows)
    payload["rows"] = rows
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    return csv_path, json_path


def main():
    args = parse_args()
    rows, metadata = build_rows(
        seeds=args.seeds,
        num_jobs=args.num_jobs,
        num_servers=args.num_servers,
        gpus_per_server=args.gpus_per_server,
        mean_arrival=args.mean_arrival,
        arrival_modes=args.arrival_modes,
        checkpoint=args.checkpoint,
    )
    csv_path, json_path = write_results(rows, metadata, Path(args.result_dir))

    if metadata["rl_skipped"]:
        print(f"RL skipped: {metadata['rl_skip_reason']}")
    print("Mean metrics:")
    for item in summarize(rows):
        print(
            f"{item['arrival_mode']:9s} {item['scheduler']:7s} "
            f"jobs={item['mean_jobs_finished']:.1f} "
            f"avg_jct={item['mean_avg_jct']:.3f} "
            f"makespan={item['mean_makespan']:.3f}"
        )
    print(f"Wrote {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
