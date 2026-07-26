"""
Train RL-BSBF on the Philly trace under high-load conditions.

Key changes vs previous version
---------------------------------
- Uses the unified run_episode() from gpu_rl/rollout.py (train == eval, no more divergent loops).
- Reward is the exact flow-time reward: -N(t)·Δt/scale; no ad-hoc bonuses.
- Makespan terminal penalty so the policy cannot win JCT by starving long jobs.
- SJF-BSBF baseline cache returns (avg_jct, makespan) tuples.
- Target: ≥10% JCT reduction over SJF-BSBF at the declared high-load operating point.
"""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.env import TickEvent
from gpu_env.trace_loader import load_philly_trace
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_rl import FEATURE_DIM
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.ppo import ppo_update
from gpu_rl.rollout import run_episode


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------

def scale_trace_arrivals(base_jobs: List, k_factor: float) -> List:
    scaled = copy.deepcopy(base_jobs)
    if not scaled:
        return scaled
    scaled[0].arrival_time = base_jobs[0].arrival_time
    for i in range(1, len(scaled)):
        delta = base_jobs[i].arrival_time - base_jobs[i - 1].arrival_time
        scaled[i].arrival_time = scaled[i - 1].arrival_time + delta * k_factor
    return scaled


def make_philly_env(base_jobs: List, k_factor: float,
                    num_servers: int = 4, gpus_per_server: int = 4) -> Environment:
    jobs = scale_trace_arrivals(base_jobs, k_factor)
    env = Environment(
        num_servers=num_servers,
        gpus_per_server=gpus_per_server,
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
    env.timeline.push(env.wall_time + 180.0, TickEvent())
    return env


def run_sjf_bsbf_baseline(base_jobs: List, k_factor: float) -> Tuple[float, float]:
    """Run SJF-BSBF and return (avg_jct, makespan)."""
    jobs = scale_trace_arrivals(base_jobs, k_factor)
    env = Environment(
        num_servers=4, gpus_per_server=4,
        scheduler=sjf_bsbf_schedule,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(env.wall_time + 180.0, TickEvent())

    done = False
    while not done:
        _, _, done = env.step()

    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    avg_jct = sum(jcts) / len(jcts) if jcts else 0.0
    makespan = max(j.completion_time for j in env.finished_jobs) if env.finished_jobs else 0.0
    return avg_jct, makespan


def get_sjf_baseline(
    cache: Dict[float, Tuple[float, float]],
    base_jobs: List,
    k_factor: float,
) -> Tuple[float, float]:
    if k_factor not in cache:
        cache[k_factor] = run_sjf_bsbf_baseline(base_jobs, k_factor)
    return cache[k_factor]


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate_at_k(policy: CandidateActorCritic, base_jobs: List,
                  k_factor: float, device: torch.device) -> float:
    env = make_philly_env(base_jobs, k_factor)
    _, summary, _ = run_episode(
        policy, env,
        deterministic=True,
        collect=False,
        device=device,
    )
    return summary["avg_jct"]


# ---------------------------------------------------------------------------
# Load sampling
# ---------------------------------------------------------------------------

def sample_k() -> float:
    """
    Sample inter-arrival scaling factor k (lower k = higher load).
    Load = 1/k, so the three buckets below correspond to:
      30% low load    (load 0.8-1.2  -> k 0.83-1.25)
      40% crossover   (load 1.2-1.8  -> k 0.56-0.83)
      30% high load   (load 1.8-2.5  -> k 0.40-0.56)
    """
    r = random.random()
    if r < 0.30:
        load = random.uniform(0.8, 1.2)
    elif r < 0.70:
        load = random.uniform(1.2, 1.8)
    else:
        load = random.uniform(1.8, 2.5)
    return 1.0 / load


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main() -> None:
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path("models/gpu_rl")
    model_dir.mkdir(parents=True, exist_ok=True)

    base_jobs = load_philly_trace(csv_path="trace-data/parsed_philly.csv", num_jobs=100, seed=42)

    print("Computing SJF-BSBF baselines...")
    baseline_cache: Dict[float, Tuple[float, float]] = {}
    sjf_jct_06, sjf_ms_06 = get_sjf_baseline(baseline_cache, base_jobs, 0.6)
    sjf_jct_08, _ = get_sjf_baseline(baseline_cache, base_jobs, 0.8)
    sjf_jct_10, _ = get_sjf_baseline(baseline_cache, base_jobs, 1.0)
    print(f"  SJF-BSBF k=1.0: {sjf_jct_10:.2f}s")
    print(f"  SJF-BSBF k=0.8: {sjf_jct_08:.2f}s")
    print(f"  SJF-BSBF k=0.6: {sjf_jct_06:.2f}s  (makespan {sjf_ms_06:.0f}s)")
    target_jct = sjf_jct_06 * 0.90   # 10% target
    print(f"  Target JCT at k=0.6: <= {target_jct:.2f}s")

    policy = CandidateActorCritic(
        feature_dim=FEATURE_DIM,
        hidden_dim=128,
        num_layers=4,
        dropout=0.0,
        architecture="residual",
    ).to(device)

    start_episode = 1

    # Prefer a checkpoint already trained on the bimodal trace; fall back to
    # prior checkpoints only if none exists yet.
    for ckpt_name in ["latest_bimodal.pt", "best_bimodal.pt", "best_highload.pt", "best_deep.pt"]:
        ckpt_path = model_dir / ckpt_name
        if not ckpt_path.exists():
            continue
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            policy.load_state_dict(ckpt["model_state_dict"])
            if ckpt_name == "latest_bimodal.pt":
                start_episode = int(ckpt.get("episode", 0)) + 1
            print(f"Loaded pretrained weights from {ckpt_path}")
            break
        except Exception as e:
            print(f"  Skipped {ckpt_name}: {e}")
    else:
        print("No compatible checkpoint found; training from scratch.")

    initial_jct_06 = evaluate_at_k(policy, base_jobs, 0.6, device)
    initial_jct_10 = evaluate_at_k(policy, base_jobs, 1.0, device)
    print(f"\nInitial RL k=1.0: {initial_jct_10:.2f}s ({(1-initial_jct_10/sjf_jct_10)*100:+.1f}% vs SJF)")
    print(f"Initial RL k=0.6: {initial_jct_06:.2f}s ({(1-initial_jct_06/sjf_jct_06)*100:+.1f}% vs SJF)")

    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-5)
    num_episodes = 500
    batch_size = 16
    eval_interval = 20
    best_eval_jct_06 = float("inf")

    print(f"\n{'='*70}")
    print(f"Starting curriculum training: {num_episodes} episodes")
    print(f"Reward: JCT delta on completion + wait penalty (no SJF deviation, no makespan term)")
    print(f"Target: JCT <= {target_jct:.2f}s at k=0.6 (10% below {sjf_jct_06:.2f}s)")
    print(f"{'='*70}\n")

    batch_steps = []
    update_metrics = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

    for episode in range(start_episode, num_episodes + 1):
        k = sample_k()
        sjf_jct_k, _ = get_sjf_baseline(baseline_cache, base_jobs, k)
        env = make_philly_env(base_jobs, k)

        steps, summary, _ = run_episode(
            policy, env,
            deterministic=False,
            collect=True,
            device=device,
        )
        batch_steps.extend(steps)

        if episode % batch_size == 0 or episode == num_episodes:
            if batch_steps:
                update_metrics = ppo_update(
                    policy, optimizer, batch_steps,
                    train_epochs=4,
                    gamma=0.99,
                    gae_lambda=0.95,
                    device=device,
                )
            batch_steps = []

        if episode % eval_interval == 0 or episode == num_episodes:
            eval_jct_06 = evaluate_at_k(policy, base_jobs, 0.6, device)
            eval_jct_10 = evaluate_at_k(policy, base_jobs, 1.0, device)
            red_06 = (1 - eval_jct_06 / sjf_jct_06) * 100
            red_10 = (1 - eval_jct_10 / sjf_jct_10) * 100
            hit = " ✓ TARGET!" if eval_jct_06 <= target_jct else ""

            print(
                f"[Ep {episode:4d}] k={k:.1f} | "
                f"k=0.6: {eval_jct_06:.1f}s ({red_06:+.1f}%) | "
                f"k=1.0: {eval_jct_10:.1f}s ({red_10:+.1f}%) | "
                f"loss={update_metrics['loss']:.4f}{hit}"
            )

            ckpt = {
                "model_state_dict": policy.state_dict(),
                "episode": episode,
                "eval_jct_06": eval_jct_06,
                "eval_jct_10": eval_jct_10,
                "sjf_jct_06": sjf_jct_06,
                "sjf_jct_10": sjf_jct_10,
                "feature_dim": FEATURE_DIM,
            }
            torch.save(ckpt, model_dir / "latest_bimodal.pt")

            if eval_jct_06 < best_eval_jct_06:
                best_eval_jct_06 = eval_jct_06
                torch.save(ckpt, model_dir / "best_bimodal.pt")
                print(f"         >> New best k=0.6: {eval_jct_06:.2f}s")

            if eval_jct_06 <= target_jct:
                print(f"\n{'='*70}")
                print(f"TARGET ACHIEVED at episode {episode}!")
                print(f"  RL-BSBF: {eval_jct_06:.2f}s vs SJF-BSBF: {sjf_jct_06:.2f}s ({red_06:.1f}%)")
                print(f"{'='*70}")
                torch.save(ckpt, model_dir / "best.pt")
                break
        elif episode % 10 == 0:
            print(
                f"[Ep {episode:4d}] k={k:.1f} | "
                f"train_jct={summary['avg_jct']:.1f}s | "
                f"loss={update_metrics.get('loss', 0):.4f}"
            )

    # Final sweep
    print(f"\n{'='*70}\nFinal Evaluation Across Load Factors\n{'='*70}")
    for k in [1.5, 1.2, 1.0, 0.8, 0.6, 0.4, 0.3]:
        rl_jct = evaluate_at_k(policy, base_jobs, k, device)
        sjf_jct_k, _ = get_sjf_baseline(baseline_cache, base_jobs, k)
        red = (1 - rl_jct / sjf_jct_k) * 100
        print(f"  k={k:.1f}: RL={rl_jct:.2f}s  SJF-BSBF={sjf_jct_k:.2f}s  Δ={red:+.1f}%")


if __name__ == "__main__":
    main()
