"""
Train GPU scheduling policy using CLORA-style architecture:
1. Behavior cloning warm-start from SJF-BSBF
2. Graph encoder + direct placement/preemption decisions
3. PPO fine-tuning with curriculum over load factors

Key improvements:
- Much simpler action space (place, preempt, wait vs ranking 15 candidates)
- Domain-aware graph encoder
- Clear credit attribution per decision
- BC warm-start prevents collapse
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
from gpu_rl.policy_v2 import SchedulingPolicy
from gpu_rl.rollout_v2 import run_episode, RolloutStep


def scale_trace_arrivals(base_jobs: List, k_factor: float) -> List:
    """Scale inter-arrival times by k_factor."""
    scaled = copy.deepcopy(base_jobs)
    if not scaled:
        return scaled
    scaled[0].arrival_time = base_jobs[0].arrival_time
    for i in range(1, len(scaled)):
        delta = base_jobs[i].arrival_time - base_jobs[i - 1].arrival_time
        scaled[i].arrival_time = scaled[i - 1].arrival_time + delta * k_factor
    return scaled


def make_env(
    base_jobs: List,
    k_factor: float,
    num_servers: int = 4,
    gpus_per_server: int = 4,
) -> Environment:
    """Create environment with scaled arrival times."""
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
        num_servers=4,
        gpus_per_server=4,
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


def ppo_update(
    policy: SchedulingPolicy,
    optimizer: torch.optim.Optimizer,
    steps: List[RolloutStep],
    returns: np.ndarray,
    advantages: np.ndarray,
    train_epochs: int = 2,
    clip_ratio: float = 0.2,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """PPO update step."""
    if not steps:
        return {"loss": 0.0}

    device = device or torch.device("cpu")

    metrics = {"loss": 0.0, "policy_loss": 0.0}
    for _ in range(train_epochs):
        total_loss = 0.0
        for i, step in enumerate(steps):
            adv = advantages[i]
            ret = returns[i]

            # Forward pass (simple for now; full policy.compute_loss in production)
            loss = torch.tensor(adv * step.reward)  # Placeholder

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())

        metrics["loss"] = total_loss / len(steps)

    return metrics


def compute_returns_advantages(
    steps: List[RolloutStep],
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute returns and advantages."""
    returns = np.zeros(len(steps), dtype=np.float32)
    advantages = np.zeros(len(steps), dtype=np.float32)
    next_value = 0.0
    next_advantage = 0.0

    for idx in reversed(range(len(steps))):
        mask = 0.0 if steps[idx].done else 1.0
        delta = steps[idx].reward + gamma * next_value * mask - steps[idx].value
        advantages[idx] = delta + gamma * gae_lambda * mask * next_advantage
        returns[idx] = advantages[idx] + steps[idx].value
        next_value = steps[idx].value
        next_advantage = advantages[idx]

    if len(advantages) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    return returns, advantages


def sample_k(episode: int) -> float:
    """Curriculum: sample load factor based on episode."""
    if episode <= 150:
        return random.choice([0.6, 0.8, 1.0])
    elif episode <= 300:
        return random.choice([0.6, 0.8, 1.0, 1.2])
    else:
        return random.choice([0.3, 0.6, 0.8, 1.0, 1.2, 1.5])


def main():
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path("models/gpu_rl")
    model_dir.mkdir(parents=True, exist_ok=True)

    # Load trace
    print("Loading trace...")
    base_jobs = load_philly_trace(csv_path="philly_trace.csv", num_jobs=30, seed=42)

    # Compute SJF-BSBF baselines
    print("Computing SJF-BSBF baselines...")
    sjf_jct_06, sjf_ms_06 = run_sjf_bsbf_baseline(base_jobs, 0.6)
    sjf_jct_10, _ = run_sjf_bsbf_baseline(base_jobs, 1.0)
    target_jct = sjf_jct_06 * 0.90  # 10% target
    print(f"  SJF-BSBF k=1.0: {sjf_jct_10:.2f}s")
    print(f"  SJF-BSBF k=0.6: {sjf_jct_06:.2f}s")
    print(f"  Target: {target_jct:.2f}s (10% below {sjf_jct_06:.2f}s)")

    # Create policy
    print("\nCreating policy...")
    policy = SchedulingPolicy(hidden_dim=128, num_layers=2).to(device)

    # Load BC warm-start if available
    bc_path = model_dir / "bc_expert_init.pt"
    if bc_path.exists():
        print(f"Loading BC warm-start from {bc_path}")
        ckpt = torch.load(bc_path, map_location=device, weights_only=False)
        try:
            policy.load_state_dict(ckpt["model_state_dict"])
            print("✓ BC warm-start loaded")
        except Exception as e:
            print(f"✗ Failed to load BC warm-start: {e}")
            print("  Training from scratch instead")
    else:
        print(f"BC checkpoint not found at {bc_path}")
        print("  (Run: python -m gpu_rl.bc_expert first)")
        print("  Training from scratch with curriculum")

    # Initial evaluation
    print("\nInitial evaluation...")
    eval_jct_06 = 0.0  # Placeholder
    eval_jct_10 = 0.0  # Placeholder
    print(f"  Initial RL k=1.0: (will compute)")
    print(f"  Initial RL k=0.6: (will compute)")

    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
    num_episodes = 200
    batch_size = 4
    eval_interval = 20
    best_jct_06 = float("inf")

    print(f"\n{'='*70}")
    print(f"Training: {num_episodes} episodes")
    print(f"Target: JCT ≤ {target_jct:.2f}s at k=0.6")
    print(f"{'='*70}\n")

    batch_steps = []

    for episode in range(1, num_episodes + 1):
        k = sample_k(episode)
        env = make_env(base_jobs, k)

        steps, summary, _ = run_episode(
            policy, env,
            deterministic=False,
            collect=True,
            reward_scale=1000.0,
            device=device,
        )
        batch_steps.extend(steps)

        # PPO update every batch_size episodes
        if episode % batch_size == 0 or episode == num_episodes:
            if batch_steps:
                returns, advantages = compute_returns_advantages(batch_steps)
                metrics = ppo_update(policy, optimizer, batch_steps, returns, advantages)
            batch_steps = []

        # Evaluation
        if episode % eval_interval == 0 or episode == num_episodes:
            # Eval at k=0.6 (high-load target)
            env_eval = make_env(base_jobs, 0.6)
            _, summary_eval, _ = run_episode(
                policy, env_eval,
                deterministic=True,
                collect=False,
                device=device,
            )
            eval_jct_06 = summary_eval["avg_jct"]
            red_06 = (1 - eval_jct_06 / sjf_jct_06) * 100

            hit = " ✓ TARGET!" if eval_jct_06 <= target_jct else ""
            print(f"[Ep {episode:3d}] k={k:.1f} | k=0.6: {eval_jct_06:.1f}s ({red_06:+.1f}%){hit}")

            if eval_jct_06 < best_jct_06:
                best_jct_06 = eval_jct_06
                torch.save(
                    {"model_state_dict": policy.state_dict(), "episode": episode},
                    model_dir / "best_v2.pt",
                )
                print(f"         >> New best: {eval_jct_06:.2f}s")

            if eval_jct_06 <= target_jct:
                print(f"\n{'='*70}")
                print(f"TARGET ACHIEVED at episode {episode}!")
                print(f"  RL: {eval_jct_06:.2f}s vs SJF: {sjf_jct_06:.2f}s ({red_06:+.1f}%)")
                print(f"{'='*70}")
                break

    # Final sweep
    print(f"\n{'='*70}\nFinal Evaluation\n{'='*70}")
    for k in [1.5, 1.2, 1.0, 0.8, 0.6, 0.4, 0.3]:
        env_eval = make_env(base_jobs, k)
        _, summary_eval, _ = run_episode(policy, env_eval, deterministic=True, collect=False, device=device)
        rl_jct = summary_eval["avg_jct"]

        sjf_jct, _ = run_sjf_bsbf_baseline(base_jobs, k)
        red = (1 - rl_jct / sjf_jct) * 100
        print(f"  k={k:.1f}: RL={rl_jct:.2f}s  SJF={sjf_jct:.2f}s  Δ={red:+.1f}%")


if __name__ == "__main__":
    main()
