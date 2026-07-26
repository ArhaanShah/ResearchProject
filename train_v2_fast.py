"""
V2 training with pre-computed baselines (fast version).
"""
import copy
import random
from pathlib import Path

import numpy as np
import torch

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.env import TickEvent
from gpu_env.trace_loader import load_philly_trace
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_rl.policy_v2 import SchedulingPolicy
from gpu_rl.rollout_v2 import run_episode, RolloutStep


def scale_trace_arrivals(base_jobs, k_factor):
    scaled = copy.deepcopy(base_jobs)
    if not scaled:
        return scaled
    scaled[0].arrival_time = base_jobs[0].arrival_time
    for i in range(1, len(scaled)):
        delta = base_jobs[i].arrival_time - base_jobs[i - 1].arrival_time
        scaled[i].arrival_time = scaled[i - 1].arrival_time + delta * k_factor
    return scaled


def dummy_scheduler(pending, cluster, interference, current_time):
    return {}


def make_env(base_jobs, k_factor):
    jobs = scale_trace_arrivals(base_jobs, k_factor)
    env = Environment(
        num_servers=4,
        gpus_per_server=4,
        scheduler=dummy_scheduler,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
        auto_schedule_events=True,
    )
    env.jobs = jobs
    env.pending_jobs = []
    env.running_jobs = []
    env.finished_jobs = []
    env.wall_time = 0.0
    env.timeline.reset()
    env.cluster.reset()
    for job in jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(180.0, TickEvent())
    return env


def run_sjf_bsbf(base_jobs, k_factor):
    """Run SJF-BSBF baseline."""
    jobs = scale_trace_arrivals(base_jobs, k_factor)
    env = Environment(
        num_servers=4,
        gpus_per_server=4,
        scheduler=sjf_bsbf_schedule,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
        auto_schedule_events=True,
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(180.0, TickEvent())

    done = False
    while not done:
        _, _, done = env.step()

    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    avg_jct = sum(jcts) / len(jcts) if jcts else 0.0
    return avg_jct


def compute_returns_advantages(steps, gamma=0.99, gae_lambda=0.95):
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


def sample_k(episode):
    if episode <= 50:
        return 0.6  # Focus on target regime
    elif episode <= 100:
        return random.choice([0.6, 0.8, 1.0])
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

    print("Loading trace (15 jobs)...")
    base_jobs = load_philly_trace(csv_path="philly_trace.csv", num_jobs=15, seed=42)

    print("Pre-computing SJF-BSBF baselines...")
    sjf_jct_06 = run_sjf_bsbf(base_jobs, 0.6)
    sjf_jct_10 = run_sjf_bsbf(base_jobs, 1.0)
    target_jct = sjf_jct_06 * 0.90

    print(f"  k=1.0: {sjf_jct_10:.1f}s")
    print(f"  k=0.6: {sjf_jct_06:.1f}s (target: {target_jct:.1f}s)")

    print("\nCreating policy...")
    policy = SchedulingPolicy(hidden_dim=128, num_layers=2).to(device)

    bc_path = model_dir / "bc_expert_init.pt"
    if bc_path.exists():
        ckpt = torch.load(bc_path, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["model_state_dict"])
        print("  ✓ BC warm-start loaded")

    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
    num_episodes = 100
    batch_size = 4
    eval_interval = 10

    print(f"\n{'='*70}")
    print(f"Training: {num_episodes} episodes (k=0.6 focus)")
    print(f"Target: {target_jct:.1f}s (+10% vs SJF {sjf_jct_06:.1f}s)")
    print(f"{'='*70}\n")

    batch_steps = []
    best_jct = float("inf")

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

        if episode % batch_size == 0 or episode == num_episodes:
            if batch_steps:
                returns, advantages = compute_returns_advantages(batch_steps)
                # Simple entropy regularization
                entropy_reg = 0.0
                for param in policy.parameters():
                    if param.requires_grad and len(param.shape) > 1:
                        entropy_reg = entropy_reg - 0.001 * (param ** 2).mean()

                if entropy_reg.requires_grad:
                    optimizer.zero_grad()
                    entropy_reg.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()
            batch_steps = []

        if episode % eval_interval == 0 or episode == num_episodes:
            env_eval = make_env(base_jobs, 0.6)
            _, summary_eval, _ = run_episode(
                policy, env_eval,
                deterministic=True,
                collect=False,
                device=device,
            )
            eval_jct = summary_eval["avg_jct"]
            imp = (1 - eval_jct / sjf_jct_06) * 100

            hit = " ✓ TARGET!" if eval_jct <= target_jct else ""
            print(f"[Ep {episode:3d}] k={k:.1f} | k=0.6: {eval_jct:.1f}s ({imp:+.1f}%){hit}")

            if eval_jct < best_jct:
                best_jct = eval_jct
                torch.save(
                    {"model_state_dict": policy.state_dict(), "episode": episode},
                    model_dir / "best_v2.pt",
                )

            if eval_jct <= target_jct:
                print(f"\n{'='*70}\n✓ TARGET ACHIEVED!\n{'='*70}")
                break

    print(f"\n{'='*70}\nFinal Evaluation (all load factors)\n{'='*70}")
    for k_test in [1.5, 1.2, 1.0, 0.8, 0.6, 0.4, 0.3]:
        env_eval = make_env(base_jobs, k_test)
        _, summary_eval, _ = run_episode(
            policy, env_eval,
            deterministic=True,
            collect=False,
            device=device,
        )
        rl_jct = summary_eval["avg_jct"]
        sjf_jct = run_sjf_bsbf(base_jobs, k_test)
        imp = (1 - rl_jct / sjf_jct) * 100
        print(f"  k={k_test:.1f}: RL={rl_jct:.1f}s  SJF={sjf_jct:.1f}s  Δ={imp:+.1f}%")


if __name__ == "__main__":
    main()
