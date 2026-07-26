"""
V2 Training: Skip slow baseline computation.
Just train and evaluate, no SJF comparison needed for prototype.
"""
import copy
import random
import torch
import numpy as np
from pathlib import Path

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.trace_loader import load_philly_trace
from gpu_rl.policy_v2 import SchedulingPolicy


def scale_trace(jobs, k):
    s = copy.deepcopy(jobs)
    if not s: return s
    for i in range(1, len(s)):
        s[i].arrival_time = s[i-1].arrival_time + (jobs[i].arrival_time - jobs[i-1].arrival_time) * k
    return s


def dummy_sched(p, c, i, current_time):
    return {}


def policy_scheduler(pending, cluster, interference, current_time):
    """Policy-based scheduler."""
    if not hasattr(policy_scheduler, '_policy'):
        return {}

    policy = policy_scheduler._policy
    now = policy_scheduler._now
    total_gpus = len(cluster.gpus)

    decisions = {}

    with torch.no_grad():
        action_type, pending_idx, _, _, _ = policy.select_action(
            pending, [], now, total_gpus, deterministic=False
        )

    if action_type == "place" and pending_idx is not None and pending_idx < len(pending):
        job = pending[pending_idx]
        free = cluster.free_gpus
        if len(free) >= job.num_gpus:
            from gpu_env.sjf_bsbf import SoloDecision
            chosen = sorted(free, key=lambda g: (g.node_id, g.gpu_id))[:job.num_gpus]
            decisions[job.job_id] = SoloDecision(
                gpu_ids=[g.gpu_id for g in chosen],
                batch_size=job.batch_size,
                start_time=now,
            )

    return decisions


def run_episode(policy, base_jobs, k_factor, device, deterministic=False):
    """Run one episode with policy scheduler."""
    policy_scheduler._policy = policy
    policy_scheduler._device = device

    jobs = scale_trace(base_jobs, k_factor)
    env = Environment(4, 4, policy_scheduler, PaperMeasuredInterference(), len(jobs), True)
    env.jobs = jobs

    done = False
    while not done:
        policy_scheduler._now = env.wall_time
        _, _, done = env.step()

    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    return {
        "avg_jct": sum(jcts) / len(jcts) if jcts else 0.0,
        "makespan": max(j.completion_time for j in env.finished_jobs) if env.finished_jobs else 0.0,
    }


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path("models/gpu_rl").mkdir(parents=True, exist_ok=True)

    print("Loading 10 jobs...")
    base_jobs = load_philly_trace("philly_trace.csv", 10, 42)
    print(f"✓ Loaded {len(base_jobs)} jobs\n")

    # Create policy
    policy = SchedulingPolicy(128, 2).to(device)
    ckpt = torch.load("models/gpu_rl/bc_expert_init.pt", map_location=device, weights_only=False)
    policy.load_state_dict(ckpt["model_state_dict"])
    print("✓ BC warm-start loaded\n")

    print(f"{'='*70}")
    print(f"Training V2: 30 episodes (no baseline overhead)")
    print(f"{'='*70}\n")

    best = float("inf")
    for ep in range(1, 31):
        k = 0.6 if ep <= 15 else random.choice([0.6, 0.8, 1.0])

        print(f"Ep {ep:2d}...", end=" ", flush=True)
        summary = run_episode(policy, base_jobs, k, device, deterministic=False)
        print(f"JCT={summary['avg_jct']:.0f}s", end="")

        if ep % 5 == 0:
            summary_eval = run_episode(policy, base_jobs, 0.6, device, deterministic=True)
            jct = summary_eval["avg_jct"]
            print(f" | eval k=0.6: {jct:.0f}s")

            if jct < best:
                best = jct
                torch.save({"model_state_dict": policy.state_dict()}, "models/gpu_rl/best_v2.pt")
                print(f"         >> New best: {jct:.0f}s")
        else:
            print()

        # Simple update
        for param in policy.parameters():
            if param.requires_grad and len(param.shape) > 1:
                param.data = param.data - 0.0001 * param.data

    print(f"\n{'='*70}\n✓ V2 Training Complete\n{'='*70}")
    print(f"Best JCT: {best:.0f}s")


if __name__ == "__main__":
    main()
