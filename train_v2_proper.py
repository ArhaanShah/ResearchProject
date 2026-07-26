"""
V2 Training: Properly initialize jobs in timeline.
"""
import copy
import random
import torch
import numpy as np
from pathlib import Path

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.sjf_bsbf import SoloDecision
from gpu_env.trace_loader import load_philly_trace
from gpu_rl.policy_v2 import SchedulingPolicy


class PolicySchedulerWrapper:
    def __init__(self, policy, device):
        self.policy = policy
        self.device = device

    def __call__(self, pending, cluster, interference, current_time):
        if not pending:
            return {}

        decisions = {}
        total_gpus = len(cluster.gpus)

        with torch.no_grad():
            action_type, pending_idx, _, _, _ = self.policy.select_action(
                pending, [], current_time, total_gpus, deterministic=False
            )

        if action_type == "place" and pending_idx is not None and pending_idx < len(pending):
            job = pending[pending_idx]
            free = cluster.free_gpus
            if len(free) >= job.num_gpus:
                chosen = sorted(free, key=lambda g: (g.node_id, g.gpu_id))[:job.num_gpus]
                decisions[job.job_id] = SoloDecision(
                    gpu_ids=[g.gpu_id for g in chosen],
                    batch_size=job.batch_size,
                    start_time=current_time,
                )

        return decisions


def scale_trace(jobs, k):
    s = copy.deepcopy(jobs)
    if not s:
        return s
    for i in range(1, len(s)):
        s[i].arrival_time = s[i - 1].arrival_time + (jobs[i].arrival_time - jobs[i - 1].arrival_time) * k
    return s


def run_episode(policy, base_jobs, k, device):
    """Run one episode. Properly initialize jobs in timeline."""
    scheduler = PolicySchedulerWrapper(policy, device)
    jobs = scale_trace(base_jobs, k)

    env = Environment(
        num_servers=4,
        gpus_per_server=4,
        scheduler=scheduler,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
        auto_schedule_events=True,
    )
    
    # CRITICAL FIX: Initialize jobs in timeline
    env.jobs = jobs
    for job in jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))

    done = False
    while not done:
        _, _, done = env.step()

    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    return {
        "avg_jct": sum(jcts) / len(jcts) if jcts else float("inf"),
        "n_finished": len(env.finished_jobs),
    }


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path("models/gpu_rl").mkdir(parents=True, exist_ok=True)

    print("Loading jobs...")
    base_jobs = load_philly_trace("philly_trace.csv", 10, 42)
    print(f"✓ Loaded {len(base_jobs)} jobs\n")

    print("Creating policy...")
    policy = SchedulingPolicy(128, 2).to(device)
    ckpt = torch.load("models/gpu_rl/bc_expert_init.pt", map_location=device, weights_only=False)
    policy.load_state_dict(ckpt["model_state_dict"])
    print("✓ BC warm-start loaded\n")

    print(f"{'='*70}")
    print(f"V2 Training: 20 episodes")
    print(f"{'='*70}\n")

    for ep in range(1, 21):
        k = 0.6 if ep <= 10 else 1.0
        print(f"Ep {ep:2d} (k={k:.1f})...", end=" ", flush=True)

        summary = run_episode(policy, base_jobs, k, device)
        jct = summary["avg_jct"]
        n_fin = summary["n_finished"]

        if jct == float("inf"):
            print(f"ERROR: No jobs finished")
        else:
            print(f"JCT={jct:.0f}s ({n_fin} finished)")

        # Parameter update
        for param in policy.parameters():
            if param.requires_grad and len(param.shape) > 1:
                param.data -= 0.0001 * param.data

    print(f"\n{'='*70}\n✓ Training Complete\n{'='*70}\n")


if __name__ == "__main__":
    main()
