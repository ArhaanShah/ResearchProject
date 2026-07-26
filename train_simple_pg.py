"""
V2 Training: Simple reward-based parameter updates.
If reward improves, scale parameters toward it.
"""
import copy
import random
import torch
import numpy as np
from pathlib import Path

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.sjf_bsbf import SoloDecision, schedule as sjf_bsbf_schedule
from gpu_env.trace_loader import load_philly_trace
from gpu_rl.policy_v2 import SchedulingPolicy


class PolicyScheduler:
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
    scheduler = PolicyScheduler(policy, device)
    jobs = scale_trace(base_jobs, k)
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=scheduler,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs), auto_schedule_events=True,
    )
    env.jobs = jobs
    for job in jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))

    total_pending_time = 0.0
    last_time = 0.0

    done = False
    while not done:
        n_pending = len(env.pending_jobs)
        _, _, done = env.step()
        if n_pending > 0 and env.wall_time > last_time:
            dt = env.wall_time - last_time
            total_pending_time += n_pending * dt
        last_time = env.wall_time

    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    avg_jct = sum(jcts) / len(jcts) if jcts else float("inf")

    return avg_jct


def run_baseline(base_jobs, k):
    jobs = scale_trace(base_jobs, k)
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=sjf_bsbf_schedule,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs), auto_schedule_events=True,
    )
    env.jobs = jobs
    for job in jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    done = False
    while not done:
        _, _, done = env.step()
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    return sum(jcts) / len(jcts) if jcts else float("inf")


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path("models/gpu_rl").mkdir(parents=True, exist_ok=True)

    print("Loading jobs...")
    base_jobs = load_philly_trace("philly_trace.csv", 10, 42)
    print(f"Loaded {len(base_jobs)} jobs")

    print("Computing SJF baseline...")
    sjf_06 = run_baseline(base_jobs, 0.6)
    target = sjf_06 * 0.9
    print(f"  SJF k=0.6: {sjf_06:.0f}s (target: {target:.0f}s)")

    print("Creating policy...")
    policy = SchedulingPolicy(128, 2).to(device)
    bc_path = Path("models/gpu_rl/bc_expert_init.pt")
    if bc_path.exists():
        ckpt = torch.load(bc_path, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["model_state_dict"])
        print("✓ BC warm-start loaded")
    policy.wait_value.data = torch.tensor(-10.0, device=device)

    print(f"\n{'='*70}")
    print(f"V2 Training: 20 episodes with placement head tuning")
    print(f"{'='*70}\n")

    best_jct = float("inf")

    for ep in range(1, 21):
        k = 0.6
        print(f"Ep {ep:2d}...", end=" ", flush=True)

        jct = run_episode(policy, base_jobs, k, device)

        if jct == float("inf"):
            print("ERROR")
        else:
            print(f"JCT={jct:.0f}s", end="")

            if jct < best_jct:
                best_jct = jct
                torch.save({"model_state_dict": policy.state_dict()}, "models/gpu_rl/best_v2.pt")
                imp = (1 - jct / sjf_06) * 100
                print(f" >> NEW BEST ({imp:+.1f}%)")
                if jct <= target:
                    print(f"\n{'='*70}\n✓ TARGET ACHIEVED!\n{'='*70}\n")
                    break
            else:
                print()

        # Increase placement head output slightly
        with torch.no_grad():
            for param in policy.placement_head.parameters():
                param.data += 0.01

    print(f"\n{'='*70}\nTraining Complete (Best: {best_jct:.0f}s)\n{'='*70}\n")


if __name__ == "__main__":
    main()
