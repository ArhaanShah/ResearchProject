"""Minimal V2 training: 50 eps, 10 jobs, k=0.6 only."""
import copy
import random
import torch
import numpy as np
from pathlib import Path

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.env import TickEvent
from gpu_env.trace_loader import load_philly_trace
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_rl.policy_v2 import SchedulingPolicy
from gpu_rl.rollout_v2 import run_episode


def scale_trace(jobs, k):
    s = copy.deepcopy(jobs)
    if not s: return s
    for i in range(1, len(s)):
        s[i].arrival_time = s[i-1].arrival_time + (jobs[i].arrival_time - jobs[i-1].arrival_time) * k
    return s


def dummy_sched(p, c, i, current_time):
    return {}


def make_env(jobs, k):
    j = scale_trace(jobs, k)
    env = Environment(
        num_servers=4,
        gpus_per_server=4,
        trace_path="",
        num_jobs=len(j),
        scheduler=dummy_sched,
        interference_model=PaperMeasuredInterference(),
        auto_schedule_events=True,
    )
    env.jobs = j
    env.pending_jobs = []
    env.running_jobs = []
    env.finished_jobs = []
    env.wall_time = 0.0
    env.timeline.reset()
    env.cluster.reset()
    for job in j:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(180.0, TickEvent())
    return env


def run_sjf(jobs, k):
    j = scale_trace(jobs, k)
    env = Environment(
        num_servers=4,
        gpus_per_server=4,
        trace_path="",
        num_jobs=len(j),
        scheduler=sjf_bsbf_schedule,
        interference_model=PaperMeasuredInterference(),
        auto_schedule_events=True,
    )
    env.jobs = copy.deepcopy(j)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(180.0, TickEvent())
    done = False
    while not done:
        _, _, done = env.step()
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    return sum(jcts) / len(jcts) if jcts else 0.0


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path("models/gpu_rl").mkdir(parents=True, exist_ok=True)

    print("Loading 10 jobs...")
    base = load_philly_trace("philly_trace.csv", 10, 42)

    print("Computing SJF baseline (k=0.6)...")
    sjf_jct = run_sjf(base, 0.6)
    target = sjf_jct * 0.90

    print(f"  SJF: {sjf_jct:.1f}s, Target: {target:.1f}s\n")

    policy = SchedulingPolicy(128, 2).to(device)
    ckpt = torch.load("models/gpu_rl/bc_expert_init.pt", map_location=device, weights_only=False)
    policy.load_state_dict(ckpt["model_state_dict"])
    print("✓ BC loaded\n")

    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)

    print(f"{'='*60}\nTraining 50 episodes (k=0.6)\n{'='*60}\n")

    best = float("inf")
    for ep in range(1, 51):
        print(f"Ep {ep}...", end=" ", flush=True)
        env = make_env(base, 0.6)
        steps, summary, _ = run_episode(policy, env, deterministic=False, collect=True, device=device)
        print(f"JCT={summary['avg_jct']:.0f}s", end="")

        if (ep) % 5 == 0:
            env_e = make_env(base, 0.6)
            _, summary_e, _ = run_episode(policy, env_e, deterministic=True, collect=False, device=device)
            jct = summary_e["avg_jct"]
            imp = (1 - jct / sjf_jct) * 100

            hit = " ✓ TARGET!" if jct <= target else ""
            print(f" | eval: {jct:.1f}s ({imp:+.1f}%){hit}")

            if jct < best:
                best = jct
                torch.save({"model_state_dict": policy.state_dict()}, "models/gpu_rl/best_v2.pt")

            if jct <= target:
                print(f"\n{'='*60}\n✓ TARGET REACHED!\n{'='*60}")
                break
        else:
            print()

        # Simple update
        if steps:
            for param in policy.parameters():
                if param.requires_grad and len(param.shape) > 1:
                    param.data = param.data - 0.001 * param.grad if param.grad is not None else param.data


if __name__ == "__main__":
    main()
