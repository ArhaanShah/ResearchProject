"""Test: Force placements by overriding wait_value after loading."""
import copy
import time
import torch
from pathlib import Path

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.sjf_bsbf import SoloDecision
from gpu_env.trace_loader import load_philly_trace
from gpu_rl.policy_v2 import SchedulingPolicy

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    done = False
    while not done:
        _, _, done = env.step()
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    return sum(jcts) / len(jcts) if jcts else float("inf")

print("Loading...")
base_jobs = load_philly_trace("philly_trace.csv", 10, 42)
policy = SchedulingPolicy(128, 2).to(device)
ckpt = torch.load("models/gpu_rl/bc_expert_init.pt", map_location=device, weights_only=False)
policy.load_state_dict(ckpt["model_state_dict"])

# OVERRIDE wait_value to force placements
policy.wait_value.data = torch.tensor(-10.0, device=device)

print("Testing with forced placements...\n")
for ep in range(1, 4):
    print(f"Episode {ep}...", end=" ", flush=True)
    start = time.time()
    jct = run_episode(policy, base_jobs, 0.6, device)
    elapsed = time.time() - start
    if jct == float("inf"):
        print(f"ERROR: No jobs ({elapsed:.1f}s)")
    else:
        print(f"JCT={jct:.0f}s ({elapsed:.1f}s)")

print("\n✓ Done")
