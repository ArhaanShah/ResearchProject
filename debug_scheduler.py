"""Debug: Check if policy_scheduler is being called and what it returns."""
import copy
import torch
from pathlib import Path

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.sjf_bsbf import SoloDecision
from gpu_env.trace_loader import load_philly_trace
from gpu_rl.policy_v2 import SchedulingPolicy


class DebugScheduler:
    def __init__(self, policy, device):
        self.policy = policy
        self.device = device
        self.call_count = 0
        self.placement_count = 0

    def __call__(self, pending, cluster, interference, current_time):
        self.call_count += 1
        
        if not pending:
            if self.call_count <= 5:
                print(f"  [Call {self.call_count}] No pending jobs")
            return {}

        if self.call_count <= 5:
            print(f"  [Call {self.call_count}] {len(pending)} pending, {len(cluster.free_gpus)} free GPUs")

        decisions = {}
        total_gpus = len(cluster.gpus)

        with torch.no_grad():
            action_type, pending_idx, _, _, _ = self.policy.select_action(
                pending, [], current_time, total_gpus, deterministic=False
            )

        if self.call_count <= 5:
            print(f"         Action: {action_type}, job_idx: {pending_idx}")

        # Execute placement
        if action_type == "place" and pending_idx is not None and pending_idx < len(pending):
            job = pending[pending_idx]
            free = cluster.free_gpus
            
            if self.call_count <= 5:
                print(f"         Job needs {job.num_gpus}, have {len(free)} free")
            
            if len(free) >= job.num_gpus:
                chosen = sorted(free, key=lambda g: (g.node_id, g.gpu_id))[:job.num_gpus]
                decisions[job.job_id] = SoloDecision(
                    gpu_ids=[g.gpu_id for g in chosen],
                    batch_size=job.batch_size,
                    start_time=current_time,
                )
                self.placement_count += 1
                if self.call_count <= 5:
                    print(f"         >> PLACED job {job.job_id}")

        return decisions


def scale_trace(jobs, k):
    s = copy.deepcopy(jobs)
    if not s:
        return s
    for i in range(1, len(s)):
        s[i].arrival_time = s[i - 1].arrival_time + (jobs[i].arrival_time - jobs[i - 1].arrival_time) * k
    return s


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Loading jobs...")
base_jobs = load_philly_trace("philly_trace.csv", 10, 42)
print(f"✓ Loaded {len(base_jobs)} jobs\n")

print("Creating policy...")
policy = SchedulingPolicy(128, 2).to(device)
ckpt = torch.load("models/gpu_rl/bc_expert_init.pt", map_location=device, weights_only=False)
policy.load_state_dict(ckpt["model_state_dict"])
print("✓ BC warm-start loaded\n")

print("Running debug episode...")
scheduler = DebugScheduler(policy, device)
jobs = scale_trace(base_jobs, 0.6)

env = Environment(
    num_servers=4,
    gpus_per_server=4,
    scheduler=scheduler,
    interference_model=PaperMeasuredInterference(),
    num_jobs=len(jobs),
    auto_schedule_events=True,
)
env.jobs = jobs

done = False
step_count = 0
while not done and step_count < 100:
    _, _, done = env.step()
    step_count += 1

print(f"\nAfter {step_count} steps:")
print(f"  Scheduler called: {scheduler.call_count} times")
print(f"  Jobs placed: {scheduler.placement_count}")
print(f"  Finished jobs: {len(env.finished_jobs)}")
if env.finished_jobs:
    for j in env.finished_jobs:
        print(f"    - {j.job_id}: JCT={j.completion_time - j.arrival_time:.0f}s")
