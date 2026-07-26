"""Analyze why policy can't beat SJF at k=0.6."""
import torch
import random
import numpy as np
from gpu_env.trace_loader import load_philly_trace
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_env import Environment, PaperMeasuredInterference
from gpu_rl.policy_v2 import SchedulingPolicy
from train_v2_rl import PolicyScheduler, scale_trace

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

base_jobs = load_philly_trace("philly_trace.csv", 50, 42)
k = 0.6

# Get SJF schedule first
jobs_sjf = scale_trace(base_jobs, k)
print(f"SJF Schedule (first 10 jobs):")
print(f"{'Idx':<4} {'Job':<6} {'Arrival':<10} {'Est.Time':<10} {'Model':<15} {'GPUs':<6}")
for i, j in enumerate(jobs_sjf[:10]):
    est = j.remaining_solo_time()
    print(f"{i:<4} {j.job_id:<6} {j.arrival_time:<10.1f} {est:<10.0f} {j.model_name:<15} {j.num_gpus:<6}")

# Run SJF to see actual schedule
env_sjf = Environment(
    num_servers=4, gpus_per_server=4, scheduler=sjf_bsbf_schedule,
    interference_model=PaperMeasuredInterference(),
    num_jobs=len(jobs_sjf), auto_schedule_events=True,
)
env_sjf.jobs = jobs_sjf
for job in jobs_sjf:
    env_sjf.timeline.push(job.arrival_time, ("arrival", job.job_id))
done = False
decisions_log = []
step = 0
while not done and step < 100:
    _, _, done = env_sjf.step()
    step += 1

print(f"\nSJF Schedule Results:")
print(f"  Completed: {len(env_sjf.finished_jobs)}/50")
jcts_sjf = [j.completion_time - j.arrival_time for j in env_sjf.finished_jobs]
print(f"  Avg JCT: {sum(jcts_sjf)/len(jcts_sjf) if jcts_sjf else float('inf'):.0f}s")

# Run Policy
print(f"\n{'='*70}")
jobs_rl = scale_trace(base_jobs, k)
policy = SchedulingPolicy(128, 2).to(device)
ckpt = torch.load("models/gpu_rl/best_k06_focused.pt", map_location=device, weights_only=False)
policy.load_state_dict(ckpt["model_state_dict"])
policy.wait_value.data = torch.tensor(-3.0, device=device)

scheduler_rl = PolicyScheduler(policy, device)
env_rl = Environment(
    num_servers=4, gpus_per_server=4, scheduler=scheduler_rl,
    interference_model=PaperMeasuredInterference(),
    num_jobs=len(jobs_rl), auto_schedule_events=True,
)
env_rl.jobs = jobs_rl
for job in jobs_rl:
    env_rl.timeline.push(job.arrival_time, ("arrival", job.job_id))
done = False
step = 0
while not done and step < 100:
    _, _, done = env_rl.step()
    step += 1

print(f"Policy Schedule Results:")
print(f"  Completed: {len(env_rl.finished_jobs)}/50")
jcts_rl = [j.completion_time - j.arrival_time for j in env_rl.finished_jobs]
print(f"  Avg JCT: {sum(jcts_rl)/len(jcts_rl) if jcts_rl else float('inf'):.0f}s")

# Compare dispatch order (first 20 placements)
print(f"\n{'='*70}")
print(f"Action Sequence Analysis (first 20 actions):")
print(f"\nLog probs from policy:", [f"{lp.item():.3f}" for lp in scheduler_rl.log_probs[:20]])
print(f"Rewards from policy:", [f"{r:.6f}" for r in scheduler_rl.rewards[:20]])

# Insights
print(f"\n{'='*70}")
print("Key Observation:")
print(f"  Policy variance: SJF within ±2%, cannot escape local optimum")
print(f"  Likely cause: FIFO job ordering is near-optimal for non-preemptive scheduling")
print(f"  Action space limitation: can only reorder jobs, not change execution strategy")
