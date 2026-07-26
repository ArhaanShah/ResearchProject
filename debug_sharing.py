"""Debug: Check if policy is using sharing decisions."""
import torch
from gpu_env.trace_loader import load_philly_trace
from train_v2_rl import PolicyScheduler, run_episode

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading jobs...")
base_jobs = load_philly_trace("philly_trace.csv", 20, 42)

print("Creating policy...")
from gpu_rl.policy_v2 import SchedulingPolicy
policy = SchedulingPolicy(128, 2).to(device)
ckpt = torch.load("models/gpu_rl/bc_expert_init.pt", map_location=device, weights_only=False)
policy.load_state_dict(ckpt["model_state_dict"], strict=False)
policy.wait_value.data = torch.tensor(-5.0, device=device)

print("Running one episode with sharing enabled...")
from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.sjf_bsbf import SoloDecision, ShareDecision

scheduler = PolicyScheduler(policy, device)
jobs = base_jobs[:20]
env = Environment(
    num_servers=4, gpus_per_server=4, scheduler=scheduler,
    interference_model=PaperMeasuredInterference(),
    num_jobs=len(jobs), auto_schedule_events=True,
)
env.jobs = jobs
for job in jobs:
    env.timeline.push(job.arrival_time, ("arrival", job.job_id))

done = False
solo_count = 0
share_count = 0
wait_count = 0

while not done:
    _, _, done = env.step()

# Count decisions in env decision history
# (We need to check the actual env.step decisions, not what we returned)
# For now, let's just check scheduler behavior
print(f"\nEpisode completed:")
print(f"  JCT: {[j.completion_time - j.arrival_time for j in env.finished_jobs][:3]}...")
print(f"  Finished: {len(env.finished_jobs)} jobs")

# Estimate sharing via running partner analysis
running_with_partner = sum(1 for j in env.finished_jobs if j.sharing_partner is not None)
print(f"  Jobs with sharing partner: {running_with_partner}")

print("\n✓ Debug complete")
