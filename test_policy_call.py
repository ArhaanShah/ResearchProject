"""Test: Call policy.select_action() but return empty dict."""
import copy
import time
import torch
from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.trace_loader import load_philly_trace
from gpu_rl.policy_v2 import SchedulingPolicy

def scale_trace(jobs, k):
    s = copy.deepcopy(jobs)
    if not s:
        return s
    for i in range(1, len(s)):
        s[i].arrival_time = s[i - 1].arrival_time + (jobs[i].arrival_time - jobs[i - 1].arrival_time) * k
    return s

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def make_policy_sched(policy):
    def sched(pending, cluster, interference, current_time):
        if not pending:
            return {}
        total_gpus = len(cluster.gpus)
        with torch.no_grad():
            action_type, pending_idx, _, _, _ = policy.select_action(
                pending, [], current_time, total_gpus, deterministic=False
            )
        return {}
    return sched

print("Loading...")
base_jobs = load_philly_trace("philly_trace.csv", 10, 42)
policy = SchedulingPolicy(128, 2).to(device)
ckpt = torch.load("models/gpu_rl/bc_expert_init.pt", map_location=device, weights_only=False)
policy.load_state_dict(ckpt["model_state_dict"])

print("Testing policy call overhead...")
jobs = scale_trace(base_jobs, 0.6)

start = time.time()
env = Environment(
    num_servers=4, gpus_per_server=4, scheduler=make_policy_sched(policy),
    interference_model=PaperMeasuredInterference(),
    num_jobs=len(jobs), auto_schedule_events=True,
)
env.jobs = jobs
for job in jobs:
    env.timeline.push(job.arrival_time, ("arrival", job.job_id))

done = False
while not done:
    _, _, done = env.step()

elapsed = time.time() - start
print(f"Completed in {elapsed:.2f}s (0 placements)")
print(f"Finished {len(env.finished_jobs)} jobs")
