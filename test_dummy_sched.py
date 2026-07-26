"""Test: Dummy scheduler that returns nothing."""
import copy
import time
from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.trace_loader import load_philly_trace

def scale_trace(jobs, k):
    s = copy.deepcopy(jobs)
    if not s:
        return s
    for i in range(1, len(s)):
        s[i].arrival_time = s[i - 1].arrival_time + (jobs[i].arrival_time - jobs[i - 1].arrival_time) * k
    return s

def dummy_sched(pending, cluster, interference, current_time):
    return {}

print("Loading jobs...")
base_jobs = load_philly_trace("philly_trace.csv", 10, 42)

print(f"Running dummy scheduler episode...")
jobs = scale_trace(base_jobs, 0.6)

start = time.time()
env = Environment(
    num_servers=4, gpus_per_server=4, scheduler=dummy_sched,
    interference_model=PaperMeasuredInterference(),
    num_jobs=len(jobs), auto_schedule_events=True,
)
env.jobs = jobs
for job in jobs:
    env.timeline.push(job.arrival_time, ("arrival", job.job_id))

done = False
step_count = 0
while not done and step_count < 1000:
    _, _, done = env.step()
    step_count += 1

elapsed = time.time() - start
print(f"Completed in {elapsed:.2f}s ({step_count} steps)")
print(f"Finished {len(env.finished_jobs)} jobs")
