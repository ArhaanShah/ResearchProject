"""Test: How long does one episode take with SJF scheduler?"""
import copy
import torch
from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.sjf_bsbf import schedule
from gpu_env.trace_loader import load_philly_trace
import time

def scale_trace(jobs, k):
    s = copy.deepcopy(jobs)
    if not s:
        return s
    for i in range(1, len(s)):
        s[i].arrival_time = s[i - 1].arrival_time + (jobs[i].arrival_time - jobs[i - 1].arrival_time) * k
    return s

print("Loading jobs...")
base_jobs = load_philly_trace("philly_trace.csv", 10, 42)

print(f"Running SJF episode with 10 jobs...")
jobs = scale_trace(base_jobs, 0.6)

start = time.time()
env = Environment(
    num_servers=4, gpus_per_server=4, scheduler=schedule,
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
jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
print(f"\nCompleted in {elapsed:.1f}s")
print(f"Finished {len(env.finished_jobs)} jobs")
if jcts:
    print(f"Avg JCT: {sum(jcts) / len(jcts):.0f}s")
