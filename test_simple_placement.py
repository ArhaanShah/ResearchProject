"""Test: Simple scheduler that places first pending job."""
import copy
import time
from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.sjf_bsbf import SoloDecision
from gpu_env.trace_loader import load_philly_trace

def scale_trace(jobs, k):
    s = copy.deepcopy(jobs)
    if not s:
        return s
    for i in range(1, len(s)):
        s[i].arrival_time = s[i - 1].arrival_time + (jobs[i].arrival_time - jobs[i - 1].arrival_time) * k
    return s

def simple_sched(pending, cluster, interference, current_time):
    """Place first pending job if space."""
    if not pending:
        return {}
    job = pending[0]
    free = cluster.free_gpus
    if len(free) >= job.num_gpus:
        chosen = sorted(free, key=lambda g: (g.node_id, g.gpu_id))[:job.num_gpus]
        return {
            job.job_id: SoloDecision(
                gpu_ids=[g.gpu_id for g in chosen],
                batch_size=job.batch_size,
                start_time=current_time,
            )
        }
    return {}

print("Loading jobs...")
base_jobs = load_philly_trace("philly_trace.csv", 10, 42)

print(f"Running simple placement scheduler...")
jobs = scale_trace(base_jobs, 0.6)

start = time.time()
env = Environment(
    num_servers=4, gpus_per_server=4, scheduler=simple_sched,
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
print(f"Completed in {elapsed:.2f}s")
print(f"Finished {len(env.finished_jobs)} jobs")
if env.finished_jobs:
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    print(f"Avg JCT: {sum(jcts) / len(jcts):.0f}s")
