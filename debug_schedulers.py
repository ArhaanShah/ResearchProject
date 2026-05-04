"""Debug script to trace FIFO vs SJF scheduling decisions."""
from fifo import build_exact_workload, fifo_schedule, sjf_schedule_no_sharing
from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.cluster import GPUCluster

seed = 14
jobs = build_exact_workload(seed=seed, with_poisson_arrivals=True, mean_arrival=71.0)

print("=== FIFO71 Trace ===")
env_fifo = Environment(
    num_servers=4,
    gpus_per_server=4,
    scheduler=fifo_schedule,
    interference_model=PaperMeasuredInterference(),
    num_jobs=len(jobs),
)
env_fifo.jobs = jobs
env_fifo.pending_jobs = []
env_fifo.running_jobs = []
env_fifo.finished_jobs = []
env_fifo.wall_time = 0.0
env_fifo.max_time = float("inf")
env_fifo.timeline.reset()
env_fifo.cluster.reset()

for job in jobs:
    env_fifo.timeline.push(job.arrival_time, ("arrival", job.job_id))

step_count = 0
while step_count < 50 and not all(j.completion_time >= 0 for j in env_fifo.jobs):
    prev_pending = [j.job_id for j in env_fifo.pending_jobs]
    _, _, done = env_fifo.step()
    next_pending = [j.job_id for j in env_fifo.pending_jobs]
    running_ids = [j.job_id for j in env_fifo.running_jobs]
    finished_ids = [j.job_id for j in env_fifo.finished_jobs]
    if prev_pending != next_pending or len(env_fifo.running_jobs) > 0:
        print(f"Step {step_count}: pending={prev_pending}->{next_pending}, running={running_ids}, finished={finished_ids}, time={env_fifo.wall_time:.2f}")
    step_count += 1
    if done:
        break

fifo_result = {
    "avg_jct": sum(j.completion_time - j.arrival_time for j in env_fifo.finished_jobs) / len(env_fifo.finished_jobs),
    "makespan": max(j.completion_time for j in env_fifo.finished_jobs),
}
print(f"FIFO71 result: avg_jct={fifo_result['avg_jct']:.4f}, makespan={fifo_result['makespan']:.4f}\n")

print("=== SJF71 Trace ===")
env_sjf = Environment(
    num_servers=4,
    gpus_per_server=4,
    scheduler=sjf_schedule_no_sharing,
    interference_model=PaperMeasuredInterference(),
    num_jobs=len(jobs),
)
env_sjf.jobs = jobs
env_sjf.pending_jobs = []
env_sjf.running_jobs = []
env_sjf.finished_jobs = []
env_sjf.wall_time = 0.0
env_sjf.max_time = float("inf")
env_sjf.timeline.reset()
env_sjf.cluster.reset()

for job in jobs:
    env_sjf.timeline.push(job.arrival_time, ("arrival", job.job_id))

step_count = 0
while step_count < 50 and not all(j.completion_time >= 0 for j in env_sjf.jobs):
    prev_pending = [j.job_id for j in env_sjf.pending_jobs]
    _, _, done = env_sjf.step()
    next_pending = [j.job_id for j in env_sjf.pending_jobs]
    running_ids = [j.job_id for j in env_sjf.running_jobs]
    finished_ids = [j.job_id for j in env_sjf.finished_jobs]
    if prev_pending != next_pending or len(env_sjf.running_jobs) > 0:
        print(f"Step {step_count}: pending={prev_pending}->{next_pending}, running={running_ids}, finished={finished_ids}, time={env_sjf.wall_time:.2f}")
    step_count += 1
    if done:
        break

sjf_result = {
    "avg_jct": sum(j.completion_time - j.arrival_time for j in env_sjf.finished_jobs) / len(env_sjf.finished_jobs),
    "makespan": max(j.completion_time for j in env_sjf.finished_jobs),
}
print(f"SJF71 result: avg_jct={sjf_result['avg_jct']:.4f}, makespan={sjf_result['makespan']:.4f}\n")

print(f"Difference: FIFO avg_jct={fifo_result['avg_jct']:.4f} vs SJF avg_jct={sjf_result['avg_jct']:.4f}")
print(f"Difference: FIFO makespan={fifo_result['makespan']:.4f} vs SJF makespan={sjf_result['makespan']:.4f}")
