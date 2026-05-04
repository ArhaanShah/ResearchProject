"""Debug script to trace FIFO vs SJF scheduling decisions (fixed version)."""
from fifo import build_exact_workload, fifo_schedule, sjf_schedule_no_sharing
from gpu_env import Environment, PaperMeasuredInterference

seed = 14

print("=== FIFO71 Trace ===")
jobs_fifo = build_exact_workload(seed=seed, with_poisson_arrivals=True, mean_arrival=71.0)
env_fifo = Environment(
    num_servers=4,
    gpus_per_server=4,
    scheduler=fifo_schedule,
    interference_model=PaperMeasuredInterference(),
    num_jobs=len(jobs_fifo),
)
env_fifo.jobs = jobs_fifo
env_fifo.pending_jobs = []
env_fifo.running_jobs = []
env_fifo.finished_jobs = []
env_fifo.wall_time = 0.0
env_fifo.max_time = float("inf")
env_fifo.timeline.reset()
env_fifo.cluster.reset()

for job in jobs_fifo:
    env_fifo.timeline.push(job.arrival_time, ("arrival", job.job_id))

event_count = 0
while event_count < 100 and len(env_fifo.finished_jobs) < 30:
    _, _, done = env_fifo.step()
    event_count += 1
    if done:
        break

fifo_result = {
    "avg_jct": sum(j.completion_time - j.arrival_time for j in env_fifo.finished_jobs) / len(env_fifo.finished_jobs) if env_fifo.finished_jobs else 0,
    "makespan": max(j.completion_time for j in env_fifo.finished_jobs) if env_fifo.finished_jobs else 0,
}
print(f"FIFO71: jobs={len(env_fifo.finished_jobs)}, avg_jct={fifo_result['avg_jct']:.4f}, makespan={fifo_result['makespan']:.4f}\n")

print("=== SJF71 Trace ===")
jobs_sjf = build_exact_workload(seed=seed, with_poisson_arrivals=True, mean_arrival=71.0)
env_sjf = Environment(
    num_servers=4,
    gpus_per_server=4,
    scheduler=sjf_schedule_no_sharing,
    interference_model=PaperMeasuredInterference(),
    num_jobs=len(jobs_sjf),
)
env_sjf.jobs = jobs_sjf
env_sjf.pending_jobs = []
env_sjf.running_jobs = []
env_sjf.finished_jobs = []
env_sjf.wall_time = 0.0
env_sjf.max_time = float("inf")
env_sjf.timeline.reset()
env_sjf.cluster.reset()

for job in jobs_sjf:
    env_sjf.timeline.push(job.arrival_time, ("arrival", job.job_id))

event_count = 0
while event_count < 100 and len(env_sjf.finished_jobs) < 30:
    _, _, done = env_sjf.step()
    event_count += 1
    if done:
        break

sjf_result = {
    "avg_jct": sum(j.completion_time - j.arrival_time for j in env_sjf.finished_jobs) / len(env_sjf.finished_jobs) if env_sjf.finished_jobs else 0,
    "makespan": max(j.completion_time for j in env_sjf.finished_jobs) if env_sjf.finished_jobs else 0,
}
print(f"SJF71: jobs={len(env_sjf.finished_jobs)}, avg_jct={sjf_result['avg_jct']:.4f}, makespan={sjf_result['makespan']:.4f}\n")

print(f"Difference: FIFO avg_jct={fifo_result['avg_jct']:.4f} vs SJF avg_jct={sjf_result['avg_jct']:.4f}")
print(f"Difference: FIFO makespan={fifo_result['makespan']:.4f} vs SJF makespan={sjf_result['makespan']:.4f}")
