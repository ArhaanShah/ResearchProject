from typing import List, Dict
from gpu_env import DDLJob, Environment
from gpu_env.sjf_bsbf import SoloDecision, PreemptDecision
from fifo import build_exact_workload

def get_attained_service(job: DDLJob) -> float:
    # A = GPUs * elapsed_time
    # elapsed_time can be tricky if it was shared/paused,
    # a good proxy is the number of completed iterations * time per iteration (solo)
    return job.iters_completed * job.t_iter_solo() * job.num_gpus

def tiresias_schedule(pending_jobs: List[DDLJob], cluster, interference_model=None, current_time: float = 0.0):
    decisions = {}
    
    # Get running jobs from cluster
    running_jobs = []
    for gpu in cluster.gpus:
        if gpu.job1 is not None and gpu.job1 not in running_jobs:
            running_jobs.append(gpu.job1)
        if gpu.job2 is not None and gpu.job2 not in running_jobs:
            running_jobs.append(gpu.job2)
            
    all_jobs = pending_jobs + running_jobs
    
    # Sort all jobs by attained service A
    all_jobs.sort(key=lambda j: (get_attained_service(j), j.arrival_time, j.job_id))
    
    # Greedily allocate GPUs to jobs in order of priority
    target_running = set()
    free_gpus_count = len(cluster.gpus)
    
    for job in all_jobs:
        if free_gpus_count >= job.num_gpus:
            target_running.add(job.job_id)
            free_gpus_count -= job.num_gpus
            
    # Preempt jobs that are running but shouldn't be
    for job in running_jobs:
        if job.job_id not in target_running:
            decisions[job.job_id] = PreemptDecision(job_id=job.job_id)
            
    # We let _apply_scheduler handle preemption first.
    # The next time _apply_scheduler loops, those GPUs will be free and we can schedule pending jobs.
    
    available_gpus = list(cluster.free_gpus)
    for job in pending_jobs:
        if job.job_id in target_running:
            if len(available_gpus) >= job.num_gpus:
                chosen = sorted(available_gpus, key=lambda gpu: (gpu.node_id, gpu.gpu_id))[: job.num_gpus]
                decisions[job.job_id] = SoloDecision(
                    gpu_ids=[gpu.gpu_id for gpu in chosen],
                    batch_size=job.batch_size,
                    start_time=current_time,
                )
                for gpu in chosen:
                    available_gpus.remove(gpu)

    return decisions

def run_tiresias(seed: int = 42, with_poisson_arrivals: bool = False, mean_arrival: float = 71.0):
    jobs = build_exact_workload(seed=seed, with_poisson_arrivals=with_poisson_arrivals, mean_arrival=mean_arrival)
    
    env = Environment(
        num_servers=4,
        gpus_per_server=4,
        scheduler=tiresias_schedule,
        num_jobs=len(jobs),
        tick_interval=10.0,
    )
    env.jobs = jobs
    env.pending_jobs = []
    env.running_jobs = []
    env.finished_jobs = []
    env.wall_time = 0.0
    env.max_time = float("inf")
    env.timeline.reset()
    env.cluster.reset()

    for job in jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(env.wall_time + 10.0, __import__('gpu_env.env', fromlist=['TickEvent']).TickEvent())

    while True:
        _, _, done = env.step()
        if done:
            break

    jcts = [job.completion_time - job.arrival_time for job in env.finished_jobs]
    return {
        "jobs_finished": len(env.finished_jobs),
        "avg_jct": sum(jcts) / len(jcts) if jcts else 0.0,
        "makespan": max(job.completion_time for job in env.finished_jobs) if env.finished_jobs else 0.0,
        "min_jct": min(jcts) if jcts else 0.0,
        "max_jct": max(jcts) if jcts else 0.0,
        "env": env,
    }

if __name__ == "__main__":
    results = run_tiresias(seed=42)
    print(f"Tiresias Avg JCT: {results['avg_jct']:.2f}, Makespan: {results['makespan']:.2f}")
