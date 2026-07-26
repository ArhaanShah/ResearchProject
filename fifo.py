from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional

from gpu_env import DDLJob, Environment, PaperMeasuredInterference, run_pollux_workload, schedule as sjf_bsbf_schedule
from gpu_env.sjf_bsbf import SoloDecision


MODEL_PARAMS = {
    "bert": (0.020, 0.0030, 0.010, 0.0009, 2.0),
    "cifar10": (0.012, 0.0014, 0.006, 0.0005, 2.0),
    "deepspeech2": (0.024, 0.0035, 0.012, 0.0011, 2.0),
    "imagenet": (0.018, 0.0024, 0.009, 0.0008, 2.0),
    "ncf": (0.010, 0.0011, 0.005, 0.0004, 2.0),
    "yolov3": (0.022, 0.0032, 0.011, 0.0010, 2.0),
}

MODEL_NAMES = list(MODEL_PARAMS.keys())
MESSAGE_SCALE = 0.2


def _make_job(
    job_id: int,
    arrival_time: float,
    num_gpus: int,
    num_iters: int,
    model_name: str,
    batch_size: int,
) -> DDLJob:
    alpha_comp, beta_comp, alpha_comm, beta_comm, delta = MODEL_PARAMS[model_name]
    msg_size = max(1.0, 64.0 * math.log2(max(2, num_gpus + 1)) * MESSAGE_SCALE)
    return DDLJob(
        job_id=job_id,
        arrival_time=arrival_time,
        num_gpus=num_gpus,
        batch_size=batch_size,
        num_iters=num_iters,
        alpha_comp=alpha_comp,
        beta_comp=beta_comp,
        alpha_comm=alpha_comm,
        beta_comm=beta_comm,
        delta=delta,
        msg_size=msg_size,
        model_name=model_name,
    )


def build_exact_workload(
    seed: int = 42,
    with_poisson_arrivals: bool = False,
    mean_arrival: float = 71.0,
    num_jobs: int = 30,
) -> List[DDLJob]:
    rng = random.Random(seed)
    jobs: List[DDLJob] = []
    arrival_time = 0.0

    for job_id in range(num_jobs):
        if job_id < 20:
            num_gpus = rng.choice([1, 2, 4, 8])
        else:
            num_gpus = rng.choice([12, 16])
        num_iters = rng.randint(100, 5000)
        model_name = rng.choice(MODEL_NAMES)
        batch_size = max(1, num_gpus)

        if with_poisson_arrivals:
            if job_id > 0:
                arrival_time += max(1.0, rng.expovariate(1.0 / mean_arrival))
        else:
            arrival_time = 0.0

        jobs.append(_make_job(job_id, arrival_time, num_gpus, num_iters, model_name, batch_size))

    return jobs


def fifo_schedule(pending_jobs: List[DDLJob], cluster, xi_lookup=None, current_time: float = 0.0):
    decisions = {}
    ordered = sorted(pending_jobs, key=lambda job: (job.arrival_time, job.job_id))
    if not ordered:
        return decisions

    job = ordered[0]
    free_gpus = cluster.free_gpus
    if len(free_gpus) >= job.num_gpus:
        chosen = sorted(free_gpus, key=lambda gpu: (gpu.node_id, gpu.gpu_id))[: job.num_gpus]
        decisions[job.job_id] = SoloDecision(
            gpu_ids=[gpu.gpu_id for gpu in chosen],
            batch_size=job.batch_size,
            start_time=current_time,
        )
    return decisions


def sjf_schedule_no_sharing(pending_jobs: List[DDLJob], cluster, xi_lookup=None, current_time: float = 0.0):
    decisions = {}
    ordered = sorted(pending_jobs, key=lambda job: (job.remaining_solo_time(), job.arrival_time, job.job_id))
    free_gpus = list(cluster.free_gpus)  # mutable virtual copy
    for job in ordered:
        if len(free_gpus) < job.num_gpus:
            continue
        chosen = sorted(free_gpus, key=lambda gpu: (gpu.node_id, gpu.gpu_id))[: job.num_gpus]
        decisions[job.job_id] = SoloDecision(
            gpu_ids=[gpu.gpu_id for gpu in chosen],
            batch_size=job.batch_size,
            start_time=current_time,
        )
        for gpu in chosen:
            free_gpus.remove(gpu)
    return decisions


def run_workload(
    jobs: List[DDLJob],
    scheduler,
    num_servers: int = 4,
    gpus_per_server: int = 4,
    tick_interval: float = None,
):
    env = Environment(
        num_servers=num_servers,
        gpus_per_server=gpus_per_server,
        scheduler=scheduler,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
        auto_schedule_events=True,
        tick_interval=tick_interval,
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


def run_fifo(seed: int = 42, with_poisson_arrivals: bool = False, mean_arrival: float = 71.0):
    jobs = build_exact_workload(seed=seed, with_poisson_arrivals=with_poisson_arrivals, mean_arrival=mean_arrival)
    return run_workload(jobs, fifo_schedule)


def run_sjf(seed: int = 42, with_poisson_arrivals: bool = False, mean_arrival: float = 71.0):
    jobs = build_exact_workload(seed=seed, with_poisson_arrivals=with_poisson_arrivals, mean_arrival=mean_arrival)
    return run_workload(jobs, sjf_schedule_no_sharing)


def run_sjf_bsbf(seed: int = 42, with_poisson_arrivals: bool = False, mean_arrival: float = 71.0):
    jobs = build_exact_workload(seed=seed, with_poisson_arrivals=with_poisson_arrivals, mean_arrival=mean_arrival)
    return run_workload(jobs, sjf_bsbf_schedule)


def run_pollux(
    seed: int = 42,
    num_jobs: int = 30,
    num_servers: int = 4,
    gpus_per_server: int = 4,
    with_poisson_arrivals: bool = False,
    mean_arrival: float = 71.0,
):
    jobs = build_exact_workload(
        seed=seed, with_poisson_arrivals=with_poisson_arrivals, mean_arrival=mean_arrival, num_jobs=num_jobs
    )
    return run_pollux_workload(jobs, num_servers=num_servers, gpus_per_server=gpus_per_server)
