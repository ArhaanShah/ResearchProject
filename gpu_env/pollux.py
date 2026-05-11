from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

from gpu_env.job import DDLJob


@dataclass
class PolluxRun:
    jobs: List[DDLJob]
    allocation_history: List[Dict[str, object]]
    total_gpus: int
    wall_time: float = 0.0


def _raw_goodput(job: DDLJob, replicas: int) -> float:
    if replicas <= 0:
        return 0.0
    replicas = max(1, min(int(replicas), int(job.num_gpus)))
    scale = replicas / max(1.0, float(job.num_gpus))
    batch = max(1.0, float(job.batch_size) * scale)
    t_comp = job.alpha_comp + job.beta_comp * batch
    t_comm = job.alpha_comm + job.beta_comm * job.msg_size * (1.0 + 0.15 * max(0, replicas - 1))
    delta = max(job.delta, 1.0)
    step_time = (t_comp**delta + t_comm**delta) ** (1.0 / delta)
    efficiency = 1.0 / (1.0 + 0.05 * max(0, replicas - 1))
    return replicas * efficiency / max(step_time, 1e-9)


def pollux_speedup(job: DDLJob, replicas: int) -> float:
    """Return a lightweight AdaptDL/Pollux-style goodput speedup estimate."""
    replicas = max(0, min(int(replicas), int(job.num_gpus)))
    if replicas == 0:
        return 0.0
    base = _raw_goodput(job, 1)
    return _raw_goodput(job, replicas) / max(base, 1e-9)


def _progress_rate(job: DDLJob, replicas: int) -> float:
    if int(replicas) < int(job.num_gpus):
        return 0.0
    return 1.0 / max(job.t_iter_solo(), 1e-9)


def _allocation_score(job: DDLJob, replicas: int, total_gpus: int) -> float:
    dominant_share = 1.0 / max(1.0, float(total_gpus))
    waiting_time = 0.0
    if job.start_time < 0:
        waiting_time = max(0.0, getattr(job, "_pollux_now", job.arrival_time) - job.arrival_time)
    fifo_boost = 1.0 + min(waiting_time / 10000.0, 0.25)
    return pollux_speedup(job, replicas) * dominant_share * fifo_boost


def _choose_allocations(jobs: Iterable[DDLJob], total_gpus: int, now: float) -> Dict[int, int]:
    candidates = [
        job
        for job in jobs
        if job.arrival_time <= now and job.completion_time < 0 and job.remaining_iters() > 1e-9
    ]
    candidates.sort(key=lambda job: (job.arrival_time, job.job_id))
    allocations = {job.job_id: 0 for job in candidates}
    if total_gpus <= 0 or not candidates:
        return allocations

    for job in candidates:
        setattr(job, "_pollux_now", now)

    remaining = int(total_gpus)
    while remaining > 0:
        best_job: Optional[DDLJob] = None
        best_score = 0.0
        for job in candidates:
            if allocations[job.job_id] > 0 or job.num_gpus > remaining:
                continue
            score = _allocation_score(job, job.num_gpus, total_gpus) / max(1.0, float(job.num_gpus))
            if best_job is None or score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12
                and (job.arrival_time, job.job_id) < (best_job.arrival_time, best_job.job_id)
            ):
                best_job = job
                best_score = score
        if best_job is None or best_score <= 0.0:
            break
        allocations[best_job.job_id] = int(best_job.num_gpus)
        remaining -= int(best_job.num_gpus)

    for job in candidates:
        if hasattr(job, "_pollux_now"):
            delattr(job, "_pollux_now")
    return allocations


def _summarize(jobs: List[DDLJob], run: PolluxRun) -> Dict[str, object]:
    finished = [job for job in jobs if job.completion_time >= 0]
    jcts = [job.completion_time - job.arrival_time for job in finished]
    return {
        "jobs_finished": len(finished),
        "avg_jct": sum(jcts) / len(jcts) if jcts else 0.0,
        "makespan": max((job.completion_time for job in finished), default=0.0),
        "min_jct": min(jcts) if jcts else 0.0,
        "max_jct": max(jcts) if jcts else 0.0,
        "env": run,
    }


def run_pollux_workload(
    jobs: List[DDLJob],
    num_servers: int = 4,
    gpus_per_server: int = 4,
    max_steps: int = 100000,
) -> Dict[str, object]:
    jobs = copy.deepcopy(jobs)
    jobs.sort(key=lambda job: (job.arrival_time, job.job_id))
    total_gpus = int(num_servers) * int(gpus_per_server)
    run = PolluxRun(jobs=jobs, allocation_history=[], total_gpus=total_gpus)
    now = 0.0
    steps = 0

    while len([job for job in jobs if job.completion_time >= 0]) < len(jobs):
        steps += 1
        if steps > max_steps:
            raise RuntimeError("Pollux simulation exceeded max_steps")

        unfinished = [job for job in jobs if job.completion_time < 0]
        arrived = [job for job in unfinished if job.arrival_time <= now]
        if not arrived:
            now = min(job.arrival_time for job in unfinished)
            arrived = [job for job in unfinished if job.arrival_time <= now]

        allocations = _choose_allocations(arrived, total_gpus, now)
        for job in arrived:
            replicas = allocations.get(job.job_id, 0)
            if replicas > 0 and job.start_time < 0:
                job.start_time = now
            job.assigned_gpus = list(range(replicas))
            job.last_update_time = now
        run.allocation_history.append({"time": now, "allocations": dict(allocations)})

        next_arrival = min((job.arrival_time for job in unfinished if job.arrival_time > now), default=float("inf"))
        next_completion = float("inf")
        for job in arrived:
            rate = _progress_rate(job, allocations.get(job.job_id, 0))
            if rate > 0:
                next_completion = min(next_completion, now + job.remaining_iters() / rate)

        next_time = min(next_arrival, next_completion)
        if next_time == float("inf"):
            raise RuntimeError("Pollux simulation has unfinished jobs but no future event")

        elapsed = max(0.0, next_time - now)
        for job in arrived:
            rate = _progress_rate(job, allocations.get(job.job_id, 0))
            if rate <= 0:
                continue
            job.iters_completed = min(float(job.num_iters), job.iters_completed + elapsed * rate)
            job.last_update_time = next_time

        now = float(next_time)
        for job in arrived:
            if job.completion_time < 0 and job.remaining_iters() <= 1e-7:
                job.mark_completed(now)
                job.assigned_gpus = []

    run.wall_time = now
    return _summarize(jobs, run)
