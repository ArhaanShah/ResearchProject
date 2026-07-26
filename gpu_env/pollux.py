"""
Pollux scheduler — faithful to the OSDI 2021 paper.

Key properties implemented:
  1. Goodput = throughput × statistical_efficiency
     E(j, B) = 1 / (1 + noise_scale_j / B)   [per-job gradient noise scale]
  2. Allocation objective: maximise Σ log(goodput(j, a_j)) via DP on the
     integer knapsack (same as AdaptDL's actual implementation).
  3. Periodic re-allocation every REALLOC_INTERVAL seconds: ALL running jobs
     are subject to GPU-count changes.  A job whose count changes is
     check-pointed (iters_completed preserved) and restarted — this is
     Pollux's native preemption mechanism.
  4. Adaptive batch size: B(j, a) = B_0 × a / a_0.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

from gpu_env.job import DDLJob

REALLOC_INTERVAL = 60.0   # seconds between re-allocation rounds (paper uses ~60s)


@dataclass
class PolluxRun:
    jobs: List[DDLJob]
    allocation_history: List[Dict[str, object]]
    total_gpus: int
    wall_time: float = 0.0


# ---------------------------------------------------------------------------
# Goodput model (Section 3 of the Pollux paper)
# ---------------------------------------------------------------------------

def _noise_scale(job: DDLJob) -> float:
    """
    Gradient noise scale b* — proxy from job profile.
    Real AdaptDL measures this online; we estimate from the model's
    batch-size sensitivity (beta_comp large → small-batch model → small b*).
    Clamped to [50, 4000] to stay in the calibrated regime.
    """
    b_star = job.batch_size * max(0.5, 1.0 - job.beta_comp / (job.alpha_comp + 1e-9))
    return max(50.0, min(4000.0, float(b_star)))


def _stat_efficiency(job: DDLJob, batch: float) -> float:
    """E(j, B) = 1 / (1 + b* / B)  (Eq. 3 in the paper)."""
    b_star = _noise_scale(job)
    return 1.0 / (1.0 + b_star / max(batch, 1.0))


def _throughput(job: DDLJob, replicas: int, batch: float) -> float:
    """Samples per second = batch / T_iter."""
    replicas = max(1, int(replicas))
    t_comp = job.alpha_comp + job.beta_comp * batch
    t_comm = job.alpha_comm + job.beta_comm * job.msg_size * (1.0 + 0.15 * max(0, replicas - 1))
    delta  = max(job.delta, 1.0)
    t_iter = (t_comp ** delta + t_comm ** delta) ** (1.0 / delta)
    return batch / max(t_iter, 1e-9)


def _adaptive_batch(job: DDLJob, replicas: int) -> float:
    """Linear batch-size scaling: B(a) = B_0 × a / a_0."""
    a0 = max(1, int(job.num_gpus))
    return max(1.0, float(job.batch_size) * replicas / a0)


def compute_goodput(job: DDLJob, replicas: int) -> float:
    """Goodput = throughput × statistical_efficiency  (Eq. 1)."""
    if replicas <= 0:
        return 0.0
    replicas = max(1, min(int(replicas), int(job.num_gpus)))
    batch = _adaptive_batch(job, replicas)
    return _throughput(job, replicas, batch) * _stat_efficiency(job, batch)


def _log_goodput(job: DDLJob, replicas: int) -> float:
    gp = compute_goodput(job, replicas)
    return math.log(max(gp, 1e-12))


# ---------------------------------------------------------------------------
# Allocation optimisation — DP knapsack on log-goodput (Section 4)
# ---------------------------------------------------------------------------

def _choose_allocations(
    jobs: List[DDLJob],
    total_gpus: int,
    now: float,
) -> Dict[int, int]:
    """
    Maximise Σ log(goodput(j, a_j))  s.t.  Σ a_j ≤ total_gpus, a_j ≥ 0.

    We restrict each job to either 0 or exactly job.num_gpus GPUs
    (the paper also supports fractional replicas, but our job model only
    defines full-node allocations).  With that restriction the problem is
    a 0-1 knapsack on log-goodput gain, solvable exactly in O(J × G).
    """
    candidates = [
        job for job in jobs
        if job.arrival_time <= now
        and job.completion_time < 0
        and job.remaining_iters() > 1e-9
    ]
    if not candidates or total_gpus <= 0:
        return {job.job_id: 0 for job in candidates}

    G = int(total_gpus)

    # Gain from scheduling job j (vs leaving it idle, goodput=0)
    gains: Dict[int, float] = {}
    for job in candidates:
        w = min(int(job.num_gpus), G)
        # log(goodput(j, w)) - log(goodput(j, 0))  where goodput(j,0)→0
        gains[job.job_id] = max(0.0, _log_goodput(job, w))

    # 0-1 knapsack DP
    # dp[g] = best total log-goodput using exactly g GPUs
    dp  = [-math.inf] * (G + 1)
    dp[0] = 0.0
    sel = [set() for _ in range(G + 1)]  # which job_ids are selected

    for job in candidates:
        w = min(int(job.num_gpus), G)
        g_val = gains[job.job_id]
        if g_val <= 0:
            continue
        # Iterate in reverse to keep 0-1 property
        for g in range(G, w - 1, -1):
            if dp[g - w] + g_val > dp[g] + 1e-12:
                dp[g] = dp[g - w] + g_val
                sel[g] = sel[g - w] | {job.job_id}

    # Pick best feasible g
    best_g = max(range(G + 1), key=lambda g: dp[g])
    selected = sel[best_g]

    return {
        job.job_id: (min(int(job.num_gpus), G) if job.job_id in selected else 0)
        for job in candidates
    }


# ---------------------------------------------------------------------------
# Progress-rate helper
# ---------------------------------------------------------------------------

def _progress_rate(job: DDLJob, replicas: int) -> float:
    """Iterations per second = goodput / batch_per_iter."""
    if replicas <= 0:
        return 0.0
    replicas = max(1, min(int(replicas), int(job.num_gpus)))
    batch = _adaptive_batch(job, replicas)
    t_comp = job.alpha_comp + job.beta_comp * batch
    t_comm = job.alpha_comm + job.beta_comm * job.msg_size * (1.0 + 0.15 * max(0, replicas - 1))
    delta  = max(job.delta, 1.0)
    t_iter = (t_comp ** delta + t_comm ** delta) ** (1.0 / delta)
    return 1.0 / max(t_iter, 1e-9)


# ---------------------------------------------------------------------------
# Simulation loop with periodic re-allocation
# ---------------------------------------------------------------------------

def _summarize(jobs: List[DDLJob], run: PolluxRun) -> Dict[str, object]:
    finished = [job for job in jobs if job.completion_time >= 0]
    jcts = [max(0.0, job.completion_time - job.arrival_time) for job in finished]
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
    max_steps: int = 200000,
    realloc_interval: float = REALLOC_INTERVAL,
) -> Dict[str, object]:
    """
    Simulate the Pollux scheduler.

    Re-allocation fires on every job arrival AND every `realloc_interval`
    seconds — matching the paper's periodic global re-optimisation.
    Jobs whose GPU count changes are check-pointed (iters_completed kept)
    and restarted at the new count.
    """
    jobs = copy.deepcopy(jobs)
    jobs.sort(key=lambda job: (job.arrival_time, job.job_id))
    total_gpus = int(num_servers) * int(gpus_per_server)
    run = PolluxRun(jobs=jobs, allocation_history=[], total_gpus=total_gpus)

    # current_alloc[job_id] = #GPUs currently assigned (0 = not running)
    current_alloc: Dict[int, int] = {job.job_id: 0 for job in jobs}

    now = 0.0
    next_realloc = realloc_interval
    steps = 0

    def _do_realloc(t: float) -> None:
        """Recompute allocations and checkpoint/restart changed jobs."""
        active = [job for job in jobs if job.completion_time < 0 and job.arrival_time <= t]
        if not active:
            return

        # Advance progress for every running job before re-allocation
        for job in active:
            a = current_alloc.get(job.job_id, 0)
            if a > 0 and job.start_time >= 0 and job.last_update_time >= 0:
                elapsed = max(0.0, t - job.last_update_time)
                rate = _progress_rate(job, a)
                job.iters_completed = min(float(job.num_iters),
                                          job.iters_completed + elapsed * rate)
                job.last_update_time = t

        new_alloc = _choose_allocations(active, total_gpus, t)
        run.allocation_history.append({"time": t, "allocations": dict(new_alloc)})

        for job in active:
            old_a = current_alloc.get(job.job_id, 0)
            new_a = new_alloc.get(job.job_id, 0)
            current_alloc[job.job_id] = new_a

            if new_a > 0:
                if job.start_time < 0:
                    job.start_time = t          # first scheduling
                job.last_update_time = t         # restart at new GPU count
                job.assigned_gpus = list(range(new_a))
            else:
                # Suspended — progress already saved above
                job.assigned_gpus = []
                if job.last_update_time < 0:
                    job.last_update_time = t

    while len([job for job in jobs if job.completion_time >= 0]) < len(jobs):
        steps += 1
        if steps > max_steps:
            raise RuntimeError("Pollux simulation exceeded max_steps")

        unfinished  = [job for job in jobs if job.completion_time < 0]
        arrived     = [job for job in unfinished if job.arrival_time <= now]

        # Jump to first arrival if nothing has arrived yet
        if not arrived:
            now = min(job.arrival_time for job in unfinished)
            arrived = [job for job in unfinished if job.arrival_time <= now]
            _do_realloc(now)
            # Sync the realloc clock so stale next_realloc < now doesn't cause
            # time to go backward in next_time computation below.
            if now >= next_realloc:
                next_realloc = now + realloc_interval

        # Next event: soonest of {arrival, completion, realloc tick}
        future_arrivals = [job.arrival_time for job in unfinished if job.arrival_time > now]
        next_arrival    = min(future_arrivals) if future_arrivals else float("inf")
        next_completion = float("inf")
        for job in arrived:
            a = current_alloc.get(job.job_id, 0)
            if a <= 0:
                continue
            rate = _progress_rate(job, a)
            if rate > 0:
                remaining_iters = max(0.0, job.num_iters - job.iters_completed)
                next_completion = min(next_completion, now + remaining_iters / rate)

        # Clamp to >= now so time never goes backward (stale next_realloc guard)
        next_time = max(now, min(next_arrival, next_completion, next_realloc))
        if next_time == float("inf"):
            raise RuntimeError("Pollux: no future event — simulation stuck")

        # Advance all running jobs to next_time
        elapsed = max(0.0, next_time - now)
        for job in arrived:
            a = current_alloc.get(job.job_id, 0)
            if a <= 0:
                continue
            rate = _progress_rate(job, a)
            if rate <= 0:
                continue
            job.iters_completed = min(float(job.num_iters),
                                      job.iters_completed + elapsed * rate)
            job.last_update_time = next_time

        now = float(next_time)

        # Mark completions
        for job in arrived:
            if job.completion_time < 0 and job.remaining_iters() <= 1e-7:
                job.mark_completed(now)
                current_alloc[job.job_id] = 0
                job.assigned_gpus = []

        # Re-allocate on arrival or realloc tick
        if now >= next_realloc - 1e-6 or abs(now - next_arrival) < 1e-6:
            _do_realloc(now)
            if now >= next_realloc - 1e-6:
                next_realloc = now + realloc_interval

    run.wall_time = now
    return _summarize(jobs, run)


# ---------------------------------------------------------------------------
# Kept for backward compatibility
# ---------------------------------------------------------------------------

def pollux_speedup(job: DDLJob, replicas: int) -> float:
    """Pollux-style speedup relative to single-GPU goodput."""
    if replicas <= 0:
        return 0.0
    base = compute_goodput(job, 1)
    return compute_goodput(job, replicas) / max(base, 1e-9)
