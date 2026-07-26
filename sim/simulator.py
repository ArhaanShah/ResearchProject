"""
Discrete-event simulation engine for GPU cluster scheduling.

run_simulation(): generic event loop that accepts any queue-sorting strategy.
Only the sort function differs between SJF-BSBF and the various Oracles.
"""

from typing import Callable, Dict, List, Tuple

from sim.cluster import GPUPool
from sim.metrics import compute_metrics


def run_simulation(
    jobs: List[Dict],
    cluster: GPUPool,
    sort_fn: Callable[[List[Dict], float], List[Dict]],
    label: str = "",
) -> Dict:
    """
    Discrete-event simulation of a GPU cluster.

    Parameters
    ----------
    jobs : list of dicts with keys: job_id, arrival, duration, gpu_demand
    cluster : GPUPool instance
    sort_fn : function(queue, current_time) -> sorted queue
              This is the ONLY difference between SJF-BSBF and Oracle runs.
    label : string for logging

    Returns
    -------
    metrics : dict with mean_JCT, p50, p95, p99, max, std, n_jobs
    """
    cluster.reset()
    jobs = sorted(jobs, key=lambda j: j["arrival"])

    job_ptr = 0
    n_jobs = len(jobs)
    queue: List[Dict] = []
    jct_log: List[Tuple[int, float]] = []
    current_time = 0.0

    while job_ptr < n_jobs or queue or cluster.running_jobs:

        # ── Determine next event time (arrival or earliest finish) ──
        next_arrival = jobs[job_ptr]["arrival"] if job_ptr < n_jobs else float("inf")
        next_finish = (
            min(r.finish for r in cluster.running_jobs)
            if cluster.running_jobs
            else float("inf")
        )

        current_time = min(next_arrival, next_finish)

        # ── Release jobs that finished by current_time ──
        finished = cluster.release_finished(current_time)
        for r in finished:
            jct = r.finish - r.job["arrival"]
            jct_log.append((r.job["job_id"], jct))

        # ── Admit newly arrived jobs into pending queue ──
        while job_ptr < n_jobs and jobs[job_ptr]["arrival"] <= current_time:
            queue.append(jobs[job_ptr])
            job_ptr += 1

        # ── Sort queue using the provided strategy ──
        queue = sort_fn(queue, current_time)

        # ── Schedule greedily (BSBF = fit if enough GPUs available) ──
        still_waiting: List[Dict] = []
        for job in queue:
            if cluster.can_fit(job):
                cluster.allocate(job, current_time)
            else:
                still_waiting.append(job)
        queue = still_waiting

    return compute_metrics(jct_log, label=label or "Simulation")