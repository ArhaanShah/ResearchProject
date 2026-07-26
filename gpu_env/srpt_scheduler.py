"""
SRPT scheduler for DDLJob environment.

Used as (a) the oracle expert for BC warmup, and
        (b) the upper-bound baseline during evaluation.

SRPT gate: only preempt when shortest pending job's remaining time
< 50% of longest running job's remaining time (unambiguous SRPT win).
Falls back to SJF-BSBF placement after preemption decisions.
"""
from __future__ import annotations

from typing import Dict, List

from gpu_env.cluster import GPUCluster
from gpu_env.job import DDLJob
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule, PreemptDecision

_MAX_PREEMPTS = 2          # per job
_SRPT_RATIO   = 0.50       # preempt only when pending / running < this


def _running_from_cluster(cluster: GPUCluster) -> List[DDLJob]:
    """Extract all currently-running jobs from GPU occupancy."""
    seen: set = set()
    running: List[DDLJob] = []
    for gpu in cluster.gpus:
        if gpu.job1 is not None and gpu.job1.job_id not in seen:
            if gpu.job1.completion_time < 0:
                running.append(gpu.job1)
                seen.add(gpu.job1.job_id)
    return running


def srpt_schedule(
    pending_jobs: List[DDLJob],
    cluster: GPUCluster,
    xi_lookup,
    current_time: float = 0.0,
) -> Dict[int, object]:
    """
    SRPT + SJF-BSBF fall-through scheduler.

    1. If a pending job's remaining time < SRPT_RATIO × any running job's
       remaining time AND the running job has not hit the preempt cap,
       issue a PreemptDecision for the longest-remaining running job that
       satisfies the gate.
    2. Otherwise, delegate to SJF-BSBF for non-preemptive placement.
    """
    decisions: Dict[int, object] = {}
    if not pending_jobs:
        return decisions

    running = _running_from_cluster(cluster)
    if not running:
        return sjf_bsbf_schedule(pending_jobs, cluster, xi_lookup, current_time)

    shortest = min(pending_jobs, key=lambda j: j.remaining_solo_time())
    short_remain = shortest.remaining_solo_time()
    free_count = len(cluster.free_gpus)

    # Find the best preemption victim: longest-remaining running job
    # that would free enough GPUs for the shortest pending job.
    best_victim = None
    best_remain = 0.0
    for r in running:
        if r.preempt_count >= _MAX_PREEMPTS:
            continue
        if short_remain >= _SRPT_RATIO * r.remaining_solo_time():
            continue
        if free_count + r.num_gpus < shortest.num_gpus:
            continue
        if r.remaining_solo_time() > best_remain:
            best_remain = r.remaining_solo_time()
            best_victim = r

    if best_victim is not None:
        decisions[best_victim.job_id] = PreemptDecision(job_id=best_victim.job_id)
        return decisions

    return sjf_bsbf_schedule(pending_jobs, cluster, xi_lookup, current_time)
