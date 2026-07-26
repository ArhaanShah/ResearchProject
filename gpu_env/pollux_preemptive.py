"""
Pollux-preemptive scheduler.

Combines:
  - Pollux goodput-efficiency allocation scoring for job ranking / placement.
  - SRPT preemption gate identical to srpt_scheduler.py.

Designed to be passed as scheduler= to Environment and compared against
the preemptive RL policy on the same contended workloads.

Interface: pollux_preempt_schedule(pending, cluster, xi_lookup, current_time)
           -> Dict[int, SoloDecision | PreemptDecision]
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

from gpu_env.cluster import GPU, GPUCluster
from gpu_env.job import DDLJob
from gpu_env.sjf_bsbf import SoloDecision, PreemptDecision

_MAX_PREEMPTS = 2   # mirror srpt_scheduler cap
_SRPT_RATIO   = 0.50


# ---------------------------------------------------------------------------
# Pollux goodput math (mirrors pollux.py, standalone copy to avoid import)
# ---------------------------------------------------------------------------

def _compute_goodput(job: DDLJob, replicas: int) -> float:
    if replicas <= 0:
        return 0.0
    replicas = max(1, min(int(replicas), int(job.num_gpus)))
    scale = replicas / max(1.0, float(job.num_gpus))
    batch = max(1.0, float(job.batch_size) * scale)
    t_comp = job.alpha_comp + job.beta_comp * batch
    t_comm = job.alpha_comm + job.beta_comm * job.msg_size * (1.0 + 0.15 * max(0, replicas - 1))
    delta = max(job.delta, 1.0)
    step_time = (t_comp ** delta + t_comm ** delta) ** (1.0 / delta)
    efficiency = 1.0 / (1.0 + 0.05 * max(0, replicas - 1))
    return replicas * efficiency / max(step_time, 1e-9)


def _goodput_per_gpu(job: DDLJob, total_gpus: int) -> float:
    """Goodput efficiency: goodput / num_gpus — Pollux's marginal allocation score."""
    replicas = min(int(job.num_gpus), total_gpus)
    if replicas <= 0:
        return 0.0
    dominant_share = float(replicas) / max(1, total_gpus)
    gp = _compute_goodput(job, replicas)
    return gp / max(dominant_share, 1e-9)


# ---------------------------------------------------------------------------
# Cluster helpers
# ---------------------------------------------------------------------------

def _pick_consolidated(free_gpus: List[GPU], num_gpus: int) -> Optional[List[GPU]]:
    if len(free_gpus) < num_gpus:
        return None
    ordered = sorted(free_gpus, key=lambda g: (g.node_id, g.gpu_id))
    by_node: Dict[int, List[GPU]] = defaultdict(list)
    for gpu in ordered:
        by_node[gpu.node_id].append(gpu)
    for node_id in sorted(by_node):
        if len(by_node[node_id]) >= num_gpus:
            return by_node[node_id][:num_gpus]
    return ordered[:num_gpus]


def _running_from_cluster(cluster: GPUCluster) -> List[DDLJob]:
    seen: set = set()
    running: List[DDLJob] = []
    for gpu in cluster.gpus:
        if gpu.job1 is not None and gpu.job1.job_id not in seen:
            if gpu.job1.completion_time < 0:
                running.append(gpu.job1)
                seen.add(gpu.job1.job_id)
    return running


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------

def pollux_preempt_schedule(
    pending_jobs: List[DDLJob],
    cluster: GPUCluster,
    xi_lookup,  # noqa: ARG001 – unused; kept for scheduler interface compatibility
    current_time: float = 0.0,
) -> Dict[int, object]:
    """
    Pollux-preemptive scheduler.

    Step 1 — SRPT preemption gate (same threshold as srpt_scheduler):
        Evict the longest-remaining running job when the shortest pending job's
        remaining time < SRPT_RATIO × victim's remaining time AND the victim's
        preempt count is below cap AND eviction frees enough GPUs.

    Step 2 — Pollux placement:
        Rank pending jobs by goodput-per-GPU efficiency.  Place greedily (solo
        only — Pollux does not co-locate; sharing is RL's edge).
    """
    decisions: Dict[int, object] = {}
    if not pending_jobs:
        return decisions

    running = _running_from_cluster(cluster)
    total_gpus = len(cluster.gpus)
    free_count = len(cluster.free_gpus)

    # --- Step 1: SRPT preemption ---
    shortest = min(pending_jobs, key=lambda j: j.remaining_solo_time())
    short_remain = shortest.remaining_solo_time()

    best_victim: Optional[DDLJob] = None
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

    # --- Step 2: Pollux goodput placement ---
    ranked = sorted(
        pending_jobs,
        key=lambda j: _goodput_per_gpu(j, total_gpus),
        reverse=True,
    )
    free_gpus = list(cluster.free_gpus)
    for job in ranked:
        if len(free_gpus) < job.num_gpus:
            continue
        chosen = _pick_consolidated(free_gpus, job.num_gpus)
        if chosen is None:
            continue
        decisions[job.job_id] = SoloDecision(
            gpu_ids=[g.gpu_id for g in chosen],
            batch_size=job.batch_size,
            start_time=current_time,
        )
        chosen_ids = {g.gpu_id for g in chosen}
        free_gpus = [g for g in free_gpus if g.gpu_id not in chosen_ids]

    return decisions
