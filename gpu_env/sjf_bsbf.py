from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from gpu_env.cluster import GPU, GPUCluster
from gpu_env.job import DDLJob
from gpu_env.theorem1 import algorithm2


@dataclass
class SoloDecision:
    gpu_ids: List[int]
    batch_size: Optional[int] = None
    start_time: float = 0.0


@dataclass
class ShareDecision:
    gpu_ids: List[int]
    partner_job_id: int
    batch_size: int
    partner_batch_size: int
    start_time: float = 0.0


@dataclass
class PreemptDecision:
    job_id: int


def _pick_consolidated(free_gpus: List[GPU], num_gpus: int) -> Optional[List[GPU]]:
    """
    Pick num_gpus free GPUs with best-effort co-location.

    Priority:
      1. All GPUs on the same server (intra-node NVLink locality).
      2. Fewest distinct servers, packed from the lowest node_id first
         (for jobs larger than a single server, e.g. 8-GPU jobs on a
         4-GPU-per-server cluster).
    Returns None if there are not enough free GPUs in total.
    """
    if len(free_gpus) < num_gpus:
        return None

    # Sort all free GPUs by (node_id, gpu_id) to pack tightly.
    ordered = sorted(free_gpus, key=lambda g: (g.node_id, g.gpu_id))

    # Prefer a single-server placement when possible.
    by_node: Dict[int, List[GPU]] = defaultdict(list)
    for gpu in ordered:
        by_node[gpu.node_id].append(gpu)
    for node_id in sorted(by_node.keys()):
        if len(by_node[node_id]) >= num_gpus:
            return by_node[node_id][:num_gpus]

    # Fall back: span fewest servers (sorted order already achieves this).
    return ordered[:num_gpus]


def _fits_shared_memory(
    job: DDLJob,
    partner: DDLJob,
    job_sub_batch: int,
    partner_sub_batch: int,
    gpu_memory_capacity_gb: float = 40.0,
) -> bool:
    total_gb = job.estimated_memory_gb(job_sub_batch) + partner.estimated_memory_gb(partner_sub_batch)
    return total_gb <= gpu_memory_capacity_gb


def schedule(
    pending_jobs: List[DDLJob],
    cluster: GPUCluster,
    xi_lookup: Callable,
    current_time: float = 0.0,
) -> Dict[int, object]:
    """
    SJF-BSBF: non-preemptive, co-location-enforced scheduler.

    Ordering: shortest remaining solo time first (SJF).
    Placement priority per job:
      1. Solo on free GPUs, same server required for multi-GPU jobs.
      2. Batch-size sharing on GPUs occupied by exactly one job, only when
         theorem1 confirms sharing reduces average pair JCT.
    Virtual cluster state tracks within-round resource consumption so
    later jobs in the sorted list see updated availability.
    """
    decisions: Dict[int, object] = {}
    pending_jobs = sorted(pending_jobs, key=lambda job: job.remaining_solo_time())

    virtual_free_ids: set = {gpu.gpu_id for gpu in cluster.free_gpus}
    # GPUs occupied by exactly one job — eligible for sharing.
    virtual_shareable: Dict[int, GPU] = {
        gpu.gpu_id: gpu for gpu in cluster.occupied_by_one_job
    }

    for job in pending_jobs:
        virtual_free = [gpu for gpu in cluster.gpus if gpu.gpu_id in virtual_free_ids]
        virtual_occ  = [gpu for gpu in cluster.gpus if gpu.gpu_id in virtual_shareable]

        # --- Solo placement ---
        if len(virtual_free) >= job.num_gpus:
            chosen = _pick_consolidated(virtual_free, job.num_gpus)
            if chosen is not None:
                decisions[job.job_id] = SoloDecision(
                    gpu_ids=[gpu.gpu_id for gpu in chosen],
                    batch_size=job.batch_size,
                    start_time=current_time,
                )
                for gpu in chosen:
                    virtual_free_ids.discard(gpu.gpu_id)
                continue
            # Fall through to sharing if solo co-location is impossible.

        # --- Batch-size sharing ---
        if len(virtual_free) + len(virtual_occ) < job.num_gpus:
            continue  # not enough GPUs of any kind

        # Group shareable GPUs by the partner job they belong to.
        partner_to_gpus: Dict[int, List[GPU]] = {}
        partner_lookup: Dict[int, DDLJob] = {}
        for gpu in virtual_occ:
            partner = gpu.job1
            if partner is None or partner.job_id == job.job_id:
                continue
            partner_to_gpus.setdefault(partner.job_id, []).append(gpu)
            partner_lookup[partner.job_id] = partner

        share_candidates: List[Tuple[DDLJob, int, int, float, List[GPU]]] = []
        for partner_id, partner_gpus in partner_to_gpus.items():
            partner = partner_lookup[partner_id]
            # Need enough GPUs from the same partner to cover job.num_gpus.
            if len(partner_gpus) < job.num_gpus:
                continue
            should_share, best_batch, partner_batch, best_jct = algorithm2(
                job, partner, xi_lookup
            )
            if not should_share:
                continue
            if not _fits_shared_memory(job, partner, best_batch, partner_batch):
                continue
            share_candidates.append((partner, best_batch, partner_batch, best_jct, partner_gpus))

        # Pick the sharing partner with the lowest predicted avg JCT.
        share_candidates.sort(key=lambda item: item[3])

        if share_candidates:
            chosen_partner, chosen_batch, chosen_partner_batch, _, partner_gpus = share_candidates[0]
            chosen_gpus = partner_gpus[: job.num_gpus]
            decisions[job.job_id] = ShareDecision(
                gpu_ids=[gpu.gpu_id for gpu in chosen_gpus],
                partner_job_id=chosen_partner.job_id,
                batch_size=chosen_batch,
                partner_batch_size=chosen_partner_batch,
                start_time=current_time,
            )
            for gpu in chosen_gpus:
                virtual_shareable.pop(gpu.gpu_id, None)

    return decisions
