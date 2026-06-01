from __future__ import annotations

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


def _pick_consolidated(free_gpus: List[GPU], num_gpus: int) -> List[GPU]:
    ordered = sorted(free_gpus, key=lambda gpu: (gpu.node_id, gpu.gpu_id))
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
    decisions: Dict[int, object] = {}
    pending_jobs = sorted(pending_jobs, key=lambda job: job.remaining_solo_time())

    for job in pending_jobs:
        free_gpus = cluster.free_gpus
        occupied_by_one = cluster.occupied_by_one_job

        if len(free_gpus) >= job.num_gpus:
            chosen = _pick_consolidated(free_gpus, job.num_gpus)
            decisions[job.job_id] = SoloDecision(
                gpu_ids=[gpu.gpu_id for gpu in chosen],
                batch_size=job.batch_size,
                start_time=current_time,
            )
            continue

        if len(free_gpus) + len(occupied_by_one) < job.num_gpus:
            continue

        partner_to_gpus: Dict[int, List[GPU]] = {}
        partner_lookup: Dict[int, DDLJob] = {}
        for gpu in occupied_by_one:
            partner = gpu.job1
            if partner is None or partner.job_id == job.job_id:
                continue
            partner_to_gpus.setdefault(partner.job_id, []).append(gpu)
            partner_lookup[partner.job_id] = partner

        share_candidates: List[Tuple[DDLJob, int, int, float, List[GPU]]] = []
        for partner_id, partner_gpus in partner_to_gpus.items():
            partner = partner_lookup[partner_id]
            if len(partner_gpus) < job.num_gpus:
                continue
            should_share, best_batch, partner_batch, best_jct = algorithm2(job, partner, xi_lookup)
            if not _fits_shared_memory(job, partner, best_batch, partner_batch):
                continue
            if should_share:
                share_candidates.append((partner, best_batch, partner_batch, best_jct, partner_gpus))

        share_candidates.sort(key=lambda item: item[2])

        if share_candidates:
            chosen_partner, chosen_batch, chosen_partner_batch, _best_jct, partner_gpus = share_candidates[0]
            chosen_gpus = partner_gpus[: job.num_gpus]
            if len(chosen_gpus) >= job.num_gpus and chosen_batch is not None:
                decisions[job.job_id] = ShareDecision(
                    gpu_ids=[gpu.gpu_id for gpu in chosen_gpus],
                    partner_job_id=chosen_partner.job_id,
                    batch_size=chosen_batch,
                    partner_batch_size=chosen_partner_batch,
                    start_time=current_time,
                )

    return decisions