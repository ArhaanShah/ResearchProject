from __future__ import annotations

from typing import Callable, Dict, List

from gpu_env.cluster import GPU, GPUCluster
from gpu_env.job import DDLJob
from gpu_env.theorem1 import algorithm2
from gpu_env.sjf_bsbf import SoloDecision, ShareDecision, _pick_consolidated, _fits_shared_memory


def schedule(
    pending_jobs: List[DDLJob],
    cluster: GPUCluster,
    xi_lookup: Callable,
    current_time: float = 0.0,
) -> Dict[int, object]:
    decisions: Dict[int, object] = {}
    pending_jobs = sorted(pending_jobs, key=lambda job: job.remaining_solo_time())

    # Virtual cluster state: track which GPUs are still available within this
    # scheduling round so jobs processed later see updated availability.
    virtual_free_ids: set = {gpu.gpu_id for gpu in cluster.free_gpus}
    virtual_shareable: Dict[int, GPU] = {
        gpu.gpu_id: gpu for gpu in cluster.occupied_by_one_job
    }

    for job in pending_jobs:
        virtual_free = [gpu for gpu in cluster.gpus if gpu.gpu_id in virtual_free_ids]
        virtual_occ = [gpu for gpu in cluster.gpus if gpu.gpu_id in virtual_shareable]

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

        if len(virtual_free) + len(virtual_occ) < job.num_gpus:
            continue

        partner_to_gpus: Dict[int, List[GPU]] = {}
        partner_lookup: Dict[int, DDLJob] = {}
        for gpu in virtual_occ:
            partner = gpu.job1
            if partner is None or partner.job_id == job.job_id:
                continue
            partner_to_gpus.setdefault(partner.job_id, []).append(gpu)
            partner_lookup[partner.job_id] = partner

        for partner_id, partner_gpus in partner_to_gpus.items():
            partner = partner_lookup[partner_id]
            if len(partner_gpus) < job.num_gpus:
                continue
            should_share, best_batch, partner_batch, best_jct = algorithm2(job, partner, xi_lookup)
            if not _fits_shared_memory(job, partner, best_batch, partner_batch):
                continue
            if not should_share:
                continue
            chosen_gpus = partner_gpus[: job.num_gpus]
            if len(chosen_gpus) >= job.num_gpus and best_batch is not None:
                decisions[job.job_id] = ShareDecision(
                    gpu_ids=[gpu.gpu_id for gpu in chosen_gpus],
                    partner_job_id=partner.job_id,
                    batch_size=best_batch,
                    partner_batch_size=partner_batch,
                    start_time=current_time,
                )
                for gpu in chosen_gpus:
                    virtual_shareable.pop(gpu.gpu_id, None)
            # FIRST FIT: take the first viable partner.
            break

    return decisions
