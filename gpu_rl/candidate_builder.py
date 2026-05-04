from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from gpu_env.cluster import GPU, GPUCluster
from gpu_env.job import DDLJob
from gpu_env.sjf_bsbf import ShareDecision, SoloDecision, _fits_shared_memory
from gpu_env.theorem1 import algorithm2

from gpu_rl import FEATURE_DIM


MODEL_CATEGORY = {
    "imagenet": 1.0,
    "yolov3": 1.0,
    "cifar10": 1.0,
    "bert": 0.0,
    "deepspeech2": 0.0,
    "ncf": 0.0,
    "neumf": 0.0,
}


@dataclass
class CandidateAction:
    kind: str
    job_id: Optional[int]
    decision: Optional[object]
    features: np.ndarray

    def to_env_action(self) -> Dict[int, object]:
        if self.job_id is None or self.decision is None:
            return {}
        return {self.job_id: self.decision}


def _model_category(job: Optional[DDLJob]) -> float:
    if job is None:
        return 0.0
    return MODEL_CATEGORY.get((job.model_name or "").lower(), 1.0)


def _job_features(job: Optional[DDLJob], now: float, total_gpus: int) -> List[float]:
    if job is None:
        return [0.0] * 7
    return [
        max(0.0, now - job.arrival_time) / 10000.0,
        job.remaining_solo_time() / 10000.0,
        float(job.num_gpus) / max(1.0, float(total_gpus)),
        float(job.batch_size) / 128.0,
        float(job.remaining_iters()) / 5000.0,
        job.estimated_memory_gb(job.sub_batch_size) / 40.0,
        _model_category(job),
    ]


def _global_features(obs: Dict[str, object]) -> List[float]:
    cluster: GPUCluster = obs["cluster"]
    total_gpus = max(1, len(cluster.gpus))
    total_jobs = max(
        1,
        len(obs["pending_jobs"]) + len(obs["running_jobs"]) + len(obs["finished_jobs"]),
    )
    snapshot = cluster.snapshot()
    return [
        float(obs["time"]) / 10000.0,
        float(snapshot["free"]) / total_gpus,
        float(snapshot["occupied_by_one"]) / total_gpus,
        float(snapshot["full"]) / total_gpus,
        float(len(obs["pending_jobs"])) / total_jobs,
        float(len(obs["running_jobs"])) / total_jobs,
    ]


def _features(
    obs: Dict[str, object],
    job: Optional[DDLJob],
    partner: Optional[DDLJob],
    action_flags: List[float],
    theorem_jct: float = 0.0,
) -> np.ndarray:
    cluster: GPUCluster = obs["cluster"]
    total_gpus = max(1, len(cluster.gpus))
    values = (
        _global_features(obs)
        + _job_features(job, float(obs["time"]), total_gpus)
        + _job_features(partner, float(obs["time"]), total_gpus)
        + action_flags
        + [theorem_jct / 10000.0]
    )
    assert len(values) == FEATURE_DIM
    return np.asarray(values, dtype=np.float32)


def _pick_consolidated(free_gpus: List[GPU], num_gpus: int) -> List[GPU]:
    return sorted(free_gpus, key=lambda gpu: (gpu.node_id, gpu.gpu_id))[:num_gpus]


def build_candidates(obs: Dict[str, object], interference_model, include_wait: bool = True) -> List[CandidateAction]:
    cluster: GPUCluster = obs["cluster"]
    pending_jobs = sorted(
        obs["pending_jobs"],
        key=lambda job: (job.arrival_time, job.remaining_solo_time(), job.job_id),
    )
    running_jobs = sorted(obs["running_jobs"], key=lambda job: job.job_id)
    candidates: List[CandidateAction] = []

    for job in pending_jobs:
        free_gpus = cluster.free_gpus
        if len(free_gpus) >= job.num_gpus:
            chosen = _pick_consolidated(free_gpus, job.num_gpus)
            decision = SoloDecision(
                gpu_ids=[gpu.gpu_id for gpu in chosen],
                batch_size=job.batch_size,
                start_time=float(obs["time"]),
            )
            candidates.append(
                CandidateAction(
                    kind="solo",
                    job_id=job.job_id,
                    decision=decision,
                    features=_features(obs, job, None, [1.0, 0.0, 0.0], job.remaining_solo_time()),
                )
            )

        partner_to_gpus: Dict[int, List[GPU]] = {}
        partner_lookup: Dict[int, DDLJob] = {}
        for gpu in cluster.occupied_by_one_job:
            partner = gpu.job1
            if partner is None or partner.sharing_partner is not None:
                continue
            partner_to_gpus.setdefault(partner.job_id, []).append(gpu)
            partner_lookup[partner.job_id] = partner

        for partner in running_jobs:
            partner_gpus = partner_to_gpus.get(partner.job_id, [])
            if len(partner_gpus) < job.num_gpus:
                continue
            should_share, best_batch, partner_batch, best_jct = algorithm2(job, partner, interference_model)
            if not should_share:
                continue
            if not _fits_shared_memory(job, partner, best_batch, partner_batch):
                continue
            chosen = sorted(partner_gpus, key=lambda gpu: (gpu.node_id, gpu.gpu_id))[: job.num_gpus]
            decision = ShareDecision(
                gpu_ids=[gpu.gpu_id for gpu in chosen],
                partner_job_id=partner.job_id,
                batch_size=best_batch,
                partner_batch_size=partner_batch,
                start_time=float(obs["time"]),
            )
            candidates.append(
                CandidateAction(
                    kind="share",
                    job_id=job.job_id,
                    decision=decision,
                    features=_features(obs, job, partner, [0.0, 1.0, 0.0], best_jct),
                )
            )

    if include_wait and not candidates:
        candidates.append(
            CandidateAction(
                kind="wait",
                job_id=None,
                decision=None,
                features=_features(obs, None, None, [0.0, 0.0, 1.0], 0.0),
            )
        )
    return candidates


def candidate_feature_matrix(candidates: List[CandidateAction]) -> np.ndarray:
    if not candidates:
        raise ValueError("candidate_feature_matrix requires at least one candidate")
    return np.stack([candidate.features for candidate in candidates]).astype(np.float32)

