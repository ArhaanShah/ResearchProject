from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from gpu_env.cluster import GPU, GPUCluster
from gpu_env.job import DDLJob
from gpu_env.sjf_bsbf import ShareDecision, SoloDecision, PreemptDecision, _fits_shared_memory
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

# Max preemptions before a job is ineligible for further preemption.
_MAX_PREEMPTS = 2


@dataclass
class CandidateAction:
    kind: str
    job_id: Optional[int]
    decision: Optional[object]
    features: np.ndarray
    view: str = "default"

    def to_env_action(self) -> Dict[int, object]:
        if self.job_id is None or self.decision is None:
            return {}
        return {self.job_id: self.decision}


def _model_category(job: Optional[DDLJob]) -> float:
    if job is None:
        return 0.0
    return MODEL_CATEGORY.get((job.model_name or "").lower(), 1.0)


def _safe_stats(values: List[float], scale: float = 1.0) -> List[float]:
    if not values:
        return [0.0, 0.0, 0.0, 0.0]
    arr = np.asarray(values, dtype=np.float32) / max(scale, 1e-9)
    return [
        float(np.min(arr)),
        float(np.mean(arr)),
        float(np.max(arr)),
        float(np.std(arr)),
    ]


def _job_features(job: Optional[DDLJob], now: float, total_gpus: int, job_rank: float = 0.0) -> List[float]:
    """12 features per job slot (added job_rank)."""
    if job is None:
        return [0.0] * 12
    return [
        max(0.0, now - job.arrival_time) / 10000.0,
        job.remaining_solo_time() / 10000.0,
        float(job.num_gpus) / max(1.0, float(total_gpus)),
        float(job.batch_size) / 128.0,
        float(job.remaining_iters()) / 5000.0,
        job.estimated_memory_gb(job.sub_batch_size) / 40.0,
        _model_category(job),
        job.t_iter_solo() / 100.0,
        1.0 if job.start_time >= 0 else 0.0,
        1.0 if job.sharing_partner is not None else 0.0,
        float(job.preempt_count) / float(_MAX_PREEMPTS),
        job_rank,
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


def _queue_features(obs: Dict[str, object]) -> List[float]:
    pending_jobs = list(obs["pending_jobs"])
    running_jobs = list(obs["running_jobs"])
    cluster: GPUCluster = obs["cluster"]
    now = float(obs["time"])
    total_jobs = max(1, len(pending_jobs) + len(running_jobs) + len(obs["finished_jobs"]))
    remaining_times = [job.remaining_solo_time() for job in pending_jobs]
    ages = [max(0.0, now - job.arrival_time) for job in pending_jobs]
    total_gpus = max(1, len(cluster.gpus))
    runnable = [job for job in pending_jobs if job.num_gpus <= len(cluster.free_gpus)]
    small = [job for job in pending_jobs if job.num_gpus <= max(1, total_gpus // 4)]
    large = [job for job in pending_jobs if job.num_gpus >= max(1, total_gpus // 2)]
    return (
        _safe_stats(remaining_times, 10000.0)
        + _safe_stats(ages, 10000.0)
        + [
            float(len(pending_jobs)) / total_jobs,
            float(len(runnable)) / max(1, len(pending_jobs)),
            float(len(small)) / max(1, len(pending_jobs)),
            float(len(large)) / max(1, len(pending_jobs)),
        ]
    )


def _cluster_shape_features(obs: Dict[str, object]) -> List[float]:
    cluster: GPUCluster = obs["cluster"]
    per_node_used = []
    per_node_free = []
    for node_id in range(cluster.num_servers):
        node_gpus = [gpu for gpu in cluster.gpus if gpu.node_id == node_id]
        used = sum(0 if gpu.is_free() else 1 for gpu in node_gpus)
        per_node_used.append(used / max(1, len(node_gpus)))
        per_node_free.append((len(node_gpus) - used) / max(1, len(node_gpus)))
    free_gpus = len(cluster.free_gpus)
    full_free_nodes = sum(1 for value in per_node_free if value >= 1.0)
    partial_nodes = sum(1 for value in per_node_free if 0.0 < value < 1.0)
    return [
        float(np.mean(per_node_used)) if per_node_used else 0.0,
        float(np.max(per_node_used)) if per_node_used else 0.0,
        float(np.std(per_node_used)) if per_node_used else 0.0,
        float(full_free_nodes) / max(1, cluster.num_servers),
        float(partial_nodes) / max(1, cluster.num_servers),
        float(free_gpus) / max(1, cluster.gpus_per_server),
    ]


def _view_flags(view: str) -> List[float]:
    views = ["sjf", "arrival", "age", "estimated_jct"]
    return [1.0 if view == item else 0.0 for item in views]


def _placement_features(obs: Dict[str, object], job: Optional[DDLJob], partner: Optional[DDLJob]) -> List[float]:
    cluster: GPUCluster = obs["cluster"]
    if job is None:
        return [0.0, 0.0]
    free_ratio_after = (len(cluster.free_gpus) - job.num_gpus) / max(1, len(cluster.gpus))
    partner_pressure = 0.0 if partner is None else partner.remaining_solo_time() / 10000.0
    return [free_ratio_after, partner_pressure]


def _features(
    obs: Dict[str, object],
    job: Optional[DDLJob],
    partner: Optional[DDLJob],
    action_flags: List[float],  # 4-wide: [solo, share, wait, preempt]
    theorem_jct: float = 0.0,
    view: str = "sjf",
    feature_mode: str = "expanded",
    job_rank: float = 0.0,
    partner_rank: float = 0.0,
) -> np.ndarray:
    """
    Build a FEATURE_DIM=59 feature vector for one candidate action.

    Layout (expanded mode):
      global(6) + queue(12) + cluster_shape(6) + job(12) + partner(12)
      + action_flags(4) + view_flags(4) + theorem_jct(1) + placement(2)
      = 59
    """
    cluster: GPUCluster = obs["cluster"]
    total_gpus = max(1, len(cluster.gpus))

    if feature_mode == "baseline":
        job_base = _job_features(job, float(obs["time"]), total_gpus, job_rank)[:7]
        partner_base = _job_features(partner, float(obs["time"]), total_gpus, partner_rank)[:7]
        values = _global_features(obs) + job_base + partner_base + action_flags + [theorem_jct / 10000.0]
        values += [0.0] * (FEATURE_DIM - len(values))
    else:
        values = (
            _global_features(obs)
            + _queue_features(obs)
            + _cluster_shape_features(obs)
            + _job_features(job, float(obs["time"]), total_gpus, job_rank)
            + _job_features(partner, float(obs["time"]), total_gpus, partner_rank)
            + action_flags
            + _view_flags(view)
            + [theorem_jct / 10000.0]
            + _placement_features(obs, job, partner)
        )
    assert len(values) == FEATURE_DIM, f"feature length {len(values)} != FEATURE_DIM {FEATURE_DIM}"
    return np.asarray(values, dtype=np.float32)


def _pick_consolidated(free_gpus: List[GPU], num_gpus: int) -> List[GPU]:
    """Prefer same-server; fall back to fewest-servers (matches sjf_bsbf placement)."""
    from collections import defaultdict
    ordered = sorted(free_gpus, key=lambda g: (g.node_id, g.gpu_id))
    if num_gpus == 1:
        return ordered[:1]
    by_node: Dict[int, List[GPU]] = defaultdict(list)
    for gpu in ordered:
        by_node[gpu.node_id].append(gpu)
    for node_id in sorted(by_node):
        if len(by_node[node_id]) >= num_gpus:
            return by_node[node_id][:num_gpus]
    return ordered[:num_gpus]  # cross-server fallback


def _rank_pending_jobs(pending_jobs: List[DDLJob], now: float, view: str) -> List[DDLJob]:
    if view == "arrival":
        key = lambda job: (job.arrival_time, job.job_id)
    elif view == "age":
        key = lambda job: (-(now - job.arrival_time), job.arrival_time, job.job_id)
    elif view == "estimated_jct":
        key = lambda job: (max(0.0, now - job.arrival_time) + job.remaining_solo_time(), job.arrival_time, job.job_id)
    else:
        key = lambda job: (job.remaining_solo_time(), job.arrival_time, job.job_id)
    return sorted(pending_jobs, key=key)


def _dedupe_key(candidate: CandidateAction):
    decision = candidate.decision
    if isinstance(decision, SoloDecision):
        return (candidate.kind, candidate.job_id, tuple(decision.gpu_ids))
    if isinstance(decision, ShareDecision):
        return (
            candidate.kind,
            candidate.job_id,
            tuple(decision.gpu_ids),
            decision.partner_job_id,
            decision.batch_size,
            decision.partner_batch_size,
        )
    return (candidate.kind, candidate.job_id)


def _merge_duplicate_candidate(existing: CandidateAction, duplicate: CandidateAction) -> None:
    if existing.features.shape == duplicate.features.shape == (FEATURE_DIM,):
        view_start = 47
        view_end = 51
        existing.features[view_start:view_end] = np.maximum(
            existing.features[view_start:view_end],
            duplicate.features[view_start:view_end],
        )
    if duplicate.view not in existing.view.split("+"):
        existing.view = f"{existing.view}+{duplicate.view}"


def _preempt_candidates(
    obs: Dict[str, object],
    feature_mode: str,
) -> List[CandidateAction]:
    """
    SRPT-motivated preemption candidates.

    For each running job R, offer a PreemptDecision when:
      1. R has not hit the preempt cap (_MAX_PREEMPTS).
      2. Evicting R would free enough GPUs to admit the shortest pending job.
      3. The shortest pending job has remaining time < 0.5 * R's remaining time
         (clear SRPT win — don't preempt unless the gain is unambiguous).
    """
    pending = list(obs["pending_jobs"])
    running = list(obs["running_jobs"])
    cluster: GPUCluster = obs["cluster"]
    cands: List[CandidateAction] = []

    if not pending or not running:
        return cands

    shortest = min(pending, key=lambda j: j.remaining_solo_time())
    free_count = len(cluster.free_gpus)

    for r in running:
        if r.preempt_count >= _MAX_PREEMPTS:
            continue
        # Would evicting r provide enough GPUs for the shortest pending job?
        if free_count + r.num_gpus < shortest.num_gpus:
            continue
        # SRPT gate: only preempt when the benefit is clear
        if shortest.remaining_solo_time() >= 0.5 * r.remaining_solo_time():
            continue
        # Use running job r as "job" slot; theorem_jct encodes its remaining work
        jct_preempt = max(0.0, float(obs["time"]) - r.arrival_time) + r.remaining_solo_time()
        feats = _features(
            obs, r, shortest,
            action_flags=[0.0, 0.0, 0.0, 1.0],
            theorem_jct=jct_preempt,
            view="sjf",
            feature_mode=feature_mode,
            # Rank for preemption candidates is essentially 0 for the shortest job
            partner_rank=0.0
        )
        cands.append(CandidateAction(
            kind="preempt",
            job_id=r.job_id,
            decision=PreemptDecision(job_id=r.job_id),
            features=feats,
            view="sjf",
        ))
    return cands


def build_candidates(
    obs: Dict[str, object],
    interference_model,
    include_wait: bool = True,
    candidate_mode: str = "expanded",
    feature_mode: str = "expanded",
) -> List[CandidateAction]:
    cluster: GPUCluster = obs["cluster"]
    views = ["sjf"] if candidate_mode == "baseline" else ["sjf", "arrival", "age", "estimated_jct"]
    pending_jobs = list(obs["pending_jobs"])
    running_jobs = sorted(obs["running_jobs"], key=lambda job: job.job_id)
    candidates: List[CandidateAction] = []
    
    sorted_pending = sorted(pending_jobs, key=lambda j: j.num_iters * j.t_iter_solo())
    if len(sorted_pending) > 1:
        rank_map = {j.job_id: float(i) / (len(sorted_pending) - 1) for i, j in enumerate(sorted_pending)}
    else:
        rank_map = {j.job_id: 0.0 for j in sorted_pending}

    for view in views:
        for job in _rank_pending_jobs(pending_jobs, float(obs["time"]), view):
            job_rank = rank_map.get(job.job_id, 0.0)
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
                        features=_features(
                            obs, job, None,
                            [1.0, 0.0, 0.0, 0.0],
                            max(0.0, float(obs["time"]) - job.arrival_time) + job.remaining_solo_time(),
                            view=view,
                            feature_mode=feature_mode,
                            job_rank=job_rank,
                        ),
                        view=view,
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
                xi_a, xi_b = interference_model(job, partner, best_batch)
                jct_share = max(0.0, float(obs["time"]) - job.arrival_time) + job.remaining_iters() * job.get_iteration_time(best_batch, xi_a)
                candidates.append(
                    CandidateAction(
                        kind="share",
                        job_id=job.job_id,
                        decision=decision,
                        features=_features(
                            obs, job, partner,
                            [0.0, 1.0, 0.0, 0.0],
                            jct_share,
                            view=view,
                            feature_mode=feature_mode,
                            job_rank=job_rank,
                        ),
                        view=view,
                    )
                )

    # Preemption candidates (view-independent, added once)
    if candidate_mode != "baseline":
        candidates.extend(_preempt_candidates(obs, feature_mode))

    if include_wait and not candidates:
        candidates.append(
            CandidateAction(
                kind="wait",
                job_id=None,
                decision=None,
                features=_features(obs, None, None, [0.0, 0.0, 1.0, 0.0], float(obs["time"]),
                                   view="sjf", feature_mode=feature_mode),
                view="sjf",
            )
        )
    unique: Dict[object, CandidateAction] = {}
    for candidate in candidates:
        key = _dedupe_key(candidate)
        if key in unique:
            _merge_duplicate_candidate(unique[key], candidate)
        else:
            unique[key] = candidate
    return list(unique.values())


def candidate_feature_matrix(candidates: List[CandidateAction]) -> np.ndarray:
    if not candidates:
        raise ValueError("candidate_feature_matrix requires at least one candidate")
    return np.stack([candidate.features for candidate in candidates]).astype(np.float32)
