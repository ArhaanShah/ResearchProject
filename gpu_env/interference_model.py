from __future__ import annotations

from typing import Dict, Tuple

from gpu_env.job import DDLJob


_MODEL_CATEGORY: Dict[str, str] = {
    "imagenet": "compute",
    "yolov3": "compute",
    "cifar10": "compute",
    "bert": "comm_mem",
    "deepspeech2": "comm_mem",
    "ncf": "comm_mem",
    "neumf": "comm_mem",
}

_PAIR_BASE_XI: Dict[Tuple[str, str], Tuple[float, float]] = {
    # Computation + communication/memory: low contention.
    ("compute", "comm_mem"): (1.16, 1.16),
    ("comm_mem", "compute"): (1.16, 1.16),
    # Computation + computation: high SM contention.
    ("compute", "compute"): (1.58, 1.58),
    # Memory-intense + memory-intense: high bandwidth/cache contention.
    ("comm_mem", "comm_mem"): (1.70, 1.70),
}

_PAIR_XI_RANGE: Dict[Tuple[str, str], Tuple[float, float]] = {
    ("compute", "comm_mem"): (1.10, 1.25),
    ("comm_mem", "compute"): (1.10, 1.25),
    ("compute", "compute"): (1.40, 1.80),
    ("comm_mem", "comm_mem"): (1.50, 1.90),
}


def _normalize_model_name(model_name: str) -> str:
    normalized = (model_name or "").strip().lower()
    if normalized == "neumf":
        return "ncf"
    return normalized


def _model_category(model_name: str) -> str:
    return _MODEL_CATEGORY.get(_normalize_model_name(model_name), "compute")


def _clamp(value: float, lower: float = 0.5, upper: float = 4.0) -> float:
    return max(lower, min(upper, value))


def _lookup_xi(job_a: DDLJob, job_b: DDLJob, sub_batch: int) -> Tuple[float, float]:
    cat_a = _model_category(job_a.model_name)
    cat_b = _model_category(job_b.model_name)
    base_a, base_b = _PAIR_BASE_XI[(cat_a, cat_b)]
    low, high = _PAIR_XI_RANGE[(cat_a, cat_b)]

    # Larger sub-batch while sharing generally increases pressure for same-class pairs.
    min_batch = max(1, min(int(job_a.batch_size), int(job_b.batch_size)))
    pressure = min(1.0, max(0.0, float(sub_batch) / float(min_batch)))
    pressure_boost = 0.0
    if cat_a == cat_b:
        pressure_boost = 0.08 * pressure

    xi_a = _clamp(base_a + pressure_boost, low, high)
    xi_b = _clamp(base_b + pressure_boost, low, high)
    return xi_a, xi_b


class InterferenceModel:
    """Strategy interface for interference ratio lookup."""

    def __call__(self, job_a: DDLJob, job_b: DDLJob, sub_batch: int) -> Tuple[float, float]:
        raise NotImplementedError


class PaperMeasuredInterference(InterferenceModel):
    """Deterministic lookup that approximates the paper's measured interference table."""

    def __call__(self, job_a: DDLJob, job_b: DDLJob, sub_batch: int) -> Tuple[float, float]:
        return _lookup_xi(job_a, job_b, sub_batch)


class PAILearnedInterference(InterferenceModel):
    """Optional regression-backed model for learned interference estimates."""

    def __init__(self, model=None):
        self.model = model

    def __call__(self, job_a: DDLJob, job_b: DDLJob, sub_batch: int) -> Tuple[float, float]:
        if self.model is None:
            return _lookup_xi(job_a, job_b, sub_batch)
        features = [[job_a.num_gpus, job_b.num_gpus, sub_batch, job_a.msg_size, job_b.msg_size]]
        xi_a, xi_b = self.model.predict(features)[0]
        return float(xi_a), float(xi_b)