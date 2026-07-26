from __future__ import annotations

import csv
import math
import os
import random
from typing import Dict, List, Optional

from gpu_env.job import DDLJob


PHILLY_MODEL_PARAMS: Dict[str, Dict[str, float]] = {
    "bert": {"alpha_comp": 0.020, "beta_comp": 0.0030, "alpha_comm": 0.010, "beta_comm": 0.0009, "delta": 2.0},
    "cifar10": {"alpha_comp": 0.012, "beta_comp": 0.0014, "alpha_comm": 0.006, "beta_comm": 0.0005, "delta": 2.0},
    "deepspeech2": {"alpha_comp": 0.024, "beta_comp": 0.0035, "alpha_comm": 0.012, "beta_comm": 0.0011, "delta": 2.0},
    "imagenet": {"alpha_comp": 0.018, "beta_comp": 0.0024, "alpha_comm": 0.009, "beta_comm": 0.0008, "delta": 2.0},
    "ncf": {"alpha_comp": 0.010, "beta_comp": 0.0011, "alpha_comm": 0.005, "beta_comm": 0.0004, "delta": 2.0},
    "yolov3": {"alpha_comp": 0.022, "beta_comp": 0.0032, "alpha_comm": 0.011, "beta_comm": 0.0010, "delta": 2.0},
}

_MODEL_NAMES = list(PHILLY_MODEL_PARAMS.keys())
MESSAGE_SCALE = 0.2


def _sample_batch_size(model_name: str, num_gpus: int, rng: random.Random) -> int:
    base = max(1, num_gpus * 8)
    scale = {
        "bert": 2,
        "cifar10": 4,
        "deepspeech2": 1,
        "imagenet": 2,
        "ncf": 8,
        "yolov3": 1,
    }.get(model_name.lower(), 2)
    return max(1, int(base * scale * rng.choice([0.5, 1.0, 2.0])))


def _estimate_num_iters(duration: float, params: Dict[str, float], batch_size: int, msg_size: float) -> int:
    job = DDLJob(
        job_id=0,
        arrival_time=0.0,
        num_gpus=1,
        batch_size=batch_size,
        num_iters=1,
        alpha_comp=params["alpha_comp"],
        beta_comp=params["beta_comp"],
        alpha_comm=params["alpha_comm"],
        beta_comm=params["beta_comm"],
        delta=params["delta"],
        msg_size=msg_size,
    )
    iter_time = max(job.t_iter_solo(), 1e-6)
    return max(1, int(round(duration / iter_time)))


def _build_job(job_id: int, arrival_time: float, num_gpus: int, duration: float, model_name: str, rng: random.Random) -> DDLJob:
    params = PHILLY_MODEL_PARAMS[model_name]
    batch_size = _sample_batch_size(model_name, num_gpus, rng)
    msg_size = max(1.0, 64.0 * math.log2(max(2, num_gpus + 1)) * MESSAGE_SCALE)
    num_iters = _estimate_num_iters(duration, params, batch_size, msg_size)
    return DDLJob(
        job_id=job_id,
        arrival_time=arrival_time,
        num_gpus=num_gpus,
        batch_size=batch_size,
        num_iters=num_iters,
        alpha_comp=params["alpha_comp"],
        beta_comp=params["beta_comp"],
        alpha_comm=params["alpha_comm"],
        beta_comm=params["beta_comm"],
        delta=params["delta"],
        msg_size=msg_size,
        model_name=model_name,
    )


def _synthetic_trace(num_jobs: int, seed: Optional[int] = None) -> List[DDLJob]:
    rng = random.Random(seed)
    jobs: List[DDLJob] = []
    arrival_time = 0.0
    small_jobs = int(round(num_jobs * 2 / 3))
    for job_id in range(num_jobs):
        if job_id < small_jobs:
            model_name = rng.choice(["cifar10", "ncf", "imagenet"])
            num_gpus = int(rng.choice([1, 2, 4]))
            duration = float(rng.gauss(320.0, 45.0))
        else:
            model_name = rng.choice(["bert", "deepspeech2", "yolov3"])
            num_gpus = int(rng.choice([4, 8]))
            duration = float(rng.gauss(720.0, 80.0))
        duration = max(30.0, duration)
        arrival_time += float(max(1.0, rng.expovariate(1.0 / 35.0)))
        jobs.append(_build_job(job_id, arrival_time, num_gpus, duration, model_name, rng))
    return jobs


def load_philly_trace(csv_path: str, num_jobs: int = 240, seed: Optional[int] = None) -> List[DDLJob]:
    if not csv_path or not os.path.exists(csv_path):
        return _synthetic_trace(num_jobs, seed=seed)

    rng = random.Random(seed)
    rows: List[dict] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)

    if not rows:
        return _synthetic_trace(num_jobs, seed=seed)

    rng.shuffle(rows)
    selected = rows[: min(num_jobs, len(rows))]
    jobs: List[DDLJob] = []

    # Sort selected rows by arrival time so scale_trace_arrivals computes
    # non-negative inter-arrival deltas.
    selected.sort(key=lambda row: float(row.get("submission_time") or row.get("arrival_time") or 0))

    for job_id, row in enumerate(selected):
        model_name = str(row.get("model_name") or row.get("model") or rng.choice(_MODEL_NAMES)).lower()
        if model_name not in PHILLY_MODEL_PARAMS:
            model_name = rng.choice(_MODEL_NAMES)
        arrival_time = float(row.get("submission_time") or row.get("arrival_time") or job_id * 10)
        num_gpus = int(float(row.get("num_gpus") or row.get("gpus") or 1))
        duration = float(row.get("duration") or row.get("runtime") or 300.0)
        jobs.append(_build_job(job_id, arrival_time, num_gpus, duration, model_name, rng))

    return jobs