from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class DDLJob:
    job_id: int
    arrival_time: float
    num_gpus: int
    batch_size: int
    num_iters: int
    alpha_comp: float
    beta_comp: float
    alpha_comm: float
    beta_comm: float
    delta: float
    msg_size: float
    model_name: str = "generic"

    assigned_gpus: List[int] = field(default_factory=list)
    start_time: float = -1.0
    completion_time: float = -1.0
    iters_completed: float = 0.0
    last_update_time: float = -1.0
    completion_event_version: int = 0
    preempt_count: int = 0
    sharing_partner: Optional["DDLJob"] = None
    sub_batch_size: Optional[int] = None
    xi_self: float = 1.0
    xi_partner: float = 1.0

    def t_iter_solo(self) -> float:
        t_comp = self.alpha_comp + self.beta_comp * self.batch_size
        t_comm = self.alpha_comm + self.beta_comm * self.msg_size
        delta = max(self.delta, 1.0)
        return (t_comp**delta + t_comm**delta) ** (1.0 / delta)

    def get_iteration_time(self, sub_batch: Optional[int] = None, xi: float = 1.0) -> float:
        batch = self.batch_size if sub_batch is None else max(1, min(sub_batch, self.batch_size))
        # Preserve effective batch size while reducing per-step sub-batch under sharing.
        accumulation_steps = max(1, math.ceil(self.batch_size / batch))
        t_comp = self.alpha_comp + self.beta_comp * batch
        t_comm = self.alpha_comm + self.beta_comm * self.msg_size
        delta = max(self.delta, 1.0)
        t_iter = (t_comp**delta + t_comm**delta) ** (1.0 / delta)
        if accumulation_steps > 1:
            t_iter = (accumulation_steps - 1) * t_comp + t_iter
        return t_iter * xi

    def t_iter_shared(self, sub_batch: int) -> float:
        return self.get_iteration_time(sub_batch=sub_batch, xi=self.xi_self)

    def remaining_iters(self) -> float:
        return max(0.0, self.num_iters - self.iters_completed)

    def remaining_solo_time(self) -> float:
        return self.remaining_iters() * self.t_iter_solo()

    def mark_started(self, start_time: float) -> None:
        if self.start_time < 0:
            self.start_time = start_time
        self.last_update_time = start_time

    def advance_progress(self, now: float) -> None:
        if self.start_time < 0 or self.completion_time >= 0:
            return
        if self.last_update_time < 0:
            self.last_update_time = now
            return
        elapsed = max(0.0, now - self.last_update_time)
        if elapsed <= 0:
            return
        iter_time = max(1e-9, self.get_iteration_time(self.sub_batch_size, self.xi_self))
        self.iters_completed = min(float(self.num_iters), self.iters_completed + elapsed / iter_time)
        self.last_update_time = now

    def estimated_memory_gb(self, sub_batch: Optional[int] = None) -> float:
        batch = self.batch_size if sub_batch is None else max(1, min(sub_batch, self.batch_size))
        model = (self.model_name or "").lower()
        base_overhead = {
            "bert": 9.0,
            "deepspeech2": 7.5,
            "ncf": 5.0,
            "neumf": 5.0,
            "imagenet": 6.0,
            "yolov3": 6.5,
            "cifar10": 4.0,
        }.get(model, 5.0)
        per_sample = {
            "bert": 0.120,
            "deepspeech2": 0.090,
            "ncf": 0.040,
            "neumf": 0.040,
            "imagenet": 0.070,
            "yolov3": 0.080,
            "cifar10": 0.030,
        }.get(model, 0.05)
        return base_overhead + per_sample * batch

    def mark_completed(self, completion_time: float) -> None:
        self.completion_time = completion_time
        self.iters_completed = float(self.num_iters)
        self.last_update_time = completion_time