"""
Scheduling policies for real multi-LoRA training.

All schedulers implement next_job(runtime) -> job_id | None.
- None means "nothing to schedule right now" (all jobs done or no arrivals yet).

These directly mirror the c_lora_sim scheduling policies so the comparison
is apples-to-apples: the same logic that guided the simulator now controls
real adapter training on Qwen 0.5B.
"""

from __future__ import annotations

from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from real_clora.runtime import MultiLoraRuntime, LoraJob


class RoundRobinScheduler:
    """Cycles through pending jobs in fixed order. The multilora_rl_system baseline."""
    def __init__(self):
        self._cursor = 0

    def next_job(self, runtime: "MultiLoraRuntime") -> Optional[int]:
        pending = runtime.pending()
        if not pending:
            return None
        job = pending[self._cursor % len(pending)]
        self._cursor += 1
        return job.job_id

    def name(self) -> str:
        return "RoundRobin"


class FIFOScheduler:
    """Always runs the job that arrived earliest. Simple baseline."""
    def next_job(self, runtime: "MultiLoraRuntime") -> Optional[int]:
        pending = runtime.pending()
        if not pending:
            return None
        return min(pending, key=lambda j: j.arrival_time).job_id

    def name(self) -> str:
        return "FIFO"


class SRPTScheduler:
    """
    Shortest Remaining Processing Time — always runs the job with the fewest
    steps left. Minimises mean JCT (provably optimal for minimising mean flow
    time under a single server with known job sizes).

    This is the key scheduling insight from c_lora_sim: when you have a queue
    of LoRA training jobs, SRPT beats round-robin on mean JCT, especially when
    job lengths vary.
    """
    def next_job(self, runtime: "MultiLoraRuntime") -> Optional[int]:
        pending = runtime.pending()
        if not pending:
            return None
        return min(pending, key=lambda j: j.remaining_steps()).job_id

    def name(self) -> str:
        return "SRPT"


class LoadAdaptiveScheduler:
    """
    Mirrors the c_lora_sim expert (expert.py):
      - When pending queue is SHORT (< half total jobs): SRPT (short jobs first,
        low latency matters more than throughput)
      - When pending queue is LONG (>= half total jobs): FIFO (backlogged, avoid
        starvation, throughput matters)

    This is the load-adaptive SRPT/FIFO switch that is the core scheduling
    insight of the c_lora_sim paper contribution.
    """
    def __init__(self, srpt_threshold: float = 0.5):
        self._threshold = srpt_threshold  # fraction of total jobs: below=SRPT, above=FIFO

    def next_job(self, runtime: "MultiLoraRuntime") -> Optional[int]:
        pending = runtime.pending()
        if not pending:
            return None
        total = len(runtime.jobs)
        # Use SRPT when queue is short (not many waiting), FIFO when backlogged
        if len(pending) / total <= self._threshold:
            return min(pending, key=lambda j: j.remaining_steps()).job_id
        else:
            return min(pending, key=lambda j: j.arrival_time).job_id

    def name(self) -> str:
        return "LoadAdaptive"


ALL_SCHEDULERS = [
    RoundRobinScheduler,
    FIFOScheduler,
    SRPTScheduler,
    LoadAdaptiveScheduler,
]
