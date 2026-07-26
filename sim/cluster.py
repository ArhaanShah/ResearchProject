"""
GPUPool: simplified cluster model for oracle scheduling tests.
32 GPUs, single pool, no topology.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class RunningJob:
    job: Dict
    start: float
    finish: float


class GPUPool:
    """
    Simple GPU pool for discrete-event simulation.

    Models a single cluster with total_gpus GPUs. Jobs request a fixed
    number of GPUs and run to completion (no preemption, no sharing).
    """

    def __init__(self, total_gpus: int = 32):
        self.total_gpus = total_gpus
        self.available_gpus = total_gpus
        self.running_jobs: List[RunningJob] = []
        self._next_job_id = 0

    def can_fit(self, job: Dict) -> bool:
        """Check if job fits in available GPUs."""
        return self.available_gpus >= job["gpu_demand"]

    def allocate(self, job: Dict, start_time: float) -> float:
        """Allocate GPUs to job, return expected finish time."""
        assert self.can_fit(job), f"Not enough GPUs: need {job['gpu_demand']}, have {self.available_gpus}"
        self.available_gpus -= job["gpu_demand"]
        finish_time = start_time + job["duration"]
        self.running_jobs.append(RunningJob(job=job, start=start_time, finish=finish_time))
        return finish_time

    def release_finished(self, current_time: float) -> List[RunningJob]:
        """Free GPUs from jobs that completed by current_time."""
        done = [r for r in self.running_jobs if r.finish <= current_time]
        for r in done:
            self.available_gpus += r.job["gpu_demand"]
            self.running_jobs.remove(r)
        return done

    def utilization(self, current_time: float) -> float:
        """Current cluster utilization as fraction."""
        if self.total_gpus == 0:
            return 0.0
        return (self.total_gpus - self.available_gpus) / self.total_gpus

    def reset(self) -> None:
        """Reset pool to empty state."""
        self.available_gpus = self.total_gpus
        self.running_jobs.clear()


@dataclass
class PreemptableRunningJob:
    """A running job that tracks remaining work so it can be preempted/resumed."""
    job: Dict
    start: float            # when this *run segment* started
    finish: float           # projected completion of this segment
    remaining_at_start: float   # work left when this segment began
    preempt_count: int = 0


class PreemptablePool(GPUPool):
    """
    GPU pool that supports intentional idling (the policy decides what to start,
    so it may leave GPUs free) and preemption (a running job can be evicted and
    later resumed from its remaining work).

    Used only by the capability-ablation simulator. The base GPUPool and the
    original oracle experiments are untouched.
    """

    def __init__(self, total_gpus: int = 32):
        super().__init__(total_gpus)
        # Override running_jobs typing: we store PreemptableRunningJob here.
        self.running_jobs: List[PreemptableRunningJob] = []

    def allocate(self, job: Dict, start_time: float, remaining: Optional[float] = None) -> float:
        """
        Start (or resume) a job. ``remaining`` is the work left to do; when None,
        the job's full duration is used (a fresh start).
        """
        if remaining is None:
            remaining = job["duration"]
        assert self.can_fit(job), (
            f"Not enough GPUs: need {job['gpu_demand']}, have {self.available_gpus}"
        )
        self.available_gpus -= job["gpu_demand"]
        finish_time = start_time + remaining
        self.running_jobs.append(
            PreemptableRunningJob(
                job=job,
                start=start_time,
                finish=finish_time,
                remaining_at_start=remaining,
                preempt_count=int(job.get("_preempt_count", 0)),
            )
        )
        return finish_time

    def release_finished(self, current_time: float) -> List[PreemptableRunningJob]:
        """Free GPUs from jobs that completed by current_time."""
        done = [r for r in self.running_jobs if r.finish <= current_time + 1e-9]
        for r in done:
            self.available_gpus += r.job["gpu_demand"]
            self.running_jobs.remove(r)
        return done

    def preempt(self, running: PreemptableRunningJob, current_time: float,
                checkpoint_cost: float = 0.0) -> Dict:
        """
        Evict a running job. Frees its GPUs and returns the job dict with its
        remaining work updated so it can be resumed later. A non-zero
        ``checkpoint_cost`` is added back to the remaining work to model the
        overhead of preemption (so preemption is never free).
        """
        elapsed = max(0.0, current_time - running.start)
        new_remaining = running.remaining_at_start - elapsed + checkpoint_cost
        # Guard against floating-point producing a tiny negative remaining.
        new_remaining = max(new_remaining, 0.0)

        self.available_gpus += running.job["gpu_demand"]
        self.running_jobs.remove(running)

        job = running.job
        job["_remaining"] = new_remaining
        job["_preempt_count"] = running.preempt_count + 1
        return job