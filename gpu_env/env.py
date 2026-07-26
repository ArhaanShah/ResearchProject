from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from gpu_env.cluster import GPUCluster
from gpu_env.interference_model import InterferenceModel, PaperMeasuredInterference
from gpu_env.job import DDLJob
from gpu_env.sjf_bsbf import ShareDecision, SoloDecision, PreemptDecision, schedule
from gpu_env.trace_loader import load_philly_trace
from spark_env.timeline import Timeline

@dataclass
class CompletionEvent:
    job_id: int
    version: int
    kind: str = "job_complete"

@dataclass
class TickEvent:
    kind: str = "tick"


class Environment:
    """Standalone GPU scheduling simulator with a minimal gym-style interface."""

    def __init__(
        self,
        num_servers: int = 4,
        gpus_per_server: int = 4,
        trace_path: str = "",
        num_jobs: int = 30,
        scheduler: Optional[Callable] = None,
        interference_model: Optional[InterferenceModel] = None,
        auto_schedule_events: bool = True,
        tick_interval: Optional[float] = None,
    ):
        self.num_servers = num_servers
        self.gpus_per_server = gpus_per_server
        self.trace_path = trace_path
        self.num_jobs = num_jobs
        self.scheduler = scheduler
        self.interference_model = interference_model or PaperMeasuredInterference()
        self.auto_schedule_events = auto_schedule_events
        self.tick_interval = tick_interval

        self.random = random.Random()
        self.timeline = Timeline()
        self.cluster = GPUCluster(num_servers, gpus_per_server)
        self.jobs: List[DDLJob] = []
        self.pending_jobs: List[DDLJob] = []
        self.running_jobs: List[DDLJob] = []
        self.finished_jobs: List[DDLJob] = []
        self.wall_time: float = 0.0
        self.max_time: float = float("inf")
        self._last_dt: float = 0.0

    def seed(self, seed: int) -> None:
        self.random.seed(seed)

    def reset(self, max_time: Optional[float] = None):
        self.timeline.reset()
        self.cluster.reset()
        self.jobs = load_philly_trace(self.trace_path, self.num_jobs, seed=self.random.randint(0, 2**31 - 1))
        self.pending_jobs = []
        self.running_jobs = []
        self.finished_jobs = []
        self.wall_time = 0.0
        self.max_time = float(max_time) if max_time is not None else float("inf")

        for job in self.jobs:
            self.timeline.push(job.arrival_time, ("arrival", job.job_id))
            
        if self.tick_interval is not None:
            self.timeline.push(self.wall_time + self.tick_interval, TickEvent())

        return self.observe()

    def observe(self) -> Dict[str, object]:
        return {
            "time": self.wall_time,
            "pending_jobs": list(self.pending_jobs),
            "running_jobs": list(self.running_jobs),
            "finished_jobs": list(self.finished_jobs),
            "cluster": self.cluster,
            "job_lookup": {job.job_id: job for job in self.jobs},
            "dt": self._last_dt,
        }

    def _start_job(self, job: DDLJob, decision: object) -> None:
        partner_to_reschedule: Optional[DDLJob] = None
        if isinstance(decision, SoloDecision):
            self.cluster.assign_solo(job, decision.gpu_ids, start_time=self.wall_time)
        elif isinstance(decision, ShareDecision):
            partner = next((candidate for candidate in self.running_jobs if candidate.job_id == decision.partner_job_id), None)
            if partner is None:
                return
            xi_job, xi_partner = self.interference_model(job, partner, decision.batch_size)
            self.cluster.assign_shared(
                job,
                partner,
                decision.gpu_ids,
                decision.batch_size,
                decision.partner_batch_size,
                xi_job,
                xi_partner,
                start_time=self.wall_time,
            )
            partner_to_reschedule = partner
        else:
            return

        job.mark_started(self.wall_time)
        self.running_jobs.append(job)
        self._schedule_completion(job)
        if partner_to_reschedule is not None:
            self._schedule_completion(partner_to_reschedule)

    def _schedule_completion(self, job: DDLJob) -> None:
        completion_time = self.wall_time + job.remaining_iters() * job.get_iteration_time(job.sub_batch_size, job.xi_self)
        version = int(getattr(job, "completion_event_version", 0)) + 1
        setattr(job, "completion_event_version", version)
        self.timeline.push(completion_time, CompletionEvent(job_id=job.job_id, version=version))

    def _restore_partner_after_completion(self, partner: Optional[DDLJob]) -> None:
        if partner is None or partner.completion_time >= 0:
            return

        partner.advance_progress(self.wall_time)
        partner.sharing_partner = None
        partner.sub_batch_size = None
        partner.xi_self = 1.0
        partner.xi_partner = 1.0
        partner.last_update_time = self.wall_time
        self._schedule_completion(partner)

    def _decision_feasible(self, job: DDLJob, decision: object) -> bool:
        if isinstance(decision, SoloDecision):
            if len(decision.gpu_ids) < job.num_gpus:
                return False
            return all(self.cluster.get_gpu(gpu_id).is_free() for gpu_id in decision.gpu_ids)

        if isinstance(decision, ShareDecision):
            partner = next((candidate for candidate in self.running_jobs if candidate.job_id == decision.partner_job_id), None)
            if partner is None:
                return False
            if len(decision.gpu_ids) < job.num_gpus:
                return False
            for gpu_id in decision.gpu_ids:
                gpu = self.cluster.get_gpu(gpu_id)
                if gpu.job1 is not partner or gpu.job2 is not None:
                    return False
            return True

        return False

    def _preempt_job(self, job: DDLJob) -> None:
        if job not in self.running_jobs:
            return

        partner = job.sharing_partner
        job.advance_progress(self.wall_time)

        version = int(getattr(job, "completion_event_version", 0)) + 1
        setattr(job, "completion_event_version", version)

        self.running_jobs.remove(job)
        self.cluster.release_job(job)
        job.last_update_time = -1.0
        job.preempt_count += 1
        self.pending_jobs.append(job)

        self._restore_partner_after_completion(partner)

    def _apply_scheduler(self) -> None:
        if not self.pending_jobs and not self.running_jobs:
            return
        scheduler = self.scheduler or schedule
        while True:
            for job in self.running_jobs:
                job.advance_progress(self.wall_time)
                
            decisions = scheduler(self.pending_jobs, self.cluster, self.interference_model, current_time=self.wall_time)
            changed_any = False
            
            for job in list(self.running_jobs):
                decision = decisions.get(job.job_id)
                if isinstance(decision, PreemptDecision):
                    self._preempt_job(job)
                    changed_any = True
            
            for job in list(self.pending_jobs):
                decision = decisions.get(job.job_id)
                if decision is None or isinstance(decision, PreemptDecision):
                    continue
                if not self._decision_feasible(job, decision):
                    continue
                self.pending_jobs.remove(job)
                self._start_job(job, decision)
                changed_any = True
                
            if not changed_any:
                break

    def step(self, action=None):
        t0 = self.wall_time
        if action is not None:
            if isinstance(action, dict):
                for job_id, decision in action.items():
                    if isinstance(decision, PreemptDecision):
                        running = next((j for j in self.running_jobs if j.job_id == job_id), None)
                        if running is not None:
                            self._preempt_job(running)
                        continue
                    job = next((candidate for candidate in self.pending_jobs if candidate.job_id == job_id), None)
                    if job is None:
                        continue
                    self.pending_jobs.remove(job)
                    self._start_job(job, decision)
            else:
                self._apply_scheduler()
        else:
            self._apply_scheduler()

        reward = 0.0
        done = False

        while len(self.timeline) > 0:
            next_time, event = self.timeline.pop()
            self.wall_time = float(next_time)
            if self.wall_time > self.max_time:
                done = True
                break

            if isinstance(event, tuple) and event[0] == "arrival":
                job = next((candidate for candidate in self.jobs if candidate.job_id == event[1]), None)
                if job is not None:
                    self.pending_jobs.append(job)
                    if self.auto_schedule_events:
                        self._apply_scheduler()
                    break

            if isinstance(event, TickEvent):
                if self.tick_interval is not None:
                    self.timeline.push(self.wall_time + self.tick_interval, TickEvent())
                if self.auto_schedule_events:
                    self._apply_scheduler()
                break

            if isinstance(event, CompletionEvent):
                job = next((candidate for candidate in self.running_jobs if candidate.job_id == event.job_id), None)
                if job is None:
                    continue
                if event.version != int(getattr(job, "completion_event_version", 0)):
                    continue
                partner = job.sharing_partner
                job.advance_progress(self.wall_time)
                self.running_jobs.remove(job)
                self.cluster.release_job(job)
                self._restore_partner_after_completion(partner)
                job.mark_completed(self.wall_time)
                self.finished_jobs.append(job)
                reward -= job.completion_time - job.arrival_time
                if self.auto_schedule_events:
                    self._apply_scheduler()
                break

        if len(self.finished_jobs) == len(self.jobs):
            done = True

        self._last_dt = self.wall_time - t0
        return self.observe(), reward, done
