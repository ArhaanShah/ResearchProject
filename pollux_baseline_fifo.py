"""FIFO baseline scheduler for comparison with Pollux."""

import math
from dataclasses import dataclass
from typing import Dict, Optional
from pollux_agent import AdaScaleAgent


@dataclass
class JobStateStatic:
    """State of a job in static scheduling."""
    job_id: str
    workload: str
    agent: AdaScaleAgent
    num_gpus: int
    arrival_time: float
    start_time: Optional[float] = None
    completion_time: Optional[float] = None
    status: str = 'queued'  # queued, running, completed


class FIFOScheduler:
    """
    Simple FIFO scheduler with static resource allocation.
    
    Baseline: Allocate fixed GPUs to jobs in FIFO order.
    Each job gets up to 4 GPUs, jobs run sequentially or in parallel
    until GPU budget is exhausted.
    """
    
    def __init__(self, num_gpus: int = 8, gpus_per_job: int = 2):
        """
        Initialize FIFO scheduler.
        
        Args:
            num_gpus: Total GPUs in cluster
            gpus_per_job: Fixed GPUs to allocate per job
        """
        self.num_gpus = num_gpus
        self.gpus_per_job = min(gpus_per_job, num_gpus)
        
        self.jobs: Dict[str, JobStateStatic] = {}
        self.gpu_allocation: Dict[str, int] = {}
        self.job_queue = []  # Queue of job_ids
    
    def register_job(self, job_id: str, workload: str, agent: AdaScaleAgent, 
                    arrival_time: float):
        """Register a new job."""
        job = JobStateStatic(
            job_id=job_id,
            workload=workload,
            agent=agent,
            num_gpus=0,
            arrival_time=arrival_time,
        )
        self.jobs[job_id] = job
        self.gpu_allocation[job_id] = 0
        self.job_queue.append(job_id)
    
    def allocate_gpus(self, current_time: float):
        """
        Simple FIFO allocation: process jobs in order, allocate fixed GPU count.
        """
        # Count currently allocated GPUs
        allocated = sum(self.gpu_allocation[jid] for jid in self.jobs if jid in self.gpu_allocation)
        available_gpus = self.num_gpus - allocated
        
        # Find jobs that are queued and assign GPUs
        for job_id in self.job_queue:
            if job_id in self.jobs:
                job = self.jobs[job_id]
                if job.status == 'queued' and self.gpu_allocation[job_id] == 0:
                    if available_gpus >= self.gpus_per_job:
                        # Allocate GPUs to this job
                        self.gpu_allocation[job_id] = self.gpus_per_job
                        job.num_gpus = self.gpus_per_job  # Update job state
                        job.status = 'running'
                        job.start_time = current_time
                        
                        # Update agent's GPU count
                        job.agent.adapt_learning_rate_for_gpus(self.gpus_per_job)
                        
                        available_gpus -= self.gpus_per_job
    
    def get_job_status(self, job_id: str) -> Optional[JobStateStatic]:
        """Get status of a job."""
        return self.jobs.get(job_id)
    
    def mark_job_complete(self, job_id: str, completion_time: float):
        """Mark a job as completed and free its GPUs."""
        if job_id in self.jobs:
            self.jobs[job_id].status = 'completed'
            self.jobs[job_id].completion_time = completion_time
            self.gpu_allocation[job_id] = 0
    
    def get_cluster_utilization(self) -> float:
        """Get current GPU utilization."""
        allocated = sum(self.gpu_allocation[jid] for jid in self.jobs)
        return allocated / self.num_gpus if self.num_gpus > 0 else 0.0
    
    def get_summary(self) -> dict:
        """Get scheduler state summary."""
        running = sum(1 for job in self.jobs.values() if job.status == 'running')
        queued = sum(1 for job in self.jobs.values() if job.status == 'queued')
        completed = sum(1 for job in self.jobs.values() if job.status == 'completed')
        
        return {
            'total_jobs': len(self.jobs),
            'running': running,
            'queued': queued,
            'completed': completed,
            'utilization': self.get_cluster_utilization(),
        }
