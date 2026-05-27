"""Pollux scheduler for GPU allocation and goodput optimization."""

import heapq
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from pollux_agent import AdaScaleAgent


@dataclass
class JobState:
    """State of a job in the cluster."""
    job_id: str
    workload: str
    agent: AdaScaleAgent
    num_gpus: int
    arrival_time: float
    start_time: Optional[float] = None
    completion_time: Optional[float] = None
    status: str = 'queued'  # queued, running, completed
    


class PolluxSched:
    """
    Central Pollux scheduler that allocates GPUs to maximize cluster goodput.
    
    Core algorithm:
    1. Measure job efficiency as a function of GPU allocation
    2. Model convergence time for each (job, GPU) pair
    3. Solve allocation problem to maximize sum of goodputs
    """
    
    def __init__(self, num_gpus: int = 8, scheduler_interval: float = 30.0):
        """
        Initialize Pollux scheduler.
        
        Args:
            num_gpus: Total number of GPUs in cluster
            scheduler_interval: Seconds between scheduling decisions
        """
        self.num_gpus = num_gpus
        self.scheduler_interval = scheduler_interval
        
        self.jobs: Dict[str, JobState] = {}
        self.gpu_allocation: Dict[str, int] = {}  # job_id -> num_gpus
        self.last_schedule_time: float = 0.0
        
        # Profiling data: (job_id, num_gpus) -> (throughput, efficiency)
        self.profiles: Dict[Tuple[str, int], Tuple[float, float]] = {}
        
        # Goodput tracking
        self.cluster_goodput_history: List[Tuple[float, float]] = []
    
    def register_job(self, job_id: str, workload: str, agent: AdaScaleAgent, 
                    arrival_time: float, min_gpus: int = 1, max_gpus: int = 4):
        """Register a new job."""
        job = JobState(
            job_id=job_id,
            workload=workload,
            agent=agent,
            num_gpus=0,
            arrival_time=arrival_time,
        )
        self.jobs[job_id] = job
        self.gpu_allocation[job_id] = 0
    
    def allocate_gpus(self, current_time: float):
        """
        Main scheduling decision: allocate GPUs to jobs.
        
        Greedy algorithm:
        1. Sort jobs by priority (oldest first, among running)
        2. Profile each job at different GPU counts
        3. Allocate greedily to maximize marginal goodput improvement
        """
        # Get jobs that are queued or running
        active_jobs = [
            (job_id, job) for job_id, job in self.jobs.items()
            if job.status in ['queued', 'running']
        ]
        
        if not active_jobs:
            return
        
        # Deallocate all running jobs first (we'll reallocate)
        for job_id in self.gpu_allocation:
            if self.gpu_allocation[job_id] > 0:
                self.gpu_allocation[job_id] = 0
        
        available_gpus = self.num_gpus
        
        # Sort by arrival time (FIFO priority)
        active_jobs.sort(key=lambda x: x[1].arrival_time)
        
        # Allocate greedily
        allocations = {}
        
        for job_id, job in active_jobs:
            # Find best allocation for this job (1 to max GPU count)
            best_gpus = 1
            best_goodput_gain = 0.0
            
            for num_gpus in range(1, min(5, available_gpus + 1)):
                gain = self._estimate_goodput_gain(job, num_gpus)
                if gain > best_goodput_gain:
                    best_goodput_gain = gain
                    best_gpus = num_gpus
            
            if best_gpus <= available_gpus:
                allocations[job_id] = best_gpus
                available_gpus -= best_gpus
            else:
                # Not enough GPUs, try smaller counts
                for num_gpus in range(min(4, available_gpus), 0, -1):
                    allocations[job_id] = num_gpus
                    available_gpus -= num_gpus
                    break
        
        # Apply allocations
        for job_id, num_gpus in allocations.items():
            self.gpu_allocation[job_id] = num_gpus
            job = self.jobs[job_id]
            job.num_gpus = num_gpus  # Sync num_gpus
            if job.status == 'queued':
                job.status = 'running'
                job.start_time = current_time
            # Update agent's GPU count
            job.agent.adapt_learning_rate_for_gpus(num_gpus)
    
    def _estimate_goodput_gain(self, job: JobState, num_gpus: int) -> float:
        """
        Estimate goodput (samples/sec) for allocating num_gpus to this job.
        
        Goodput = samples_per_second / (1 - efficiency_loss_factor)
        Efficiency loss accounts for noise and convergence speed.
        """
        if num_gpus == 0:
            return 0.0
        
        # Model throughput scaling
        workload = job.workload
        
        # Base throughput models (samples/sec at 1 GPU)
        base_rates = {
            'resnet50': 100,
            'bert': 50,
            'cifar10': 200,
        }
        
        scaling = {
            'resnet50': {'exp': 0.95, 'overhead': 0.01},
            'bert': {'exp': 0.90, 'overhead': 0.02},
            'cifar10': {'exp': 0.98, 'overhead': 0.005},
        }
        
        base_rate = base_rates.get(workload, 100)
        scale_params = scaling.get(workload, {'exp': 0.95, 'overhead': 0.01})
        
        # Throughput with multiple GPUs (sublinear)
        exp = scale_params['exp']
        overhead = scale_params['overhead']
        throughput = base_rate * (num_gpus ** exp - overhead * num_gpus)
        
        # Efficiency factor (for goodput accounting)
        # Simplified: assume 95% efficiency at batch size 32, degrades with larger batches
        batch_size = job.agent.batch_size
        efficiency = max(0.5, 1.0 - (batch_size - 32) * 0.001)
        
        goodput = throughput * efficiency
        return goodput
    
    def record_profile(self, job_id: str, num_gpus: int, throughput: float, efficiency: float):
        """Record profiling data for a job."""
        self.profiles[(job_id, num_gpus)] = (throughput, efficiency)
    
    def get_job_status(self, job_id: str) -> Optional[JobState]:
        """Get status of a job."""
        return self.jobs.get(job_id)
    
    def mark_job_complete(self, job_id: str, completion_time: float):
        """Mark a job as completed."""
        if job_id in self.jobs:
            self.jobs[job_id].status = 'completed'
            self.jobs[job_id].completion_time = completion_time
            self.gpu_allocation[job_id] = 0
    
    def get_cluster_goodput(self) -> float:
        """Compute current cluster goodput (total samples/sec)."""
        total_goodput = 0.0
        
        for job_id, num_gpus in self.gpu_allocation.items():
            if num_gpus > 0 and job_id in self.jobs:
                job = self.jobs[job_id]
                goodput = self._estimate_goodput_gain(job, num_gpus)
                total_goodput += goodput
        
        return total_goodput
    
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
            'cluster_goodput': self.get_cluster_goodput(),
        }
