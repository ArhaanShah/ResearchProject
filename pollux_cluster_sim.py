"""Cluster simulator for Pollux scheduler evaluation."""

import random
import math
import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Tuple
from pollux_agent import AdaScaleAgent
from pollux_sched import PolluxSched, JobState


@dataclass
class GPUInfo:
    """GPU information."""
    gpu_id: int
    speed_factor: float = 1.0  # Relative speed (1.0 = base speed)


@dataclass
class Event:
    """Simulation event."""
    time: float
    event_type: str  # 'job_arrival', 'job_progress', 'scheduler_decision', 'profiling'
    job_id: Optional[str] = None
    data: Optional[dict] = field(default_factory=dict)
    
    def __lt__(self, other):
        # For heap queue
        if self.time != other.time:
            return self.time < other.time
        return self.event_type < other.event_type


class ClusterSimulator:
    """
    Simulates a multi-GPU cluster with job arrivals, variable GPU speeds, and delays.
    """
    
    def __init__(self, num_gpus: int = 8, scheduler: Optional[PolluxSched] = None):
        """
        Initialize cluster simulator.
        
        Args:
            num_gpus: Number of GPUs in cluster
            scheduler: PolluxSched instance (or None for FIFO baseline)
        """
        self.num_gpus = num_gpus
        self.scheduler = scheduler
        self.current_time = 0.0
        
        # GPUs with heterogeneous speeds
        self.gpus: Dict[int, GPUInfo] = {}
        for i in range(num_gpus):
            # Introduce small heterogeneity (0.9x to 1.1x)
            speed = 1.0 + random.uniform(-0.1, 0.1)
            self.gpus[i] = GPUInfo(gpu_id=i, speed_factor=speed)
        
        # Jobs
        self.jobs: Dict[str, JobState] = {}
        self.job_counter = 0
        
        # Events
        self.event_queue: List[Event] = []
        
        # Statistics
        self.completed_jobs: List[JobState] = []
        self.job_completion_times: Dict[str, float] = {}
        self.job_start_times: Dict[str, float] = {}
        self.job_workloads: Dict[str, str] = {}
        self.samples_completed: Dict[str, float] = {}
    
    def add_job_arrival_event(self, arrival_time: float, workload: str,
                             agent_kwargs: Optional[dict] = None):
        """Schedule a job arrival event."""
        event = Event(
            time=arrival_time,
            event_type='job_arrival',
            data={'workload': workload, 'agent_kwargs': agent_kwargs or {}}
        )
        heapq.heappush(self.event_queue, event)
    
    def _create_agent(self, workload: str, job_id: str) -> AdaScaleAgent:
        """Create an AdaScale agent for a workload."""
        from pollux_config import WORKLOAD_SPECS
        
        spec = WORKLOAD_SPECS.get(workload, WORKLOAD_SPECS['resnet50'])
        
        agent = AdaScaleAgent(
            job_id=job_id,
            workload=workload,
            num_gpus=1,
            iters_to_converge=spec['iters_to_converge'],
            base_lr=spec['base_lr'],
            min_batch_size=spec['min_batch_size'],
            max_batch_size=spec['max_batch_size'],
            grad_noise_scale=spec['grad_noise_scale'],
        )
        return agent
    
    def _handle_job_arrival(self, workload: str, agent_kwargs: Optional[dict] = None):
        """Handle a job arrival event."""
        self.job_counter += 1
        job_id = f"job_{self.job_counter}"
        
        agent = self._create_agent(workload, job_id)
        
        # Register with scheduler
        if self.scheduler:
            self.scheduler.register_job(
                job_id=job_id,
                workload=workload,
                agent=agent,
                arrival_time=self.current_time,
            )
        
        # Store job info
        self.job_workloads[job_id] = workload
        self.job_start_times[job_id] = self.current_time
        self.samples_completed[job_id] = 0.0
        
        # Try to allocate GPUs immediately
        if self.scheduler:
            self.scheduler.allocate_gpus(self.current_time)
        
        # Schedule first progress event
        self._schedule_progress_event(job_id, self.current_time + 0.5)
    
    def _schedule_progress_event(self, job_id: str, time: float):
        """Schedule a job progress event."""
        event = Event(
            time=time,
            event_type='job_progress',
            job_id=job_id,
        )
        heapq.heappush(self.event_queue, event)
    
    def _handle_job_progress(self, job_id: str):
        """Handle job progress (training step)."""
        if job_id not in self.job_workloads:
            return
        
        # Get job state from scheduler
        job_state = self.scheduler.get_job_status(job_id) if self.scheduler else None
        num_gpus = 1
        
        if job_state:
            num_gpus = job_state.num_gpus
        
        if num_gpus == 0:
            # Job is queued, reschedule later
            self._schedule_progress_event(job_id, self.current_time + 1.0)
            return
        
        workload = self.job_workloads[job_id]
        agent = self.scheduler.jobs[job_id].agent if self.scheduler else None
        
        if not agent or agent.is_converged():
            # Job completed
            if self.scheduler:
                self.scheduler.mark_job_complete(job_id, self.current_time)
            self.job_completion_times[job_id] = self.current_time
            return
        
        # Simulate training progress
        throughput = self._compute_throughput(workload, num_gpus)
        batch_size = agent.batch_size if agent else 32
        
        # Iterations in this step
        delta_t = 1.0  # 1 second step
        samples = throughput * delta_t
        iters = samples / batch_size
        
        # Record metrics and adapt
        if agent:
            loss = agent.current_loss * (1.0 - 0.01)  # Simplified loss decay
            agent.record_metrics(throughput, loss, delta_t)
            agent.adapt_batch_size()
            agent.update_iterations(int(iters))
            self.samples_completed[job_id] += samples
        
        # Schedule next progress event
        self._schedule_progress_event(job_id, self.current_time + 1.0)
    
    def _compute_throughput(self, workload: str, num_gpus: int) -> float:
        """
        Compute training throughput (samples/sec) for a workload with given GPU count.
        
        Models sublinear scaling and GPU heterogeneity.
        """
        # Base rates from config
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
        
        # Throughput with multiple GPUs
        exp = scale_params['exp']
        overhead = scale_params['overhead']
        throughput = base_rate * (num_gpus ** exp - overhead * num_gpus)
        
        # Apply GPU heterogeneity (average speed of allocated GPUs)
        # Simplified: assume first num_gpus are allocated
        gpu_speed = sum(self.gpus[i].speed_factor for i in range(min(num_gpus, self.num_gpus))) / num_gpus
        throughput *= gpu_speed
        
        return max(1.0, throughput)  # At least 1 sample/sec
    
    def _handle_scheduler_decision(self):
        """Handle scheduler decision event."""
        if self.scheduler:
            self.scheduler.allocate_gpus(self.current_time)
    
    def generate_job_arrivals(self, total_time: float, lambda_rate: float):
        """
        Generate job arrivals according to Poisson process.
        
        Args:
            total_time: Total simulation time
            lambda_rate: Arrival rate (jobs per second)
        """
        workloads = ['resnet50', 'bert', 'cifar10']
        current_time = 0.0
        
        while current_time < total_time:
            # Exponential inter-arrival time
            inter_arrival = random.expovariate(lambda_rate)
            current_time += inter_arrival
            
            if current_time < total_time:
                workload = random.choice(workloads)
                self.add_job_arrival_event(current_time, workload)
    
    def simulate(self, total_time: float, lambda_rate: float = 1.0/600.0) -> dict:
        """
        Run cluster simulation.
        
        Args:
            total_time: Total simulation time in seconds
            lambda_rate: Job arrival rate (jobs per second)
        
        Returns:
            Dictionary with simulation results
        """
        # Generate all job arrivals upfront
        self.generate_job_arrivals(total_time, lambda_rate)
        
        # Add scheduler decision events
        scheduler_time = 30.0
        while scheduler_time < total_time:
            event = Event(
                time=scheduler_time,
                event_type='scheduler_decision',
            )
            heapq.heappush(self.event_queue, event)
            scheduler_time += 30.0
        
        # Process events
        while self.event_queue:
            event = heapq.heappop(self.event_queue)
            self.current_time = event.time
            
            if event.time > total_time:
                break
            
            if event.event_type == 'job_arrival':
                self._handle_job_arrival(event.data['workload'], event.data.get('agent_kwargs'))
            elif event.event_type == 'job_progress':
                self._handle_job_progress(event.job_id)
            elif event.event_type == 'scheduler_decision':
                self._handle_scheduler_decision()
        
        # Compile results
        results = {
            'total_jobs': len(self.job_completion_times),
            'completed_jobs': len(self.job_completion_times),
            'completion_times': self.job_completion_times,
            'jct_values': [
                self.job_completion_times[jid] - self.job_start_times[jid]
                for jid in self.job_completion_times
            ],
            'total_samples': sum(self.samples_completed.values()),
            'cluster_goodput': sum(self.samples_completed.values()) / total_time if total_time > 0 else 0,
        }
        
        return results
