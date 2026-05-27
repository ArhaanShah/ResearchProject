"""Cluster simulator for FIFO baseline."""

import random
import heapq
from dataclasses import dataclass, field
from typing import Dict, Optional, List, Tuple
from pollux_baseline_fifo import FIFOScheduler
from pollux_agent import AdaScaleAgent


@dataclass
class Event:
    """Simulation event."""
    time: float
    event_type: str
    job_id: Optional[str] = None
    data: Optional[dict] = field(default_factory=dict)
    
    def __lt__(self, other):
        if self.time != other.time:
            return self.time < other.time
        return self.event_type < other.event_type


class ClusterSimulatorFIFO:
    """Simulator for FIFO baseline scheduler."""
    
    def __init__(self, num_gpus: int = 8, gpus_per_job: int = 2):
        """Initialize simulator."""
        self.scheduler = FIFOScheduler(num_gpus, gpus_per_job)
        self.current_time = 0.0
        self.event_queue: List[Event] = []
        self.job_counter = 0
        
        self.job_workloads: Dict[str, str] = {}
        self.job_start_times: Dict[str, float] = {}
        self.job_completion_times: Dict[str, float] = {}
        self.samples_completed: Dict[str, float] = {}
    
    def add_job_arrival_event(self, arrival_time: float, workload: str):
        """Schedule a job arrival."""
        event = Event(
            time=arrival_time,
            event_type='job_arrival',
            data={'workload': workload}
        )
        heapq.heappush(self.event_queue, event)
    
    def _create_agent(self, workload: str, job_id: str) -> AdaScaleAgent:
        """Create an agent for a workload."""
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
    
    def _handle_job_arrival(self, workload: str):
        """Handle job arrival."""
        self.job_counter += 1
        job_id = f"job_{self.job_counter}"
        
        agent = self._create_agent(workload, job_id)
        
        self.scheduler.register_job(job_id, workload, agent, self.current_time)
        
        self.job_workloads[job_id] = workload
        self.job_start_times[job_id] = self.current_time
        self.samples_completed[job_id] = 0.0
        
        # Try to allocate GPUs immediately
        self.scheduler.allocate_gpus(self.current_time)
        
        # Schedule first progress event
        self._schedule_progress_event(job_id, self.current_time + 0.5)
    
    def _schedule_progress_event(self, job_id: str, time: float):
        """Schedule job progress event."""
        event = Event(
            time=time,
            event_type='job_progress',
            job_id=job_id,
        )
        heapq.heappush(self.event_queue, event)
    
    def _handle_job_progress(self, job_id: str):
        """Handle job progress."""
        if job_id not in self.job_workloads:
            return
        
        job_state = self.scheduler.get_job_status(job_id)
        num_gpus = job_state.num_gpus if job_state else 0
        
        if num_gpus == 0:
            self._schedule_progress_event(job_id, self.current_time + 1.0)
            return
        
        workload = self.job_workloads[job_id]
        agent = job_state.agent
        
        if agent.is_converged():
            self.scheduler.mark_job_complete(job_id, self.current_time)
            self.job_completion_times[job_id] = self.current_time
            return
        
        # Simulate training progress
        throughput = self._compute_throughput(workload, num_gpus)
        batch_size = agent.batch_size
        
        delta_t = 1.0
        samples = throughput * delta_t
        iters = samples / batch_size
        
        if agent:
            loss = agent.current_loss * (1.0 - 0.01)
            agent.record_metrics(throughput, loss, delta_t)
            agent.adapt_batch_size()
            agent.update_iterations(int(iters))
            self.samples_completed[job_id] += samples
        
        self._schedule_progress_event(job_id, self.current_time + 1.0)
    
    def _compute_throughput(self, workload: str, num_gpus: int) -> float:
        """Compute throughput with given GPU count."""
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
        
        exp = scale_params['exp']
        overhead = scale_params['overhead']
        throughput = base_rate * (num_gpus ** exp - overhead * num_gpus)
        
        return max(1.0, throughput)
    
    def generate_job_arrivals(self, total_time: float, lambda_rate: float):
        """Generate Poisson job arrivals."""
        workloads = ['resnet50', 'bert', 'cifar10']
        current_time = 0.0
        
        while current_time < total_time:
            inter_arrival = random.expovariate(lambda_rate)
            current_time += inter_arrival
            
            if current_time < total_time:
                workload = random.choice(workloads)
                self.add_job_arrival_event(current_time, workload)
    
    def _handle_scheduler_decision(self):
        """Handle scheduler decision."""
        self.scheduler.allocate_gpus(self.current_time)
    
    def simulate(self, total_time: float, lambda_rate: float = 1.0/600.0) -> dict:
        """Run simulation."""
        self.generate_job_arrivals(total_time, lambda_rate)
        
        # Add scheduler decision events every 30 seconds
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
                self._handle_job_arrival(event.data['workload'])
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
