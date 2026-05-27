"""RL-based cluster simulator with learning."""

import random
import heapq
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Optional, List
from pollux_agent import AdaScaleAgent
from pollux_ppo_agent import PPOAllocationPolicy, AllocationState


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


class ClusterSimulatorRL:
    """Cluster simulator with RL-based scheduler."""

    def __init__(self, num_gpus: int = 8, policy: Optional[PPOAllocationPolicy] = None):
        """Initialize simulator with RL policy."""
        self.num_gpus = num_gpus
        self.policy = policy or PPOAllocationPolicy()
        self.current_time = 0.0
        self.event_queue: List[Event] = []
        self.job_counter = 0
        
        self.jobs: Dict[str, dict] = {}  # job_id -> job info
        self.gpu_allocation: Dict[str, int] = {}
        self.job_workloads: Dict[str, str] = {}
        self.job_start_times: Dict[str, float] = {}
        self.job_completion_times: Dict[str, float] = {}
        self.samples_completed: Dict[str, float] = {}
        
        # RL tracking
        self.last_jct_mean = 0.0
        self.episode_rewards = []
    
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
        
        self.jobs[job_id] = {
            'agent': agent,
            'status': 'queued',
            'workload': workload,
            'arrival_time': self.current_time,
            'start_time': None,
        }
        
        self.job_workloads[job_id] = workload
        self.job_start_times[job_id] = self.current_time
        self.samples_completed[job_id] = 0.0
        self.gpu_allocation[job_id] = 0
        
        # Try to allocate immediately
        self._allocate_gpus_rl()
        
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
    
    def _allocate_gpus_rl(self):
        """Use RL policy to allocate GPUs."""
        # Build state
        active_jobs = [
            jid for jid, job in self.jobs.items()
            if job['status'] in ['queued', 'running']
        ]
        
        if not active_jobs:
            return
        
        # Create state vector
        num_active = len(active_jobs)
        available = self.num_gpus - sum(self.gpu_allocation[jid] for jid in self.jobs if self.gpu_allocation[jid] > 0)
        gpu_avail_frac = available / self.num_gpus
        
        job_ages = np.array([
            self.current_time - self.jobs[jid]['arrival_time']
            for jid in active_jobs
        ])
        
        job_progresses = np.array([
            self.jobs[jid]['agent'].get_progress()
            for jid in active_jobs
        ])
        
        # Map workload names to types
        workload_map = {'resnet50': 0, 'bert': 1, 'cifar10': 2}
        job_types = np.array([
            workload_map.get(self.jobs[jid]['workload'], 0)
            for jid in active_jobs
        ])
        
        state = AllocationState(
            num_active_jobs=num_active,
            gpu_availability=gpu_avail_frac,
            job_ages=job_ages,
            job_progresses=job_progresses,
            job_workload_types=job_types,
        )
        
        # Get allocations from policy
        allocation_probs = self.policy.get_allocation_distribution(state, num_active, available)
        
        # Deallocate all first
        for jid in self.gpu_allocation:
            self.gpu_allocation[jid] = 0
        
        # Apply new allocations
        for i, job_id in enumerate(active_jobs):
            num_gpus = allocation_probs.get(i, 0)
            if num_gpus > 0 and available >= num_gpus:
                self.gpu_allocation[job_id] = num_gpus
                self.jobs[job_id]['agent'].adapt_learning_rate_for_gpus(num_gpus)
                
                if self.jobs[job_id]['status'] == 'queued':
                    self.jobs[job_id]['status'] = 'running'
                    self.jobs[job_id]['start_time'] = self.current_time
                
                available -= num_gpus
    
    def _handle_job_progress(self, job_id: str):
        """Handle job training progress."""
        if job_id not in self.job_workloads:
            return
        
        job = self.jobs[job_id]
        num_gpus = self.gpu_allocation[job_id]
        
        if num_gpus == 0:
            self._schedule_progress_event(job_id, self.current_time + 1.0)
            return
        
        agent = job['agent']
        
        if agent.is_converged():
            job['status'] = 'completed'
            self.job_completion_times[job_id] = self.current_time
            return
        
        # Compute throughput
        workload = job['workload']
        throughput = self._compute_throughput(workload, num_gpus)
        batch_size = agent.batch_size
        
        delta_t = 1.0
        samples = throughput * delta_t
        iters = samples / batch_size
        
        # Update agent
        loss = agent.current_loss * (1.0 - 0.01)
        agent.record_metrics(throughput, loss, delta_t)
        agent.adapt_batch_size()
        agent.update_iterations(int(iters))
        self.samples_completed[job_id] += samples
        
        # Schedule next progress
        self._schedule_progress_event(job_id, self.current_time + 1.0)
    
    def _compute_throughput(self, workload: str, num_gpus: int) -> float:
        """Compute training throughput."""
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
        """Handle scheduler decision (reallocate GPUs)."""
        self._allocate_gpus_rl()
    
    def simulate(self, total_time: float, lambda_rate: float = 1.0/600.0) -> dict:
        """Run simulation and return results."""
        self.generate_job_arrivals(total_time, lambda_rate)

        scheduler_time = 30.0
        while scheduler_time < total_time:
            event = Event(
                time=scheduler_time,
                event_type='scheduler_decision',
            )
            heapq.heappush(self.event_queue, event)
            scheduler_time += 30.0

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

        jct_values = [
            self.job_completion_times[jid] - self.job_start_times[jid]
            for jid in self.job_completion_times
        ]

        avg_jct = np.mean(jct_values) if jct_values else 0.0

        results = {
            'total_jobs': len(self.job_completion_times),
            'completed_jobs': len(self.job_completion_times),
            'jct_values': jct_values,
            'avg_jct': avg_jct,
            'total_samples': sum(self.samples_completed.values()),
            'cluster_goodput': sum(self.samples_completed.values()) / total_time if total_time > 0 else 0,
        }

        if jct_values:
            reward = -avg_jct
            self.episode_rewards.append(reward)
            self.last_jct_mean = avg_jct

            if hasattr(self.policy, 'set_episode_reward'):
                self.policy.set_episode_reward(reward)
            if hasattr(self.policy, 'trajectory') and hasattr(self.policy.trajectory, 'rewards') and len(self.policy.trajectory.rewards) > 0:
                all_zero = all(r == 0.0 for r in self.policy.trajectory.rewards)
                if all_zero:
                    self.policy.trajectory.rewards = [reward] * len(self.policy.trajectory.rewards)

        return results


RLClusterSimulator = ClusterSimulatorRL
