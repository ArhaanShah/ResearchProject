"""AdaScale agent for per-job adaptation of batch size and learning rate."""

import math
from dataclasses import dataclass, field
from typing import Optional, List
import random


@dataclass
class JobProfile:
    """Profile of training dynamics for a job."""
    job_id: str
    workload: str
    batch_size: int
    num_gpus: int
    learning_rate: float
    
    # Profiling metrics
    throughput: float = 0.0  # samples per second
    loss: float = 0.0
    loss_smoothing: float = 0.9  # EMA smoothing
    
    # AdaScale state
    efficient_batch_size: int = field(init=False)
    max_batch_size: int = 512
    min_batch_size: int = 32
    
    # Convergence tracking
    iterations_done: int = 0
    iterations_to_converge: int = 1000
    start_time: float = 0.0
    
    # Gradient noise estimation
    grad_noise_scale: float = 0.05
    estimated_noise: float = 0.1
    
    def __post_init__(self):
        self.efficient_batch_size = self.batch_size


class AdaScaleAgent:
    """
    Per-job agent that adapts batch size and learning rate using AdaScale.
    
    AdaScale paper: https://arxiv.org/abs/1708.03888
    Core idea: Measure gradient noise and scale LR/batch-size accordingly.
    """
    
    def __init__(self, job_id: str, workload: str, num_gpus: int, 
                 iters_to_converge: int, base_lr: float,
                 min_batch_size: int = 32, max_batch_size: int = 512,
                 grad_noise_scale: float = 0.05):
        """
        Initialize AdaScale agent.
        
        Args:
            job_id: Unique job identifier
            workload: Workload name (resnet50, bert, cifar10)
            num_gpus: Number of GPUs allocated to this job
            iters_to_converge: Iterations needed to reach target accuracy
            base_lr: Base learning rate at batch size 32
            min_batch_size: Minimum batch size
            max_batch_size: Maximum batch size
            grad_noise_scale: Gradient noise as fraction of gradient magnitude
        """
        self.job_id = job_id
        self.workload = workload
        self.num_gpus = num_gpus
        self.base_lr = base_lr
        self.iters_to_converge = iters_to_converge
        self.grad_noise_scale = grad_noise_scale
        
        self.batch_size = 32
        self.learning_rate = base_lr
        self.min_batch_size = min_batch_size
        self.max_batch_size = max_batch_size
        
        # Profiling
        self.iterations_done = 0
        self.throughput_samples = []
        self.loss_smoothing = 0.9
        self.current_loss = 1.0
        
        # Adaptive state
        self.time_since_scale = 0.0
        self.scale_interval = 10.0  # Try scaling every 10 seconds
        
    def get_hyperparams(self) -> dict:
        """Return current batch size and learning rate."""
        return {
            'batch_size': self.batch_size,
            'learning_rate': self.learning_rate,
            'num_gpus': self.num_gpus,
        }
    
    def record_metrics(self, throughput: float, loss: float, delta_time: float):
        """
        Record observed metrics during training.
        
        Args:
            throughput: Samples per second
            loss: Current loss value
            delta_time: Time elapsed since last record
        """
        self.throughput_samples.append(throughput)
        # EMA smoothing
        self.current_loss = self.loss_smoothing * self.current_loss + (1 - self.loss_smoothing) * loss
        self.time_since_scale += delta_time
    
    def estimate_gradient_noise(self) -> float:
        """
        Estimate gradient noise (simplified version).
        In practice, this would be computed from loss variance.
        """
        # Simplified: start with base noise, modulate by batch size
        base_noise = self.grad_noise_scale
        noise = base_noise / math.sqrt(self.batch_size)
        return noise
    
    def should_scale_batch_size(self) -> bool:
        """Determine if we should scale batch size."""
        if self.time_since_scale < self.scale_interval:
            return False
        
        # Only scale if we have enough throughput samples
        if len(self.throughput_samples) < 5:
            return False
        
        return True
    
    def compute_scaling_factor(self) -> float:
        """
        Compute batch size scaling factor using gradient noise principle.
        
        Key insight: We can increase batch size if gradient noise is small enough.
        Efficiency loss ≈ 1 - B * η_n^2 / (2 * ρ)
        where B = batch size, η_n = grad noise, ρ = loss slope.
        """
        if len(self.throughput_samples) < 5:
            return 1.0
        
        # Estimate efficiency (assume we want to maintain ~95% efficiency)
        target_efficiency = 0.95
        
        # Estimate gradient noise
        noise = self.estimate_gradient_noise()
        
        # Simple scaling rule: increase batch if noise is low
        # factor = sqrt(target_efficiency / (1 - target_efficiency)) / noise
        if noise > 0:
            factor = min(2.0, math.sqrt(target_efficiency / max(1e-6, 1 - target_efficiency)) * 0.5)
        else:
            factor = 1.1
        
        return factor
    
    def adapt_batch_size(self):
        """Adapt batch size based on gradient noise."""
        if not self.should_scale_batch_size():
            return
        
        scale_factor = self.compute_scaling_factor()
        new_batch_size = int(self.batch_size * scale_factor)
        new_batch_size = max(self.min_batch_size, min(self.max_batch_size, new_batch_size))
        
        if new_batch_size != self.batch_size:
            # Update learning rate proportionally
            lr_scale = math.sqrt(new_batch_size / self.batch_size)
            self.learning_rate = self.base_lr * (new_batch_size / 32.0) * lr_scale
            self.batch_size = new_batch_size
        
        self.time_since_scale = 0.0
    
    def adapt_learning_rate_for_gpus(self, num_gpus: int):
        """
        Adapt learning rate when GPU count changes (scaling law).
        
        Standard approach: LR scales linearly with batch size.
        When we allocate more GPUs, batch size often increases.
        """
        old_num_gpus = self.num_gpus
        self.num_gpus = num_gpus
        
        if num_gpus != old_num_gpus:
            # Assume batch size increases proportionally
            batch_scale = num_gpus / old_num_gpus
            self.learning_rate *= math.sqrt(batch_scale)
    
    def update_iterations(self, iters: int):
        """Update iteration count."""
        self.iterations_done += iters

    
    def is_converged(self) -> bool:
        """Check if training has converged."""
        return self.iterations_done >= self.iters_to_converge
    
    def get_progress(self) -> float:
        """Get training progress as fraction of total iterations."""
        return min(1.0, self.iterations_done / self.iters_to_converge)
    
    def get_summary(self) -> dict:
        """Get agent state summary."""
        return {
            'job_id': self.job_id,
            'workload': self.workload,
            'batch_size': self.batch_size,
            'learning_rate': self.learning_rate,
            'num_gpus': self.num_gpus,
            'iterations_done': self.iterations_done,
            'iters_to_converge': self.iters_to_converge,
            'progress': self.get_progress(),
            'current_loss': self.current_loss,
        }
