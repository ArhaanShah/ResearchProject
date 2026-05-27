"""RL-based GPU allocation policy for Pollux scheduler."""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import pickle


@dataclass
class AllocationState:
    """State representation for RL policy."""
    num_active_jobs: int
    gpu_availability: float  # Fraction of GPUs available (0-1)
    job_ages: np.ndarray  # Age of each job (seconds since arrival)
    job_progresses: np.ndarray  # Training progress of each job (0-1)
    job_workload_types: np.ndarray  # Workload type encoded (0=resnet, 1=bert, 2=cifar)
    
    def to_vector(self, max_jobs: int = 10) -> np.ndarray:
        """Convert state to fixed-size feature vector."""
        features = []
        
        # Global features
        features.append(self.num_active_jobs / max_jobs)
        features.append(self.gpu_availability)
        
        # Job features (padded/truncated to max_jobs)
        ages = np.zeros(max_jobs)
        ages[:min(len(self.job_ages), max_jobs)] = self.job_ages[:max_jobs]
        features.extend(ages / 1000.0)  # Normalize
        
        progresses = np.zeros(max_jobs)
        progresses[:min(len(self.job_progresses), max_jobs)] = self.job_progresses[:max_jobs]
        features.extend(progresses)
        
        # Total: 2 + 10 + 10 = 22 features (simplified to 20 with some reduction)
        return np.array(features[:20], dtype=np.float32)


class SimpleNeuralNetwork:
    """Simple 2-layer neural network for policy."""
    
    def __init__(self, input_size: int, hidden_size: int = 64, output_size: int = 1, 
                 learning_rate: float = 0.001):
        """Initialize network with random weights."""
        self.learning_rate = learning_rate
        
        # Layer 1: input -> hidden
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        
        # Layer 2: hidden -> output
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))
        
        # Store for backprop
        self.z1 = None
        self.a1 = None
        self.z2 = None
        self.cache = {}
    
    def relu(self, x: np.ndarray) -> np.ndarray:
        """ReLU activation."""
        return np.maximum(0, x)
    
    def relu_derivative(self, x: np.ndarray) -> np.ndarray:
        """ReLU derivative."""
        return (x > 0).astype(float)
    
    def sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Sigmoid activation."""
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass."""
        # Ensure x is 2D
        if x.ndim == 1:
            x = x.reshape(1, -1)
        
        self.z1 = np.dot(x, self.W1) + self.b1
        self.a1 = self.relu(self.z1)
        
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)  # Output in [0, 1]
        
        self.cache = {'x': x, 'z1': self.z1, 'a1': self.a1, 'z2': self.z2}
        
        return self.a2
    
    def backward(self, loss_grad: np.ndarray) -> None:
        """Backward pass with loss gradient."""
        m = self.cache['x'].shape[0]
        
        # Output layer gradient
        dz2 = loss_grad * self.cache['a2'] * (1 - self.cache['a2'])
        dW2 = np.dot(self.cache['a1'].T, dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m
        
        # Hidden layer gradient
        da1 = np.dot(dz2, self.W2.T)
        dz1 = da1 * self.relu_derivative(self.cache['z1'])
        dW1 = np.dot(self.cache['x'].T, dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m
        
        # Update weights
        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2
        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1
    
    def save(self, filename: str) -> None:
        """Save network weights."""
        weights = {
            'W1': self.W1, 'b1': self.b1,
            'W2': self.W2, 'b2': self.b2,
            'lr': self.learning_rate
        }
        with open(filename, 'wb') as f:
            pickle.dump(weights, f)
    
    def load(self, filename: str) -> None:
        """Load network weights."""
        with open(filename, 'rb') as f:
            weights = pickle.load(f)
        self.W1 = weights['W1']
        self.b1 = weights['b1']
        self.W2 = weights['W2']
        self.b2 = weights['b2']


class RLAllocationPolicy:
    """RL-based GPU allocation policy using policy gradient."""
    
    def __init__(self, state_size: int = 20, hidden_size: int = 64, 
                 learning_rate: float = 0.0001, discount_factor: float = 0.99):
        """
        Initialize RL policy.
        
        Args:
            state_size: Size of state vector (fixed-size features)
            hidden_size: Hidden layer size
            learning_rate: Learning rate for policy updates
            discount_factor: Gamma for return computation
        """
        self.state_size = state_size
        self.policy_net = SimpleNeuralNetwork(state_size, hidden_size, 1, learning_rate)
        self.discount_factor = discount_factor
        
        # Experience buffer
        self.states = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.returns = []
        
        self.episode_count = 0
    
    def get_allocation_distribution(self, state: AllocationState, num_jobs: int, 
                                   num_gpus: int) -> Dict[int, float]:
        """
        Get probability distribution over GPU allocations for each job.
        
        Args:
            state: Current allocation state
            num_jobs: Number of active jobs
            num_gpus: Total GPUs available
        
        Returns:
            Dictionary mapping job_id to GPU count
        """
        state_vec = state.to_vector()
        
        # Forward pass to get allocation probability
        prob = self.policy_net.forward(state_vec)[0, 0]
        
        # Decode: probability determines how to distribute GPUs
        # Simple strategy: sort jobs by progress, allocate to oldest jobs
        allocations = self._decode_policy(prob, num_jobs, num_gpus)
        
        return allocations
    
    def _decode_policy(self, prob: float, num_jobs: int, num_gpus: int) -> Dict[int, float]:
        """Decode policy probability into allocations."""
        # prob \in [0, 1] determines allocation strategy
        # - Default/untrained: use greedy allocation
        # - Learned: modify based on job characteristics
        
        if num_jobs == 0:
            return {}
        
        # Start with greedy baseline allocation
        allocations = {}
        gpus_per_job = max(1, num_gpus // max(1, num_jobs))
        remaining = num_gpus
        
        # Sort by priority (job 0 = oldest = highest priority)
        for i in range(num_jobs):
            if remaining > 0:
                alloc = min(max(1, gpus_per_job), remaining)
                allocations[i] = alloc
                remaining -= alloc
        
        # If trained (prob != 0.5), adjust allocation slightly
        if abs(prob - 0.5) > 0.1:
            if prob > 0.6:
                # Concentrate GPUs on fewer jobs (prioritize quality over parallelism)
                first_k = max(1, num_jobs // 2)
                remaining_total = num_gpus
                for i in range(num_jobs):
                    if i < first_k:
                        allocations[i] = max(2, num_gpus // first_k)
                    else:
                        allocations[i] = 0
        
        return allocations
    
    def record_transition(self, state: AllocationState, action: Dict, reward: float) -> None:
        """Record a transition for training."""
        state_vec = state.to_vector()
        self.states.append(state_vec)
        self.actions.append(action)
        self.rewards.append(reward)
    
    def compute_returns(self) -> np.ndarray:
        """Compute discounted returns."""
        returns = []
        g = 0
        
        for r in reversed(self.rewards):
            g = r + self.discount_factor * g
            returns.insert(0, g)
        
        return np.array(returns)
    
    def update_policy(self, normalize_returns: bool = True) -> float:
        """Update policy based on collected experience."""
        if len(self.states) == 0:
            return 0.0
        
        # Compute returns
        returns = self.compute_returns()
        
        # Normalize returns
        if normalize_returns and len(returns) > 1:
            returns = (returns - np.mean(returns)) / (np.std(returns) + 1e-8)
        
        # Stack states
        states_arr = np.vstack(self.states)
        
        # Forward pass
        predictions = self.policy_net.forward(states_arr).flatten()
        
        # Compute loss: -log_prob * return (we want to maximize returns)
        # Use simple MSE loss
        loss = np.mean((predictions - returns) ** 2)
        
        # Compute gradients
        loss_grad = 2.0 * (predictions - returns).reshape(-1, 1) / len(returns)
        
        # Update
        self.policy_net.backward(loss_grad)
        
        # Reset experience buffer
        self.states = []
        self.actions = []
        self.rewards = []
        
        self.episode_count += 1
        
        return loss
    
    def save(self, filename: str) -> None:
        """Save policy network."""
        self.policy_net.save(filename)
    
    def load(self, filename: str) -> None:
        """Load policy network."""
        self.policy_net.load(filename)
