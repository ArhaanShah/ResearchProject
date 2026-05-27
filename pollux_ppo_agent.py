"""
PPO-based GPU allocation policy for Pollux scheduler using PyTorch for proper gradient computation.
"""

import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from typing import Dict, List, Tuple


class PPONetwork(nn.Module):
    """Neural network with shared backbone + separate policy/value heads"""

    def __init__(self, state_size: int = 20, hidden_size: int = 128):
        super().__init__()
        self.state_size = state_size
        self.hidden_size = hidden_size

        self.shared = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        self.policy_head = nn.Linear(hidden_size, 1)
        self.value_head = nn.Linear(hidden_size, 1)

        self.policy_log_std = nn.Parameter(torch.zeros(1))
        self.value_loss_coef = 0.5
        self.entropy_coef = 0.01
        self.eps_clip = 0.2

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass, returns policy (allocation prob) and value"""
        hidden = self.shared(state)

        policy_logit = self.policy_head(hidden)
        policy = torch.sigmoid(policy_logit)
        policy = torch.clamp(policy, 0.01, 0.99)

        value = self.value_head(hidden)

        return policy.squeeze(-1), value.squeeze(-1)

    def get_log_prob(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Get log probability for given action"""
        policy, _ = self.forward(state)
        action_bool = (action > 0.5).float()
        log_prob = action_bool * torch.log(policy + 1e-8) + (1 - action_bool) * torch.log(1 - policy + 1e-8)
        return log_prob


class RolloutBuffer:
    """Buffer for storing trajectories"""

    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []

    def add(self, state, action, reward, value, log_prob, done=False):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)

    def clear(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []

    def to_tensors(self, device):
        states = torch.FloatTensor(np.array(self.states)).to(device)
        actions = torch.FloatTensor(np.array(self.actions)).to(device)
        rewards = torch.FloatTensor(np.array(self.rewards)).to(device)
        values = torch.FloatTensor(np.array(self.values)).to(device)
        log_probs = torch.FloatTensor(np.array(self.log_probs)).to(device)
        dones = torch.FloatTensor(self.dones).to(device)
        return states, actions, rewards, values, log_probs, dones


class PPOAllocationPolicy:
    """PPO-based allocation policy for Pollux scheduler"""

    def __init__(self, state_size: int = 20, hidden_size: int = 128, learning_rate: float = 3e-4):
        self.state_size = state_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.network = PPONetwork(state_size, hidden_size).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate)

        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.eps_clip = 0.2
        self.entropy_coef = 0.01
        self.value_loss_coef = 0.5
        self.mini_batch_size = 32
        self.num_epochs = 10

        self.trajectory = RolloutBuffer()
        self.episode_reward = None
        self.episode_count = 0

    def select_allocation(self, allocation_state, deterministic: bool = False) -> Dict:
        """Select GPU allocation using policy network"""
        state_vector = allocation_state.to_vector()
        state_tensor = torch.FloatTensor(state_vector).unsqueeze(0).to(self.device)

        with torch.no_grad():
            policy_prob, value = self.network(state_tensor)
            policy_prob = policy_prob.cpu().item()
            value = value.cpu().item()

        if not deterministic and np.random.random() < 0.1:
            action_prob = np.random.random()
        else:
            action_prob = policy_prob

        if action_prob < 0.33:
            strategy = 'FIFO'
        elif action_prob < 0.67:
            strategy = 'BALANCED'
        else:
            strategy = 'PROGRESSIVE'

        return {
            'strategy': strategy,
            'confidence': action_prob,
            'value': value,
            'policy_prob': policy_prob,
        }

    def get_allocation_distribution(self, state, num_jobs: int, num_gpus: int) -> Dict[int, float]:
        """Compatibility wrapper for the RL cluster simulator."""
        selected = self.select_allocation(state, deterministic=False)
        strategy = selected['strategy']
        confidence = float(selected['confidence'])
        value = float(selected['value'])
        policy_prob = float(selected['policy_prob'])

        state_vector = state.to_vector()
        action_prob = confidence

        allocations = {}
        if num_jobs <= 0 or num_gpus <= 0:
            return allocations

        if strategy == 'FIFO':
            remaining = num_gpus
            for job_index in range(num_jobs):
                if remaining <= 0:
                    break
                allocations[job_index] = 1
                remaining -= 1
        elif strategy == 'BALANCED':
            base = max(1, num_gpus // max(1, num_jobs))
            remaining = num_gpus
            for job_index in range(num_jobs):
                if remaining <= 0:
                    break
                alloc = min(base, remaining)
                allocations[job_index] = alloc
                remaining -= alloc
        else:
            remaining = num_gpus
            for job_index in range(num_jobs):
                if remaining <= 0:
                    break
                alloc = min(max(1, remaining // max(1, num_jobs - job_index)), remaining)
                allocations[job_index] = alloc
                remaining -= alloc

        self.trajectory.add(
            state=state_vector,
            action=action_prob,
            reward=None,
            value=value,
            log_prob=np.log(max(action_prob, 1e-8)),
            done=False
        )

        return allocations

    def set_episode_reward(self, reward: float):
        """Store the terminal reward for the latest episode."""
        self.episode_reward = reward

    def compute_gae(self, rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Generalized Advantage Estimation (GAE)"""
        advantages = torch.zeros_like(rewards)
        gae = 0

        values = values.detach()

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0.0
            else:
                next_value = values[t + 1]

            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae

        returns = advantages + values.detach()
        return advantages, returns

    def update(self) -> Dict:
        """PPO update using stored trajectory"""
        if len(self.trajectory.states) == 0:
            return {'loss': 0.0}

        if self.trajectory.rewards[-1] is None and self.episode_reward is not None:
            discounted_reward = self.episode_reward
            for i in reversed(range(len(self.trajectory.rewards))):
                discounted_reward = self.gamma * discounted_reward
                self.trajectory.rewards[i] = discounted_reward

        states, actions, rewards, values, old_log_probs, dones = self.trajectory.to_tensors(self.device)

        advantages, returns = self.compute_gae(rewards, values, dones)

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        update_stats = {
            'policy_loss': 0.0,
            'value_loss': 0.0,
            'entropy': 0.0,
            'loss': 0.0
        }

        for epoch in range(self.num_epochs):
            indices = torch.randperm(len(states))

            for start in range(0, len(states), self.mini_batch_size):
                end = min(start + self.mini_batch_size, len(states))
                batch_idx = indices[start:end]

                batch_states = states[batch_idx]
                batch_actions = actions[batch_idx]
                batch_advantages = advantages[batch_idx]
                batch_returns = returns[batch_idx]
                batch_old_log_probs = old_log_probs[batch_idx]

                policies, batch_values = self.network(batch_states)

                batch_old_log_probs = batch_old_log_probs.detach()
                new_log_probs = self.network.get_log_prob(batch_states, batch_actions)

                ratio = torch.exp(new_log_probs - batch_old_log_probs)

                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = nn.functional.mse_loss(batch_values, batch_returns)

                entropy = -(policies * torch.log(policies + 1e-8) + (1 - policies) * torch.log(1 - policies + 1e-8)).mean()

                loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()

                update_stats['policy_loss'] += policy_loss.item()
                update_stats['value_loss'] += value_loss.item()
                update_stats['entropy'] += entropy.item()
                update_stats['loss'] += loss.item()

        for key in update_stats:
            update_stats[key] /= self.num_epochs * (len(states) // self.mini_batch_size + 1)

        self.trajectory.clear()
        self.episode_reward = None
        self.episode_count += 1

        return update_stats

    def save(self, path: str):
        """Save policy"""
        checkpoint = {
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'episode_count': self.episode_count,
        }
        torch.save(checkpoint, path)

    def load(self, path: str):
        """Load policy"""
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.episode_count = checkpoint.get('episode_count', 0)


class AllocationState:
    """State representation for allocation decisions"""

    def __init__(self, active_jobs=None, available_gpus=None, gpu_heterogeneity=False,
                 num_active_jobs=0, gpu_availability=0.0, job_ages=None, job_progresses=None, job_workload_types=None):
        if active_jobs is not None:
            self.active_jobs = active_jobs
            self.available_gpus = available_gpus
            self.gpu_heterogeneity = gpu_heterogeneity
        else:
            self.num_active_jobs = num_active_jobs
            self.gpu_availability = gpu_availability
            self.job_ages = job_ages if job_ages is not None else np.array([])
            self.job_progresses = job_progresses if job_progresses is not None else np.array([])
            self.job_workload_types = job_workload_types if job_workload_types is not None else np.array([])

    def to_vector(self, max_jobs: int = 10) -> np.ndarray:
        """Convert to 20-d feature vector"""
        if hasattr(self, 'active_jobs') and self.active_jobs is not None:
            return self._to_vector_from_jobs(max_jobs)
        else:
            return self._to_vector_from_arrays(max_jobs)

    def _to_vector_from_jobs(self, max_jobs=10):
        """Convert from active_jobs list"""
        features = []

        num_active = len(self.active_jobs)
        gpu_avail = sum(self.available_gpus.values()) / len(self.available_gpus)
        features.extend([
            num_active / max_jobs,
            gpu_avail,
        ])

        for i in range(max_jobs):
            if i < len(self.active_jobs):
                age = self.active_jobs[i].time_in_system / 100.0
                features.append(min(age, 1.0))
            else:
                features.append(0.0)

        for i in range(8):
            if i < len(self.active_jobs):
                progress = self.active_jobs[i].progress
                features.append(min(progress, 1.0))
            else:
                features.append(0.0)

        features = np.array(features[:20], dtype=np.float32)
        if len(features) < 20:
            features = np.pad(features, (0, 20 - len(features)), mode='constant')

        return features

    def _to_vector_from_arrays(self, max_jobs=10):
        """Convert from array inputs"""
        features = []

        features.append(self.num_active_jobs / max_jobs)
        features.append(self.gpu_availability)

        ages = np.zeros(max_jobs)
        ages[:min(len(self.job_ages), max_jobs)] = self.job_ages[:max_jobs]
        features.extend(ages / 1000.0)

        progresses = np.zeros(max_jobs)
        progresses[:min(len(self.job_progresses), max_jobs)] = self.job_progresses[:max_jobs]
        features.extend(progresses)

        workload_onehot = np.zeros(3 * max_jobs)
        for i, wt in enumerate(self.job_workload_types[:max_jobs]):
            workload_onehot[i * 3 + int(wt)] = 1.0
        features.extend(workload_onehot)

        return np.array(features[:20], dtype=np.float32)