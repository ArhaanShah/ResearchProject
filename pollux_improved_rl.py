"""
Improved Actor-Critic Policy with stability improvements:
- Separate Actor and Critic networks
- Better gradient flow
- Proper advantage normalization
- Entropy regularization for exploration
"""

import pickle
import numpy as np
import math


class ActorCriticNetwork:
    """Separate actor and critic with stable training"""
    
    def __init__(self, state_size, actor_hidden=64, critic_hidden=64, learning_rate=0.001):
        self.state_size = state_size
        self.learning_rate = learning_rate
        
        # Actor network (policy): state -> action probability
        self.actor_W1 = np.random.randn(state_size, actor_hidden) * np.sqrt(2.0 / state_size)
        self.actor_b1 = np.zeros((1, actor_hidden))
        self.actor_W2 = np.random.randn(actor_hidden, 1) * np.sqrt(2.0 / actor_hidden)
        self.actor_b2 = np.zeros((1, 1))
        
        # Critic network (value): state -> state value
        self.critic_W1 = np.random.randn(state_size, critic_hidden) * np.sqrt(2.0 / state_size)
        self.critic_b1 = np.zeros((1, critic_hidden))
        self.critic_W2 = np.random.randn(critic_hidden, 1) * np.sqrt(2.0 / critic_hidden)
        self.critic_b2 = np.zeros((1, 1))
        
        self.entropy_weight = 0.01
        self.critic_weight = 0.5
        self.max_grad_norm = 0.5
        
    def forward_actor(self, state):
        """Forward pass for actor (policy)"""
        # Hidden layer
        z = np.dot(state, self.actor_W1) + self.actor_b1
        h = np.maximum(z, 0)  # ReLU
        
        # Output (logit for binary action)
        logit = np.dot(h, self.actor_W2) + self.actor_b2
        
        # Convert to probability with tanh + scaling
        action_mean = np.tanh(np.clip(logit, -20, 20))  # ∈ [-1, 1]
        action_prob = (action_mean + 1) / 2  # Convert to [0, 1]
        action_prob = np.clip(action_prob, 0.01, 0.99)
        
        return action_prob[0, 0]
    
    def forward_critic(self, state):
        """Forward pass for critic (value function)"""
        # Hidden layer
        z = np.dot(state, self.critic_W1) + self.critic_b1
        h = np.maximum(z, 0)  # ReLU
        
        # Output (state value)
        value = np.dot(h, self.critic_W2) + self.critic_b2
        
        return value[0, 0]
    
    def forward(self, state):
        """Forward both networks"""
        policy = self.forward_actor(state)
        value = self.forward_critic(state)
        return policy, value
    
    def compute_policy_gradient(self, state, action_prob, advantage):
        """Compute policy gradient with entropy regularization"""
        policy = self.forward_actor(state)
        policy = np.clip(policy, 0.01, 0.99)
        
        # Log probability
        log_prob = np.log(policy) if action_prob > 0.5 else np.log(1.0 - policy)
        
        # Entropy
        entropy = -(policy * np.log(policy) + (1 - policy) * np.log(1 - policy))
        
        # Policy gradient loss
        pg_loss = -log_prob * advantage
        total_loss = pg_loss - self.entropy_weight * entropy
        
        return total_loss, entropy
    
    def compute_value_loss(self, state, target_value):
        """Compute value function loss"""
        value = self.forward_critic(state)
        loss = 0.5 * (value - target_value) ** 2
        return loss
    
    def update_actor(self, states, action_probs, advantages, learning_rate=None):
        """Update actor network with gradient descent"""
        if learning_rate is None:
            learning_rate = self.learning_rate

        if len(states) == 0:
            return

        states = np.array(states)
        action_probs = np.array(action_probs)
        advantages = np.array(advantages)

        for idx in range(len(states)):
            state = states[idx].reshape(1, -1)
            action_prob = action_probs[idx]
            advantage = advantages[idx]

            state = np.clip(state, -10, 10)

            z = np.dot(state, self.actor_W1) + self.actor_b1
            h = np.maximum(z, 0)
            logit = np.dot(h, self.actor_W2) + self.actor_b2
            policy = np.tanh(np.clip(logit, -20, 20))
            policy = (policy + 1) / 2
            policy = np.clip(policy, 0.01, 0.99)[0, 0]

            if action_prob > 0.5:
                log_prob = np.log(np.clip(policy, 1e-8, 1.0))
            else:
                log_prob = np.log(np.clip(1 - policy, 1e-8, 1.0))

            entropy = -(policy * np.log(np.clip(policy, 1e-8, 1.0)) +
                       (1 - policy) * np.log(np.clip(1 - policy, 1e-8, 1.0)))

            pg_loss = -log_prob * advantage

            d_log_prob = (advantage / (policy * (1 - policy) + 1e-8)) * \
                        (1 / (1 + np.exp(-logit)) - (1 + np.tanh(logit)) / 2)

            d_logit = d_log_prob * (1 - np.tanh(logit) ** 2)

            self.actor_W2 -= learning_rate * 0.01 * (d_logit * h).T
            self.actor_b2 -= learning_rate * 0.01 * d_logit.T
            self.actor_W1 -= learning_rate * 0.001 * (state.T * (d_logit * self.actor_W2).T)
            self.actor_b1 -= learning_rate * 0.001 * (d_logit * self.actor_W2).T

    def update_critic(self, states, target_values, learning_rate=None):
        """Update critic network"""
        if learning_rate is None:
            learning_rate = self.learning_rate

        if len(states) == 0:
            return

        states = np.array(states)
        target_values = np.array(target_values)

        for idx in range(len(states)):
            state = states[idx].reshape(1, -1)
            target = target_values[idx]

            state = np.clip(state, -10, 10)

            z = np.dot(state, self.critic_W1) + self.critic_b1
            h = np.maximum(z, 0)
            value = np.dot(h, self.critic_W2) + self.critic_b2

            value_error = value - target
            value_loss = 0.5 * value_error ** 2

            d_value = value_error

            self.critic_W2 -= learning_rate * 0.01 * d_value * h.T
            self.critic_b2 -= learning_rate * 0.01 * d_value.T
            self.critic_W1 -= learning_rate * 0.001 * d_value * self.critic_W2 * (z > 0) * state.T
            self.critic_b1 -= learning_rate * 0.001 * d_value * self.critic_W2 * (z > 0)
    
    def save(self, path):
        """Save network weights"""
        weights = {
            'actor_W1': self.actor_W1, 'actor_b1': self.actor_b1,
            'actor_W2': self.actor_W2, 'actor_b2': self.actor_b2,
            'critic_W1': self.critic_W1, 'critic_b1': self.critic_b1,
            'critic_W2': self.critic_W2, 'critic_b2': self.critic_b2,
        }
        with open(path, 'wb') as f:
            pickle.dump(weights, f)
    
    def load(self, path):
        """Load network weights"""
        with open(path, 'rb') as f:
            weights = pickle.load(f)
        self.actor_W1 = weights['actor_W1']
        self.actor_b1 = weights['actor_b1']
        self.actor_W2 = weights['actor_W2']
        self.actor_b2 = weights['actor_b2']
        self.critic_W1 = weights['critic_W1']
        self.critic_b1 = weights['critic_b1']
        self.critic_W2 = weights['critic_W2']
        self.critic_b2 = weights['critic_b2']


class ImprovedRLPolicy:
    """Improved RL policy using Actor-Critic"""
    
    def __init__(self, state_size=20, actor_hidden=64, critic_hidden=64, learning_rate=0.001):
        self.state_size = state_size
        self.network = ActorCriticNetwork(state_size, actor_hidden, critic_hidden, learning_rate)
        
        self.trajectory = {
            'states': [],
            'actions': [],
            'rewards': [],
            'values': [],
            'log_probs': [],
        }
        
        self.gamma = 0.99
        self.gae_lambda = 0.97
        
    def select_action(self, allocation_state, exploration=True):
        """
        Select allocation strategy using learned policy
        
        Returns: dict with strategy and confidence
        """
        state_vector = allocation_state.to_vector()
        assert len(state_vector) == self.state_size
        
        state = state_vector.reshape(1, -1)
        policy_prob, value = self.network.forward(state)
        
        # Add exploration noise
        if exploration and np.random.random() < 0.15:  # 15% exploration
            action_prob = np.random.random()
        else:
            action_prob = policy_prob
        
        # Decode to strategy
        if action_prob < 0.33:
            strategy = 'FIFO'
        elif action_prob < 0.67:
            strategy = 'BALANCED'
        else:
            strategy = 'PROGRESSIVE'
        
        log_prob = np.log(np.clip(policy_prob, 0.001, 0.999))
        
        return {
            'strategy': strategy,
            'action_prob': action_prob,
            'value': value,
            'log_prob': log_prob,
        }
    
    def store_step(self, state, action_prob, reward, value, log_prob):
        """Store trajectory step"""
        self.trajectory['states'].append(state)
        self.trajectory['actions'].append(action_prob)
        self.trajectory['rewards'].append(reward)
        self.trajectory['values'].append(value)
        self.trajectory['log_probs'].append(log_prob)
    
    def compute_advantages(self):
        """Compute GAE advantages"""
        rewards = np.array(self.trajectory['rewards'], dtype=np.float32)
        values = np.array(self.trajectory['values'], dtype=np.float32)
        
        advantages = np.zeros_like(rewards)
        gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_value - values[t]
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages[t] = gae
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages
    
    def update(self):
        """Update networks from trajectory"""
        if len(self.trajectory['states']) == 0:
            return
        
        states = np.array(self.trajectory['states'])
        advantages = self.compute_advantages()
        rewards = np.array(self.trajectory['rewards'])
        action_probs = np.array(self.trajectory['actions'])
        
        # Update actor with advantages
        self.network.update_actor(states, action_probs, advantages, self.network.learning_rate)
        
        # Update critic with returns
        target_values = rewards  # Simple: use actual returns
        self.network.update_critic(states, target_values, self.network.learning_rate)
        
        # Clear trajectory
        self.trajectory = {
            'states': [],
            'actions': [],
            'rewards': [],
            'values': [],
            'log_probs': [],
        }
    
    def save(self, path):
        """Save policy"""
        self.network.save(path)
    
    def load(self, path):
        """Load policy"""
        self.network.load(path)


class AllocationState:
    """State representation for scheduler"""
    
    def __init__(self, active_jobs, available_gpus, cluster_time=0):
        self.active_jobs = active_jobs
        self.available_gpus = available_gpus
        self.cluster_time = cluster_time
    
    def to_vector(self, max_jobs=10):
        """Convert to 20-d feature vector"""
        features = []
        
        # Cluster-level features
        num_active = len(self.active_jobs)
        gpu_available = sum(self.available_gpus.values()) / max(1, len(self.available_gpus))
        
        features.extend([
            min(num_active / max_jobs, 1.0),
            gpu_available,
        ])
        
        # Job features (padded to max_jobs)
        for i in range(max_jobs):
            if i < len(self.active_jobs):
                job = self.active_jobs[i]
                # Normalize job age (in [0, 1])
                age = min(job.time_in_system / 100.0, 1.0)
                features.append(age)
            else:
                features.append(0.0)
        
        # Job progress (padded to 8)
        for i in range(8):
            if i < len(self.active_jobs):
                progress = min(self.active_jobs[i].progress, 1.0)
                features.append(progress)
            else:
                features.append(0.0)
        
        return np.array(features[:20], dtype=np.float32)
