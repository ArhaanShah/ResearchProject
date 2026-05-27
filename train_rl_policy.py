"""RL policy training script."""

import random
import numpy as np
from pollux_rl_cluster_sim import ClusterSimulatorRL
from pollux_rl_agent import RLAllocationPolicy
from pollux_config import POISSON_LAMBDA


def train_rl_policy(num_episodes: int = 200, simulation_time: float = 3600.0, 
                   learning_rate: float = 0.001, policy_file: str = 'rl_policy_trained.pkl') -> list:
    """
    Train RL policy on cluster simulation.
    
    Args:
        num_episodes: Number of training episodes
        simulation_time: Time per episode
        learning_rate: Learning rate for policy updates
        policy_file: File to save trained policy
    
    Returns:
        List of episode rewards
    """
    policy = RLAllocationPolicy(learning_rate=learning_rate)
    
    episode_rewards = []
    episode_losses = []
    
    print(f"Training RL policy for {num_episodes} episodes...\n")
    print(f"{'Episode':<10} {'Avg JCT':<12} {'Goodput':<12} {'Reward':<12} {'Loss':<12}")
    print("-" * 60)
    
    for episode in range(num_episodes):
        # Run simulation
        seed = episode * 1000 + random.randint(0, 1000)
        random.seed(seed)
        np.random.seed(seed)
        
        simulator = ClusterSimulatorRL(num_gpus=8, policy=policy)
        results = simulator.simulate(simulation_time, POISSON_LAMBDA)
        
        # Get metrics
        jct_values = results['jct_values']
        avg_jct = np.mean(jct_values) if jct_values else 1000.0
        goodput = results['cluster_goodput']
        
        # Compute reward: balance between JCT and goodput
        # Reward = goodput - alpha * avg_jct
        alpha = 0.1
        reward = goodput - alpha * avg_jct
        
        # Train policy on collected experience
        loss = policy.update_policy(normalize_returns=True)
        
        episode_rewards.append(reward)
        episode_losses.append(loss)
        
        print(f"{episode+1:<10} {avg_jct:<12.2f} {goodput:<12.2f} {reward:<12.2f} {loss:<12.6f}")
    
    print("\n" + "-" * 60)
    
    # Save policy
    policy.save(policy_file)
    print(f"\nPolicy saved to {policy_file}")
    
    # Print training summary
    print(f"\nTraining Summary:")
    print(f"  Initial reward: {episode_rewards[0]:.2f}")
    print(f"  Final reward: {episode_rewards[-1]:.2f}")
    print(f"  Max reward: {max(episode_rewards):.2f}")
    print(f"  Reward improvement: {episode_rewards[-1] - episode_rewards[0]:.2f}")
    
    return episode_rewards, episode_losses


def load_and_test_policy(policy_file: str, num_trials: int = 3) -> list:
    """Load trained policy and test it."""
    print(f"\nTesting trained policy ({num_trials} trials)...\n")
    
    policy = RLAllocationPolicy()
    try:
        policy.load(policy_file)
        print(f"Loaded policy from {policy_file}")
    except FileNotFoundError:
        print(f"Warning: Policy file not found. Using untrained policy.")
    
    trial_results = []
    
    print(f"{'Trial':<10} {'Avg JCT':<12} {'Goodput':<12} {'Completed':<12}")
    print("-" * 50)
    
    for trial in range(num_trials):
        seed = trial * 5000 + random.randint(0, 5000)
        random.seed(seed)
        np.random.seed(seed)
        
        simulator = ClusterSimulatorRL(num_gpus=8, policy=policy)
        results = simulator.simulate(SIMULATION_TIME, POISSON_LAMBDA)
        
        jct_values = results['jct_values']
        avg_jct = np.mean(jct_values) if jct_values else 1000.0
        goodput = results['cluster_goodput']
        completed = len(jct_values)
        
        trial_results.append({
            'avg_jct': avg_jct,
            'goodput': goodput,
            'completed': completed,
        })
        
        print(f"{trial+1:<10} {avg_jct:<12.2f} {goodput:<12.2f} {completed:<12}")
    
    return trial_results


if __name__ == '__main__':
    import sys
    
    SIMULATION_TIME = 3600.0  # 1 hour for training
    
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        # Just test existing policy
        results = load_and_test_policy('rl_policy_trained.pkl', num_trials=3)
    else:
        # Train from scratch
        rewards, losses = train_rl_policy(num_episodes=200, simulation_time=SIMULATION_TIME)
        
        # Test trained policy
        results = load_and_test_policy('rl_policy_trained.pkl', num_trials=3)
        
        # Print test summary
        avg_jcts = [r['avg_jct'] for r in results]
        goodputs = [r['goodput'] for r in results]
        
        print(f"\nTest Summary:")
        print(f"  Avg JCT: {np.mean(avg_jcts):.2f} ± {np.std(avg_jcts):.2f}")
        print(f"  Goodput: {np.mean(goodputs):.2f} ± {np.std(goodputs):.2f}")
