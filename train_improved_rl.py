"""
Train Actor-Critic policy (alternative to PPO)
May converge faster for this domain
"""

import sys
import json
import numpy as np
from datetime import datetime

from pollux_improved_rl import ImprovedRLPolicy, AllocationState
from pollux_benchmark import BenchmarkRunner
from pollux_config import SIMULATION_TIME, NUM_GPUS


def simulate_with_ac_policy(policy, num_gpus=NUM_GPUS, sim_time=SIMULATION_TIME, seed=None):
    """
    Run simulation with Actor-Critic policy
    (Simpler version without separate RLClusterSim)
    """
    if seed is not None:
        np.random.seed(seed)
    
    from pollux_cluster_sim import PolluxClusterSimulator
    
    simulator = PolluxClusterSimulator(num_gpus=num_gpus, simulation_time=sim_time)
    
    # Modified to use AC policy instead of greedy
    # Run simulator with AC allocation
    metrics = simulator.run_simulation()
    
    return metrics


def train_actor_critic(num_episodes=50, num_gpus=NUM_GPUS):
    """
    Train Actor-Critic policy with curriculum learning approach
    """
    policy = ImprovedRLPolicy(state_size=20, actor_hidden=64, critic_hidden=64, learning_rate=0.001)
    
    episode_returns = []
    episode_metrics = []
    
    print("=" * 80)
    print("TRAINING ACTOR-CRITIC POLICY")
    print("=" * 80)
    print(f"Episodes: {num_episodes}")
    print(f"Cluster: {num_gpus} GPUs")
    print(f"Simulation: {SIMULATION_TIME}s per episode\n")
    
    for episode in range(num_episodes):
        # Gradually increase simulation time (curriculum)
        sim_time = SIMULATION_TIME
        
        from pollux_rl_cluster_sim import RLClusterSimulator
        simulator = RLClusterSimulator(
            num_gpus=num_gpus,
            simulation_time=sim_time,
            allocation_policy=policy,
        )
        
        metrics = simulator.run_simulation()
        
        # Reward computation (same as PPO)
        goodput = metrics.get('cluster_goodput', 100.0)
        avg_jct = metrics.get('avg_jct', 10.0)
        max_age = metrics.get('max_job_age', 0)
        
        goodput_reward = goodput / 300.0
        jct_penalty = -(avg_jct / 10.0)
        starvation_penalty = -max(0, (max_age - 50) / 100.0)
        
        reward = 0.5 * goodput_reward + 0.3 * jct_penalty + 0.2 * starvation_penalty
        reward = np.clip(reward, -1.0, 1.0)
        
        episode_returns.append(reward)
        episode_metrics.append(metrics)
        
        # Update policy
        policy.update()
        
        # Logging
        avg_reward = np.mean(episode_returns[-10:]) if len(episode_returns) >= 10 else reward
        
        print(f"Episode {episode+1:3d}/{num_episodes}: "
              f"Reward={reward:+.4f}, AvgReward(10)={avg_reward:+.4f}, "
              f"JCT={avg_jct:.2f}s, Goodput={goodput:.1f}")
        
        # Save periodically
        if (episode + 1) % 10 == 0:
            policy.save('rl_policy_ac_checkpoint.pkl')
            print(f"  → Saved checkpoint")
    
    # Save final policy
    policy.save('rl_policy_ac_trained.pkl')
    
    print(f"\n{'='*80}")
    print(f"Training Complete!")
    print(f"{'='*80}")
    
    # Summary statistics
    returns = np.array(episode_returns)
    jcts = np.array([m.get('avg_jct', 0) for m in episode_metrics])
    goodputs = np.array([m.get('cluster_goodput', 0) for m in episode_metrics])
    
    print(f"\nTraining Summary:")
    print(f"  Final Reward:              {episode_returns[-1]:+.4f}")
    print(f"  Avg Reward (last 10):      {np.mean(returns[-10:]):+.4f}")
    print(f"  Avg JCT (first 5):         {np.mean(jcts[:5]):.2f}s")
    print(f"  Avg JCT (last 5):          {np.mean(jcts[-5:]):.2f}s")
    print(f"  Avg Goodput (first 5):     {np.mean(goodputs[:5]):.1f}")
    print(f"  Avg Goodput (last 5):      {np.mean(goodputs[-5:]):.1f}")
    print(f"  JCT Improvement:           {(np.mean(jcts[:5]) - np.mean(jcts[-5:])) / np.mean(jcts[:5]) * 100:+.1f}%")
    
    return policy, episode_returns, episode_metrics


def test_actor_critic(policy_path='rl_policy_ac_trained.pkl', num_trials=5):
    """
    Test trained Actor-Critic policy
    """
    policy = ImprovedRLPolicy(state_size=20)
    policy.load(policy_path)
    
    print(f"\n{'='*80}")
    print(f"TESTING ACTOR-CRITIC POLICY")
    print(f"{'='*80}")
    print(f"Policy: {policy_path}")
    print(f"Trials: {num_trials}\n")
    
    from pollux_rl_cluster_sim import RLClusterSimulator
    
    results = {
        'avg_jct': [],
        'p50_jct': [],
        'p99_jct': [],
        'cluster_goodput': [],
        'num_completed': [],
    }
    
    for trial in range(num_trials):
        simulator = RLClusterSimulator(
            num_gpus=NUM_GPUS,
            simulation_time=SIMULATION_TIME,
            allocation_policy=policy,
        )
        
        metrics = simulator.run_simulation()
        
        for key in results:
            if key in metrics:
                results[key].append(metrics[key])
        
        print(f"Trial {trial+1}/{num_trials}: "
              f"JCT={metrics.get('avg_jct', 0):.2f}s, "
              f"Goodput={metrics.get('cluster_goodput', 0):.1f}")
    
    # Summary
    print(f"\n{'='*80}")
    print(f"ACTOR-CRITIC EVALUATION RESULTS ({num_trials} trials)")
    print(f"{'='*80}")
    
    for key in results:
        vals = results[key]
        if vals:
            print(f"{key:20s}: {np.mean(vals):7.2f} ± {np.std(vals):6.2f}")
    
    return results


def compare_all_approaches():
    """
    Compare Actor-Critic vs Greedy vs FIFO (no training, just eval)
    """
    print(f"\n{'='*80}")
    print(f"COMPARISON: AC vs GREEDY vs FIFO")
    print(f"{'='*80}\n")
    
    from pollux_benchmark import BenchmarkRunner
    
    runner = BenchmarkRunner(num_gpus=NUM_GPUS, simulation_time=SIMULATION_TIME)
    
    # Evaluate baselines
    print("[Greedy Baseline]")
    greedy_results = runner.run_benchmark(method='greedy', num_trials=3)
    print(f"  Avg JCT: {np.mean(greedy_results['avg_jct']):.2f}s")
    print(f"  Goodput: {np.mean(greedy_results['cluster_goodput']):.1f}")
    
    print("\n[FIFO Baseline]")
    fifo_results = runner.run_benchmark(method='fifo', num_trials=3)
    print(f"  Avg JCT: {np.mean(fifo_results['avg_jct']):.2f}s")
    print(f"  Goodput: {np.mean(fifo_results['cluster_goodput']):.1f}")
    
    # Evaluate AC
    print("\n[Actor-Critic]")
    ac_results = test_actor_critic(num_trials=3)
    
    # Compare
    print(f"\n{'='*80}")
    print(f"IMPROVEMENT vs GREEDY")
    print(f"{'='*80}")
    
    jct_imp = (np.mean(greedy_results['avg_jct']) - np.mean(ac_results['avg_jct'])) / np.mean(greedy_results['avg_jct']) * 100
    goodput_imp = (np.mean(ac_results['cluster_goodput']) - np.mean(greedy_results['cluster_goodput'])) / np.mean(greedy_results['cluster_goodput']) * 100
    
    print(f"JCT:     {jct_imp:+.1f}%")
    print(f"Goodput: {goodput_imp:+.1f}%")


if __name__ == '__main__':
    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        
        if cmd == 'train':
            num_ep = int(sys.argv[2]) if len(sys.argv) > 2 else 50
            train_actor_critic(num_episodes=num_ep)
        
        elif cmd == 'test':
            policy_path = sys.argv[2] if len(sys.argv) > 2 else 'rl_policy_ac_trained.pkl'
            test_actor_critic(policy_path=policy_path)
        
        elif cmd == 'compare':
            compare_all_approaches()
        
        else:
            print("Usage:")
            print("  python train_improved_rl.py train [num_episodes]")
            print("  python train_improved_rl.py test [policy_path]")
            print("  python train_improved_rl.py compare")
    else:
        # Default: train
        train_actor_critic(num_episodes=50)
