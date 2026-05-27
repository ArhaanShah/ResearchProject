"""
Train PPO policy for Pollux scheduler with improved reward shaping
"""

import sys
import pickle
import numpy as np
from pollux_ppo_agent import PPOAllocationPolicy, AllocationState
from pollux_rl_cluster_sim import ClusterSimulatorRL
from pollux_config import NUM_GPUS, SIMULATION_TIME


def compute_reward_shaped(metrics):
    """
    Shape reward based on multiple objectives
    """
    avg_jct = metrics.get('avg_jct', 100.0)
    goodput = metrics.get('cluster_goodput', 0.0)

    jct_penalty = -(avg_jct / 100.0)
    goodput_reward = goodput / 300.0

    reward = 0.6 * goodput_reward + 0.4 * jct_penalty

    return max(-2.0, min(2.0, reward))


def run_baseline_comparison(num_gpus=8, sim_time=3600, num_trials=3):
    """Run baseline schedulers for comparison"""
    from fifo import run_fifo, run_sjf, run_sjf_bsbf

    baselines = {}

    for name, run_fn in [('FIFO', run_fifo), ('SJF', run_sjf), ('SJF-BSBF', run_sjf_bsbf)]:
        jcts = []
        for trial in range(num_trials):
            result = run_fn(seed=42 + trial, with_poisson_arrivals=True, mean_arrival=600.0)
            jcts.append(result['avg_jct'])
        baselines[name] = {
            'avg_jct': np.mean(jcts),
            'std_jct': np.std(jcts)
        }
        print(f"  {name}: JCT = {baselines[name]['avg_jct']:.2f}s ± {baselines[name]['std_jct']:.2f}s")

    return baselines


def train_ppo_policy(num_episodes=100, num_gpus=8, sim_time=3600):
    """Train PPO policy for Pollux scheduler"""
    policy = PPOAllocationPolicy(state_size=20, hidden_size=128, learning_rate=3e-4)

    episode_rewards = []
    episode_jcts = []

    print(f"Starting PPO training for {num_episodes} episodes...")
    print(f"Cluster: {num_gpus} GPUs, Simulation: {sim_time}s\n")

    for episode in range(num_episodes):
        simulator = ClusterSimulatorRL(
            num_gpus=num_gpus,
            policy=policy,
        )

        metrics = simulator.simulate(sim_time, lambda_rate=1.0/600.0)

        reward = compute_reward_shaped(metrics)
        episode_rewards.append(reward)
        episode_jcts.append(metrics.get('avg_jct', 0))

        update_stats = policy.update()

        avg_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else reward
        avg_jct = np.mean(episode_jcts[-10:]) if len(episode_jcts) >= 10 else metrics.get('avg_jct', 0)

        print(f"Episode {episode+1:3d}/{num_episodes}: "
              f"Reward={reward:+.3f}, AvgReward(10)={avg_reward:+.3f}, "
              f"JCT={metrics.get('avg_jct', 0):.1f}s, "
              f"Loss={update_stats.get('loss', 0):.4f}")

        if (episode + 1) % 20 == 0:
            policy.save(f'rl_policy_ppo_checkpoint_ep{episode+1}.pt')
            print(f"  -> Saved checkpoint at episode {episode+1}")

    policy.save('rl_policy_ppo_trained.pt')
    print(f"\n✓ Training complete! Policy saved to rl_policy_ppo_trained.pt")

    print(f"\nTraining Summary:")
    print(f"  Final Reward: {episode_rewards[-1]:+.4f}")
    print(f"  Avg Reward (last 10): {np.mean(episode_rewards[-10:]):+.4f}")
    print(f"  Final JCT: {episode_jcts[-1]:.2f}s")
    print(f"  Avg JCT (last 10): {np.mean(episode_jcts[-10:]):.2f}s")

    return policy, episode_rewards, episode_jcts


def test_ppo_policy(policy_path='rl_policy_ppo_trained.pt', num_trials=5, num_gpus=8, sim_time=3600):
    """Test trained PPO policy"""
    policy = PPOAllocationPolicy(state_size=20)
    policy.load(policy_path)

    print(f"\nTesting PPO policy from {policy_path}")
    print(f"Running {num_trials} evaluation trials...\n")

    jcts = []
    goodputs = []

    for trial in range(num_trials):
        simulator = ClusterSimulatorRL(
            num_gpus=num_gpus,
            policy=policy,
        )

        metrics = simulator.simulate(sim_time, lambda_rate=1.0/600.0)

        jct = metrics.get('avg_jct', 0)
        goodput = metrics.get('cluster_goodput', 0)
        jcts.append(jct)
        goodputs.append(goodput)

        print(f"  Trial {trial+1}/{num_trials}: JCT={jct:.2f}s, Goodput={goodput:.1f}")

    print(f"\n{'='*60}")
    print(f"PPO Policy Evaluation Results ({num_trials} trials)")
    print(f"{'='*60}")
    print(f"{'Avg JCT':20s}: {np.mean(jcts):7.2f}s ± {np.std(jcts):6.2f}s")
    print(f"{'Avg Goodput':20s}: {np.mean(goodputs):7.1f} ± {np.std(goodputs):6.1f}")

    return {
        'avg_jct': np.mean(jcts),
        'std_jct': np.std(jcts),
        'avg_goodput': np.mean(goodputs),
        'std_goodput': np.std(goodputs),
    }


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        test_ppo_policy()
    elif len(sys.argv) > 1 and sys.argv[1] == 'compare':
        print("Running baseline comparisons...\n")
        run_baseline_comparison()
    else:
        num_episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 100
        policy, rewards, jcts = train_ppo_policy(num_episodes=num_episodes)

        if len(sys.argv) > 2 and sys.argv[2] == 'eval':
            test_ppo_policy('rl_policy_ppo_trained.pt')