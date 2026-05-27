"""Comprehensive evaluation: PPO vs Greedy vs FIFO."""

import json
import sys
from datetime import datetime

import numpy as np

from pollux_benchmark import BenchmarkRunner
from pollux_config import NUM_GPUS, SIMULATION_TIME
from pollux_ppo_agent import PPOAllocationPolicy
from pollux_rl_cluster_sim import RLClusterSimulator


def _mean_std(values):
    if not values:
        return 0.0, 0.0
    return float(np.mean(values)), float(np.std(values))


def train_and_evaluate_ppo(num_train_episodes=30, num_eval_trials=3):
    """Train PPO policy and evaluate it against baselines."""
    print("=" * 80)
    print("STEP 1: TRAINING PPO POLICY")
    print("=" * 80)

    policy = PPOAllocationPolicy(state_size=20, hidden_size=128, learning_rate=0.0003)

    best_reward = -np.inf

    for episode in range(num_train_episodes):
        simulator = RLClusterSimulator(
            num_gpus=NUM_GPUS,
            policy=policy,
        )

        metrics = simulator.simulate(SIMULATION_TIME)

        goodput = metrics.get('cluster_goodput', 0.0)
        avg_jct = metrics.get('avg_jct', 0.0)
        reward = (goodput / 300.0) - (avg_jct / 10.0)

        policy.update()

        best_reward = max(best_reward, reward)

        if (episode + 1) % 5 == 0:
            print(
                f"  Episode {episode + 1:2d}/{num_train_episodes}: "
                f"Reward={reward:+.3f}, JCT={avg_jct:.2f}s, Goodput={goodput:.1f}"
            )

    policy.save('rl_policy_ppo_best.pkl')
    print(f"\n✓ PPO training complete. Best reward: {best_reward:+.3f}")

    print("\n" + "=" * 80)
    print("STEP 2: EVALUATING ALL SCHEDULERS")
    print("=" * 80)

    runner = BenchmarkRunner(num_gpus=NUM_GPUS, simulation_time=SIMULATION_TIME)

    all_results = {}

    greedy_results = {key: [] for key in ['avg_jct', 'p50_jct', 'p99_jct', 'cluster_goodput', 'num_completed']}
    fifo_results = {key: [] for key in ['avg_jct', 'p50_jct', 'p99_jct', 'cluster_goodput', 'num_completed']}
    ppo_results = {key: [] for key in ['avg_jct', 'p50_jct', 'p99_jct', 'cluster_goodput', 'num_completed']}

    for trial in range(num_eval_trials):
        greedy_trial = runner.run_pollux_trial(seed=trial * 1000)
        greedy_metrics = runner.compute_metrics(greedy_trial['results'])
        for key in greedy_results:
            if key in greedy_metrics:
                greedy_results[key].append(greedy_metrics[key])

        fifo_trial = runner.run_fifo_trial(seed=trial * 1000)
        fifo_metrics = runner.compute_metrics(fifo_trial['results'])
        for key in fifo_results:
            if key in fifo_metrics:
                fifo_results[key].append(fifo_metrics[key])

        ppo_simulator = RLClusterSimulator(num_gpus=NUM_GPUS, policy=policy)
        ppo_metrics = runner.compute_metrics(ppo_simulator.simulate(SIMULATION_TIME))
        for key in ppo_results:
            if key in ppo_metrics:
                ppo_results[key].append(ppo_metrics[key])

        print(
            f"  Trial {trial + 1}/{num_eval_trials}: "
            f"PPO JCT={ppo_metrics.get('avg_jct', 0):.2f}s, "
            f"Greedy JCT={greedy_metrics.get('avg_jct', 0):.2f}s, "
            f"FIFO JCT={fifo_metrics.get('avg_jct', 0):.2f}s"
        )

    all_results['Greedy'] = greedy_results
    all_results['FIFO'] = fifo_results
    all_results['PPO'] = ppo_results

    print("\n" + "=" * 80)
    print("RESULTS COMPARISON")
    print("=" * 80)

    print("\n{:<20} {:<25} {:<25} {:<25}".format("Metric", "PPO", "Greedy", "FIFO"))
    print("-" * 95)

    for metric in ['avg_jct', 'p50_jct', 'p99_jct', 'cluster_goodput']:
        ppo_mean, ppo_std = _mean_std(all_results['PPO'][metric])
        greedy_mean, greedy_std = _mean_std(all_results['Greedy'][metric])
        fifo_mean, fifo_std = _mean_std(all_results['FIFO'][metric])
        print(
            "{:<20} {:<25} {:<25} {:<25}".format(
                metric,
                f"{ppo_mean:.2f} ± {ppo_std:.2f}",
                f"{greedy_mean:.2f} ± {greedy_std:.2f}",
                f"{fifo_mean:.2f} ± {fifo_std:.2f}",
            )
        )

    print("\n" + "=" * 80)
    print("IMPROVEMENTS (vs Greedy baseline)")
    print("=" * 80)

    for metric, direction in {'avg_jct': 'lower', 'p99_jct': 'lower', 'cluster_goodput': 'higher'}.items():
        ppo_mean, _ = _mean_std(all_results['PPO'][metric])
        greedy_mean, _ = _mean_std(all_results['Greedy'][metric])

        if greedy_mean <= 0:
            continue

        if direction == 'lower':
            improvement = (greedy_mean - ppo_mean) / greedy_mean * 100
            symbol = '↓' if improvement > 0 else '↑'
        else:
            improvement = (ppo_mean - greedy_mean) / greedy_mean * 100
            symbol = '↑' if improvement > 0 else '↓'

        print(f"{metric:20s}: {symbol} {abs(improvement):6.1f}%")

    output = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'num_gpus': NUM_GPUS,
            'simulation_time': SIMULATION_TIME,
            'train_episodes': num_train_episodes,
            'eval_trials': num_eval_trials,
        },
        'results': all_results,
    }

    with open('ppo_comparison_results.json', 'w') as f:
        json.dump(output, f, indent=2)

    print("\n✓ Results saved to ppo_comparison_results.json")

    return all_results


if __name__ == '__main__':
    num_train = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    num_eval = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    train_and_evaluate_ppo(
        num_train_episodes=num_train,
        num_eval_trials=num_eval,
    )
