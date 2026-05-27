"""Evaluation script comparing RL, Greedy, and FIFO schedulers."""

import random
import numpy as np
from typing import Dict, List
from pollux_benchmark import BenchmarkRunner
from pollux_rl_cluster_sim import ClusterSimulatorRL
from pollux_rl_agent import RLAllocationPolicy
from pollux_config import SIMULATION_TIME, POISSON_LAMBDA


class RLBenchmarkRunner:
    """Benchmark runner for RL-based scheduler."""
    
    def __init__(self, num_gpus: int = 8, simulation_time: float = SIMULATION_TIME):
        """Initialize runner."""
        self.num_gpus = num_gpus
        self.simulation_time = simulation_time
    
    def run_rl_trial(self, seed: int, policy: RLAllocationPolicy) -> Dict:
        """Run single RL scheduler trial."""
        random.seed(seed)
        np.random.seed(seed)
        
        simulator = ClusterSimulatorRL(num_gpus=self.num_gpus, policy=policy)
        results = simulator.simulate(self.simulation_time, POISSON_LAMBDA)
        
        return {
            'scheduler': 'rl',
            'seed': seed,
            'results': results,
        }
    
    def compute_metrics(self, results: Dict) -> Dict:
        """Compute metrics from results."""
        jct_values = results['jct_values']
        
        if not jct_values:
            return {
                'num_completed': 0,
                'avg_jct': 0.0,
                'p50_jct': 0.0,
                'p99_jct': 0.0,
                'cluster_goodput': 0.0,
            }
        
        jct_sorted = sorted(jct_values)
        p50_idx = int(len(jct_sorted) * 0.50)
        p99_idx = int(len(jct_sorted) * 0.99)
        p50_jct = jct_sorted[p50_idx] if p50_idx < len(jct_sorted) else jct_sorted[-1]
        p99_jct = jct_sorted[p99_idx] if p99_idx < len(jct_sorted) else jct_sorted[-1]
        
        return {
            'num_completed': len(jct_values),
            'avg_jct': np.mean(jct_values),
            'p50_jct': p50_jct,
            'p99_jct': p99_jct,
            'cluster_goodput': results['cluster_goodput'],
            'total_samples': results['total_samples'],
        }
    
    def run_benchmark_comparison(self, num_trials: int = 3) -> Dict:
        """
        Run benchmarks comparing RL, Greedy, and FIFO.
        
        Returns:
            Dictionary with results for each scheduler
        """
        benchmark_runner = BenchmarkRunner(self.num_gpus, self.simulation_time)
        rl_runner = RLBenchmarkRunner(self.num_gpus, self.simulation_time)
        
        # Initialize policy
        policy = RLAllocationPolicy()
        
        results = {}
        
        print(f"Running {num_trials} trials for each scheduler...\n")
        
        # Greedy baseline
        print("GREEDY POLLUX SCHEDULER")
        print("-" * 50)
        greedy_results = []
        for trial_id in range(num_trials):
            print(f"  Trial {trial_id + 1}/{num_trials}...", end='', flush=True)
            trial = benchmark_runner.run_pollux_trial(seed=trial_id * 1000)
            metrics = benchmark_runner.compute_metrics(trial['results'])
            greedy_results.append(metrics)
            print(f" OK (JCT: {metrics['avg_jct']:.1f}s, Goodput: {metrics['cluster_goodput']:.1f})")
        
        results['greedy'] = {
            'trials': greedy_results,
            'statistics': self._aggregate_metrics(greedy_results),
        }
        
        # FIFO baseline
        print("\nFIFO BASELINE SCHEDULER")
        print("-" * 50)
        fifo_results = []
        for trial_id in range(num_trials):
            print(f"  Trial {trial_id + 1}/{num_trials}...", end='', flush=True)
            trial = benchmark_runner.run_fifo_trial(seed=trial_id * 1000, gpus_per_job=2)
            metrics = benchmark_runner.compute_metrics(trial['results'])
            fifo_results.append(metrics)
            print(f" OK (JCT: {metrics['avg_jct']:.1f}s, Goodput: {metrics['cluster_goodput']:.1f})")
        
        results['fifo'] = {
            'trials': fifo_results,
            'statistics': self._aggregate_metrics(fifo_results),
        }
        
        # RL scheduler
        print("\nRL-BASED POLLUX SCHEDULER")
        print("-" * 50)
        rl_results = []
        for trial_id in range(num_trials):
            print(f"  Trial {trial_id + 1}/{num_trials}...", end='', flush=True)
            trial = rl_runner.run_rl_trial(seed=trial_id * 1000, policy=policy)
            metrics = rl_runner.compute_metrics(trial['results'])
            rl_results.append(metrics)
            print(f" OK (JCT: {metrics['avg_jct']:.1f}s, Goodput: {metrics['cluster_goodput']:.1f})")
        
        results['rl'] = {
            'trials': rl_results,
            'statistics': self._aggregate_metrics(rl_results),
        }
        
        return results
    
    def _aggregate_metrics(self, trials: List[Dict]) -> Dict:
        """Aggregate metrics across trials."""
        if not trials:
            return {}
        
        metric_keys = trials[0].keys()
        aggregated = {}
        
        for key in metric_keys:
            values = [t[key] for t in trials]
            if isinstance(values[0], (int, float)):
                aggregated[f'{key}_mean'] = np.mean(values)
                aggregated[f'{key}_stddev'] = np.std(values) if len(values) > 1 else 0.0
        
        return aggregated
    
    def print_comparison(self, results: Dict):
        """Print comparison table."""
        print("\n" + "="*100)
        print("SCHEDULER COMPARISON: RL vs GREEDY vs FIFO")
        print("="*100)
        
        print(f"\nSimulation: {self.simulation_time:.0f}s, Job arrival λ={POISSON_LAMBDA:.6f} jobs/s")
        print(f"Cluster: {self.num_gpus} GPUs")
        print(f"Workloads: ResNet-50, BERT, CIFAR-10 (equal probability)\n")
        
        metrics = ['avg_jct', 'p50_jct', 'p99_jct', 'cluster_goodput']
        
        print(f"{'Metric':<20} {'RL':<25} {'Greedy':<25} {'FIFO':<25}")
        print("-" * 100)
        
        for metric in metrics:
            rl_mean = results['rl']['statistics'].get(f'{metric}_mean', 0)
            rl_std = results['rl']['statistics'].get(f'{metric}_stddev', 0)
            greedy_mean = results['greedy']['statistics'].get(f'{metric}_mean', 0)
            greedy_std = results['greedy']['statistics'].get(f'{metric}_stddev', 0)
            fifo_mean = results['fifo']['statistics'].get(f'{metric}_mean', 0)
            fifo_std = results['fifo']['statistics'].get(f'{metric}_stddev', 0)
            
            metric_name = metric.replace('_', ' ').title()
            print(f"{metric_name:<20} {rl_mean:>7.1f}±{rl_std:>5.1f}  {greedy_mean:>7.1f}±{greedy_std:>5.1f}  {fifo_mean:>7.1f}±{fifo_std:>5.1f}")
        
        print("\n" + "="*100)
        
        # Improvements
        print("\nRELATIVE IMPROVEMENTS (RL vs others):")
        print("-" * 50)
        
        for metric in ['avg_jct', 'p99_jct', 'cluster_goodput']:
            rl_mean = results['rl']['statistics'].get(f'{metric}_mean', 1)
            greedy_mean = results['greedy']['statistics'].get(f'{metric}_mean', 1)
            fifo_mean = results['fifo']['statistics'].get(f'{metric}_mean', 1)
            
            metric_name = metric.replace('_', ' ').title()
            
            if 'goodput' in metric:
                # Higher is better
                if greedy_mean > 0:
                    greedy_imp = (rl_mean - greedy_mean) / greedy_mean * 100
                else:
                    greedy_imp = 0
                if fifo_mean > 0:
                    fifo_imp = (rl_mean - fifo_mean) / fifo_mean * 100
                else:
                    fifo_imp = 0
            else:
                # Lower is better
                if greedy_mean > 0:
                    greedy_imp = (greedy_mean - rl_mean) / greedy_mean * 100
                else:
                    greedy_imp = 0
                if fifo_mean > 0:
                    fifo_imp = (fifo_mean - rl_mean) / fifo_mean * 100
                else:
                    fifo_imp = 0
            
            greedy_str = f"{greedy_imp:+.1f}%" if abs(greedy_imp) > 0.1 else "≈0%"
            fifo_str = f"{fifo_imp:+.1f}%" if abs(fifo_imp) > 0.1 else "≈0%"
            
            print(f"{metric_name:<20} vs Greedy: {greedy_str:>8}  vs FIFO: {fifo_str:>8}")


def main():
    """Run evaluation."""
    runner = RLBenchmarkRunner(num_gpus=8, simulation_time=SIMULATION_TIME)
    
    # Run benchmarks
    results = runner.run_benchmark_comparison(num_trials=3)
    
    # Print comparison
    runner.print_comparison(results)
    
    # Save raw results
    import json
    with open('rl_benchmark_results.json', 'w') as f:
        # Convert results to serializable format
        serializable = {}
        for scheduler, data in results.items():
            serializable[scheduler] = {
                'trials': data['trials'],
                'statistics': data['statistics'],
            }
        json.dump(serializable, f, indent=2)
    
    print(f"\nResults saved to rl_benchmark_results.json")


if __name__ == '__main__':
    main()
