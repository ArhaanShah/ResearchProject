"""Benchmark harness for evaluating Pollux vs FIFO schedulers."""

import random
import json
import statistics
from typing import Dict, List, Tuple
from pollux_cluster_sim import ClusterSimulator
from pollux_cluster_sim_fifo import ClusterSimulatorFIFO
from pollux_sched import PolluxSched
from pollux_config import SIMULATION_TIME, POISSON_LAMBDA


class BenchmarkRunner:
    """Runs benchmarks comparing Pollux and FIFO schedulers."""
    
    def __init__(self, num_gpus: int = 8, simulation_time: float = SIMULATION_TIME):
        """Initialize benchmark runner."""
        self.num_gpus = num_gpus
        self.simulation_time = simulation_time
    
    def run_pollux_trial(self, seed: int) -> Dict:
        """Run single Pollux scheduler trial."""
        random.seed(seed)
        
        scheduler = PolluxSched(num_gpus=self.num_gpus)
        simulator = ClusterSimulator(num_gpus=self.num_gpus, scheduler=scheduler)
        
        results = simulator.simulate(self.simulation_time, POISSON_LAMBDA)
        
        return {
            'scheduler': 'pollux',
            'seed': seed,
            'results': results,
        }
    
    def run_fifo_trial(self, seed: int, gpus_per_job: int = 2) -> Dict:
        """Run single FIFO scheduler trial."""
        random.seed(seed)
        
        simulator = ClusterSimulatorFIFO(
            num_gpus=self.num_gpus,
            gpus_per_job=gpus_per_job
        )
        
        results = simulator.simulate(self.simulation_time, POISSON_LAMBDA)
        
        return {
            'scheduler': 'fifo',
            'seed': seed,
            'gpus_per_job': gpus_per_job,
            'results': results,
        }
    
    def compute_metrics(self, results: Dict) -> Dict:
        """
        Compute metrics from trial results.
        
        Returns:
            Dictionary with metrics: avg_jct, p50_jct, p99_jct, cluster_goodput
        """
        jct_values = results['jct_values']
        
        if not jct_values:
            return {
                'num_completed': 0,
                'avg_jct': 0.0,
                'p50_jct': 0.0,
                'p99_jct': 0.0,
                'cluster_goodput': 0.0,
            }
        
        # Sort JCT for percentiles
        jct_sorted = sorted(jct_values)
        
        # Compute percentiles
        p50_idx = int(len(jct_sorted) * 0.50)
        p99_idx = int(len(jct_sorted) * 0.99)
        p50_jct = jct_sorted[p50_idx] if p50_idx < len(jct_sorted) else jct_sorted[-1]
        p99_jct = jct_sorted[p99_idx] if p99_idx < len(jct_sorted) else jct_sorted[-1]
        
        metrics = {
            'num_completed': len(jct_values),
            'avg_jct': statistics.mean(jct_values),
            'p50_jct': p50_jct,
            'p99_jct': p99_jct,
            'cluster_goodput': results['cluster_goodput'],
            'total_samples': results['total_samples'],
        }
        
        return metrics
    
    def run_benchmark_series(self, num_trials: int = 5, gpus_per_job: int = 2) -> Tuple[Dict, Dict]:
        """
        Run multiple trials for both Pollux and FIFO.
        
        Returns:
            Tuple of (pollux_results, fifo_results), each containing:
            - trials: List of individual trial metrics
            - mean: Mean of each metric
            - stddev: Standard deviation of each metric
        """
        pollux_trials = []
        fifo_trials = []
        
        print(f"Running {num_trials} trials for each scheduler...")
        
        for trial_id in range(num_trials):
            print(f"  Trial {trial_id + 1}/{num_trials}: Pollux...", end='', flush=True)
            trial_result = self.run_pollux_trial(seed=trial_id * 1000)
            metrics = self.compute_metrics(trial_result['results'])
            pollux_trials.append(metrics)
            print(f" OK (JCT: {metrics['avg_jct']:.1f}s, Goodput: {metrics['cluster_goodput']:.1f} samples/s)")
            
            print(f"  Trial {trial_id + 1}/{num_trials}: FIFO...", end='', flush=True)
            trial_result = self.run_fifo_trial(seed=trial_id * 1000, gpus_per_job=gpus_per_job)
            metrics = self.compute_metrics(trial_result['results'])
            fifo_trials.append(metrics)
            print(f" OK (JCT: {metrics['avg_jct']:.1f}s, Goodput: {metrics['cluster_goodput']:.1f} samples/s)")
        
        # Compute statistics
        def aggregate_metrics(trials):
            if not trials:
                return {}
            
            metric_keys = trials[0].keys()
            aggregated = {}
            
            for key in metric_keys:
                values = [t[key] for t in trials]
                if isinstance(values[0], (int, float)):
                    aggregated[f'{key}_mean'] = statistics.mean(values)
                    aggregated[f'{key}_stddev'] = statistics.stdev(values) if len(values) > 1 else 0.0
            
            return aggregated
        
        pollux_stats = aggregate_metrics(pollux_trials)
        fifo_stats = aggregate_metrics(fifo_trials)
        
        pollux_results = {
            'trials': pollux_trials,
            'statistics': pollux_stats,
        }
        
        fifo_results = {
            'trials': fifo_trials,
            'statistics': fifo_stats,
        }
        
        return pollux_results, fifo_results
    
    def print_comparison(self, pollux_results: Dict, fifo_results: Dict):
        """Print side-by-side comparison of results."""
        print("\n" + "="*80)
        print("BENCHMARK RESULTS SUMMARY")
        print("="*80)
        
        print(f"\nSimulation Parameters:")
        print(f"  Total simulation time: {self.simulation_time:.0f} seconds")
        print(f"  Job arrival rate: {POISSON_LAMBDA:.6f} jobs/sec (≈1 job every {1/POISSON_LAMBDA:.0f}s)")
        print(f"  Cluster size: {self.num_gpus} GPUs")
        
        print(f"\nWorkloads: ResNet-50, BERT, CIFAR-10 CNN (equal probability)")
        
        metrics_to_compare = ['avg_jct', 'p50_jct', 'p99_jct', 'cluster_goodput']
        
        print(f"\n{'Metric':<25} {'Pollux':<30} {'FIFO':<30} {'Improvement':<15}")
        print("-" * 100)
        
        for metric in metrics_to_compare:
            pollux_mean = pollux_results['statistics'].get(f'{metric}_mean', 0)
            pollux_stddev = pollux_results['statistics'].get(f'{metric}_stddev', 0)
            
            fifo_mean = fifo_results['statistics'].get(f'{metric}_mean', 0)
            fifo_stddev = fifo_results['statistics'].get(f'{metric}_stddev', 0)
            
            if pollux_mean > 0 and fifo_mean > 0:
                # For goodput, higher is better; for JCT, lower is better
                if 'goodput' in metric:
                    improvement = (pollux_mean - fifo_mean) / fifo_mean * 100
                    improvement_str = f"+{improvement:.1f}%" if improvement > 0 else f"{improvement:.1f}%"
                else:
                    improvement = (fifo_mean - pollux_mean) / fifo_mean * 100
                    improvement_str = f"-{improvement:.1f}%" if improvement > 0 else f"+{abs(improvement):.1f}%"
            else:
                improvement_str = "N/A"
            
            metric_name = metric.replace('_', ' ').title()
            print(f"{metric_name:<25} {pollux_mean:>8.1f}±{pollux_stddev:>6.1f}  {fifo_mean:>8.1f}±{fifo_stddev:>6.1f}  {improvement_str:>15}")
        
        print("\n" + "="*80)
    
    def save_results(self, filename: str, pollux_results: Dict, fifo_results: Dict):
        """Save benchmark results to JSON file."""
        output = {
            'simulation_params': {
                'total_time': self.simulation_time,
                'lambda_rate': POISSON_LAMBDA,
                'num_gpus': self.num_gpus,
            },
            'pollux': pollux_results,
            'fifo': fifo_results,
        }
        
        with open(filename, 'w') as f:
            json.dump(output, f, indent=2)
        
        print(f"\nResults saved to {filename}")


if __name__ == '__main__':
    runner = BenchmarkRunner(num_gpus=8, simulation_time=SIMULATION_TIME)
    
    # Run benchmarks
    pollux_results, fifo_results = runner.run_benchmark_series(num_trials=5, gpus_per_job=2)
    
    # Print comparison
    runner.print_comparison(pollux_results, fifo_results)
    
    # Save results
    runner.save_results('benchmark_results.json', pollux_results, fifo_results)
