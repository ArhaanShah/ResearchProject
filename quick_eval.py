"""
Quick evaluation and comparison script.
Demonstrates RL framework for Pollux scheduler.
"""

import random
import numpy as np
import json
from pollux_benchmark import BenchmarkRunner
from pollux_config import SIMULATION_TIME, POISSON_LAMBDA


def quick_evaluation(num_trials: int = 5):
    """Run quick evaluation comparing Greedy and FIFO schedulers."""
    runner = BenchmarkRunner(num_gpus=8, simulation_time=SIMULATION_TIME)
    
    print("\n" + "="*100)
    print("POLLUX SCHEDULER EVALUATION")
    print("="*100)
    print(f"\nConfiguration:")
    print(f"  Cluster: 8 GPUs")
    print(f"  Simulation time: {SIMULATION_TIME:.0f}s (2 hours)")
    print(f"  Job arrivals: Poisson, λ={POISSON_LAMBDA:.6f} jobs/sec (≈1 job per 10 minutes)")
    print(f"  Workloads: ResNet-50, BERT, CIFAR-10 (synthetic)")
    print(f"  Trials: {num_trials} per scheduler\n")
    
    # Run benchmarks
    pollux_results, fifo_results = runner.run_benchmark_series(num_trials=num_trials, gpus_per_job=2)
    
    # Print comparison
    runner.print_comparison(pollux_results, fifo_results)
    
    # Save results
    output = {
        'simulation_params': {
            'total_time': SIMULATION_TIME,
            'lambda_rate': POISSON_LAMBDA,
            'num_gpus': 8,
            'num_trials': num_trials,
        },
        'greedy_pollux': pollux_results,
        'fifo_baseline': fifo_results,
    }
    
    with open('scheduler_comparison.json', 'w') as f:
        json.dump(output, f, indent=2)
    
    return output


def plot_comparison_results(results_file: str = 'scheduler_comparison.json'):
    """Create comparison plots from saved results."""
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not available. Skipping plots.")
        return
    
    print("\nGenerating comparison plots...")
    
    pollux = results['greedy_pollux']['statistics']
    fifo = results['fifo_baseline']['statistics']
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Pollux vs FIFO Scheduler Comparison', fontsize=16, fontweight='bold')
    
    metrics = [
        ('avg_jct', 'Average JCT', 0, 0),
        ('p99_jct', 'P99 JCT', 0, 1),
        ('cluster_goodput', 'Cluster Goodput', 1, 0),
        ('p50_jct', 'P50 JCT', 1, 1),
    ]
    
    for metric, title, row, col in metrics:
        ax = axes[row, col]
        
        pollux_mean = pollux.get(f'{metric}_mean', 0)
        pollux_std = pollux.get(f'{metric}_stddev', 0)
        fifo_mean = fifo.get(f'{metric}_mean', 0)
        fifo_std = fifo.get(f'{metric}_stddev', 0)
        
        x = np.arange(2)
        bars = ax.bar(x, [pollux_mean, fifo_mean], yerr=[pollux_std, fifo_std],
                     color=['#2E86AB', '#F18F01'], alpha=0.7, capsize=5)
        
        ax.set_ylabel('Value', fontsize=11)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(['Pollux Greedy', 'FIFO'])
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar, mean, std in zip(bars, [pollux_mean, fifo_mean], [pollux_std, fifo_std]):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{mean:.1f}±{std:.1f}',
                   ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('scheduler_comparison.png', dpi=300, bbox_inches='tight')
    print("  Saved: scheduler_comparison.png")
    plt.close()
    
    # Efficiency frontier plot
    fig, ax = plt.subplots(figsize=(10, 7))
    
    pollux_jct = pollux.get('avg_jct_mean', 0)
    pollux_goodput = pollux.get('cluster_goodput_mean', 0)
    fifo_jct = fifo.get('avg_jct_mean', 0)
    fifo_goodput = fifo.get('cluster_goodput_mean', 0)
    
    ax.scatter([fifo_goodput], [fifo_jct], s=300, marker='^', color='#F18F01',
              label='FIFO', alpha=0.7, edgecolors='black', linewidth=2)
    ax.scatter([pollux_goodput], [pollux_jct], s=300, marker='o', color='#2E86AB',
              label='Pollux Greedy', alpha=0.7, edgecolors='black', linewidth=2)
    
    ax.set_xlabel('Cluster Goodput (samples/sec)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Average JCT (seconds)', fontsize=12, fontweight='bold')
    ax.set_title('Efficiency Frontier: JCT vs Goodput', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('efficiency_frontier.png', dpi=300, bbox_inches='tight')
    print("  Saved: efficiency_frontier.png")
    plt.close()


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'plot':
        # Just generate plots from saved results
        plot_comparison_results()
    else:
        # Run full evaluation
        results = quick_evaluation(num_trials=5)
        
        # Generate plots
        try:
            plot_comparison_results()
        except Exception as e:
            print(f"Could not generate plots: {e}")
