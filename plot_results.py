"""Visualization script for scheduler comparison results."""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Dict


class SchedulerVisualizer:
    """Create visualizations of scheduler performance."""
    
    def __init__(self, results_file: str = 'rl_benchmark_results.json'):
        """Load results from JSON file."""
        with open(results_file, 'r') as f:
            self.results = json.load(f)
    
    def plot_jct_comparison(self, save_path: str = 'plot_jct_comparison.png'):
        """Plot JCT comparison across schedulers."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle('Job Completion Time Comparison', fontsize=16, fontweight='bold')
        
        schedulers = ['rl', 'greedy', 'fifo']
        colors = {'rl': '#2E86AB', 'greedy': '#A23B72', 'fifo': '#F18F01'}
        
        metrics = [
            ('avg_jct', 'Average JCT', 0),
            ('p50_jct', 'P50 JCT', 1),
            ('p99_jct', 'P99 JCT', 2),
        ]
        
        for metric, title, idx in metrics:
            ax = axes[idx]
            
            means = []
            stds = []
            labels = []
            
            for sched in schedulers:
                mean = self.results[sched]['statistics'].get(f'{metric}_mean', 0)
                std = self.results[sched]['statistics'].get(f'{metric}_stddev', 0)
                means.append(mean)
                stds.append(std)
                labels.append(sched.upper())
            
            bars = ax.bar(labels, means, yerr=stds, capsize=5, alpha=0.7,
                         color=[colors[s] for s in schedulers])
            
            ax.set_ylabel('Time (seconds)', fontsize=11)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            
            # Add value labels on bars
            for bar, mean, std in zip(bars, means, stds):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{mean:.1f}±{std:.1f}',
                       ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
    
    def plot_goodput_comparison(self, save_path: str = 'plot_goodput_comparison.png'):
        """Plot cluster goodput comparison."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        schedulers = ['rl', 'greedy', 'fifo']
        colors = {'rl': '#2E86AB', 'greedy': '#A23B72', 'fifo': '#F18F01'}
        
        means = []
        stds = []
        labels = []
        
        for sched in schedulers:
            mean = self.results[sched]['statistics'].get('cluster_goodput_mean', 0)
            std = self.results[sched]['statistics'].get('cluster_goodput_stddev', 0)
            means.append(mean)
            stds.append(std)
            labels.append(sched.upper())
        
        bars = ax.bar(labels, means, yerr=stds, capsize=5, alpha=0.7,
                     color=[colors[s] for s in schedulers], width=0.6)
        
        ax.set_ylabel('Goodput (samples/sec)', fontsize=12, fontweight='bold')
        ax.set_title('Cluster Goodput Comparison', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar, mean, std in zip(bars, means, stds):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{mean:.1f}±{std:.1f}',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
    
    def plot_percentile_comparison(self, save_path: str = 'plot_percentiles.png'):
        """Plot JCT percentile distributions."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        schedulers = ['rl', 'greedy', 'fifo']
        colors = {'rl': '#2E86AB', 'greedy': '#A23B72', 'fifo': '#F18F01'}
        
        x = np.arange(len(schedulers))
        width = 0.25
        
        metrics = [
            ('avg_jct', 'Avg', -width),
            ('p50_jct', 'P50', 0),
            ('p99_jct', 'P99', width),
        ]
        
        for metric, label, offset in metrics:
            values = [
                self.results[sched]['statistics'].get(f'{metric}_mean', 0)
                for sched in schedulers
            ]
            
            bars = ax.bar(x + offset, values, width, label=label, alpha=0.8)
            
            # Add value labels
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}',
                       ha='center', va='bottom', fontsize=9)
        
        ax.set_ylabel('JCT (seconds)', fontsize=12, fontweight='bold')
        ax.set_title('JCT Metrics Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([s.upper() for s in schedulers])
        ax.legend(loc='upper left', fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
    
    def plot_efficiency_frontiers(self, save_path: str = 'plot_efficiency_frontier.png'):
        """Plot efficiency frontier (JCT vs Goodput trade-off)."""
        fig, ax = plt.subplots(figsize=(10, 7))
        
        schedulers = ['rl', 'greedy', 'fifo']
        colors = {'rl': '#2E86AB', 'greedy': '#A23B72', 'fifo': '#F18F01'}
        markers = {'rl': 'o', 'greedy': 's', 'fifo': '^'}
        
        for sched in schedulers:
            jct = self.results[sched]['statistics'].get('avg_jct_mean', 0)
            goodput = self.results[sched]['statistics'].get('cluster_goodput_mean', 0)
            jct_std = self.results[sched]['statistics'].get('avg_jct_stddev', 0)
            goodput_std = self.results[sched]['statistics'].get('cluster_goodput_stddev', 0)
            
            ax.scatter(goodput, jct, s=300, color=colors[sched], marker=markers[sched],
                      label=sched.upper(), alpha=0.7, edgecolors='black', linewidth=2)
            
            # Add error bars
            ax.errorbar(goodput, jct, xerr=goodput_std, yerr=jct_std,
                       color=colors[sched], alpha=0.3, capsize=5, fmt='none')
        
        ax.set_xlabel('Cluster Goodput (samples/sec)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Average JCT (seconds)', fontsize=12, fontweight='bold')
        ax.set_title('Efficiency Frontier: JCT vs Goodput Trade-off', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=11)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
    
    def plot_trial_variance(self, save_path: str = 'plot_trial_variance.png'):
        """Plot variance across trials."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('Trial-by-Trial Variance', fontsize=16, fontweight='bold')
        
        schedulers = ['rl', 'greedy', 'fifo']
        
        # JCT variance
        ax = axes[0]
        for sched in schedulers:
            trials = self.results[sched]['trials']
            jcts = [t['avg_jct'] for t in trials]
            ax.plot(range(1, len(jcts) + 1), jcts, marker='o', label=sched.upper(), linewidth=2)
        
        ax.set_xlabel('Trial Number', fontsize=11)
        ax.set_ylabel('Average JCT (seconds)', fontsize=11)
        ax.set_title('JCT Across Trials', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # Goodput variance
        ax = axes[1]
        for sched in schedulers:
            trials = self.results[sched]['trials']
            goodputs = [t['cluster_goodput'] for t in trials]
            ax.plot(range(1, len(goodputs) + 1), goodputs, marker='s', label=sched.upper(), linewidth=2)
        
        ax.set_xlabel('Trial Number', fontsize=11)
        ax.set_ylabel('Cluster Goodput (samples/sec)', fontsize=11)
        ax.set_title('Goodput Across Trials', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
    
    def generate_all_plots(self):
        """Generate all visualization plots."""
        print("Generating visualizations...\n")
        self.plot_jct_comparison()
        self.plot_goodput_comparison()
        self.plot_percentile_comparison()
        self.plot_efficiency_frontiers()
        self.plot_trial_variance()
        print("\nAll plots generated successfully!")


def main():
    """Main visualization function."""
    try:
        visualizer = SchedulerVisualizer()
        visualizer.generate_all_plots()
    except FileNotFoundError:
        print("Error: rl_benchmark_results.json not found.")
        print("Please run 'python evaluate_rl.py' first to generate benchmark results.")


if __name__ == '__main__':
    main()
