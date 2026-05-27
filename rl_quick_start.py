#!/usr/bin/env python3
"""
Quick Start: Improved RL Training & Evaluation
Supports PPO and Actor-Critic approaches
"""

import sys
import subprocess
import json
import numpy as np
from pathlib import Path


def print_header(title):
    """Print formatted header"""
    print("\n" + "=" * 80)
    print(title.center(80))
    print("=" * 80 + "\n")


def print_results_table(title, results_dict):
    """Print comparison table"""
    print(f"\n{title}")
    print("-" * 80)
    
    # Collect all metrics
    all_metrics = set()
    for method_results in results_dict.values():
        all_metrics.update(method_results.keys())
    
    # Print header
    print(f"{'Metric':<20}", end='')
    for method in results_dict.keys():
        print(f"{method:>20}", end='')
    print()
    
    # Print rows
    for metric in sorted(all_metrics):
        if metric in ['avg_jct', 'p50_jct', 'p99_jct', 'cluster_goodput']:
            print(f"{metric:<20}", end='')
            for method in results_dict.keys():
                if metric in results_dict[method]:
                    vals = results_dict[method][metric]
                    if isinstance(vals, list) and len(vals) > 0:
                        mean = np.mean(vals)
                        std = np.std(vals)
                        print(f"{mean:7.2f}±{std:6.2f}", end='  ')
                    else:
                        print(f"{'N/A':>20}", end='')
                else:
                    print(f"{'N/A':>20}", end='')
            print()


def cmd_train_ppo(args):
    """Train PPO policy"""
    print_header("Training PPO Policy")
    
    num_episodes = int(args[0]) if args else 30
    print(f"Episodes: {num_episodes}\n")
    
    cmd = ['python', 'train_ppo_policy.py', str(num_episodes)]
    result = subprocess.run(cmd, cwd='.')
    return result.returncode


def cmd_train_ac(args):
    """Train Actor-Critic policy"""
    print_header("Training Actor-Critic Policy")
    
    num_episodes = int(args[0]) if args else 50
    print(f"Episodes: {num_episodes}\n")
    
    cmd = ['python', 'train_improved_rl.py', 'train', str(num_episodes)]
    result = subprocess.run(cmd, cwd='.')
    return result.returncode


def cmd_compare_ppo(args):
    """Compare PPO vs baselines"""
    print_header("Comprehensive Comparison: PPO vs Greedy vs FIFO")
    
    num_train = int(args[0]) if len(args) > 0 else 30
    num_eval = int(args[1]) if len(args) > 1 else 3
    
    print(f"Training episodes: {num_train}")
    print(f"Evaluation trials: {num_eval}\n")
    
    cmd = ['python', 'evaluate_ppo.py', str(num_train), str(num_eval)]
    result = subprocess.run(cmd, cwd='.')
    return result.returncode


def cmd_compare_ac(args):
    """Compare Actor-Critic vs baselines"""
    print_header("Comprehensive Comparison: Actor-Critic vs Greedy vs FIFO")
    
    num_train = int(args[0]) if len(args) > 0 else 50
    
    print(f"Training episodes: {num_train}\n")
    
    # Train
    print("Step 1: Training...")
    cmd = ['python', 'train_improved_rl.py', 'train', str(num_train)]
    subprocess.run(cmd, cwd='.')
    
    # Compare
    print("\nStep 2: Comparing...")
    cmd = ['python', 'train_improved_rl.py', 'compare']
    result = subprocess.run(cmd, cwd='.')
    
    return result.returncode


def cmd_quick_baseline(args):
    """Quick baseline: Greedy vs FIFO"""
    print_header("Quick Baseline: Greedy vs FIFO")
    
    print("Running 5 trials per scheduler (~5 minutes)...\n")
    
    cmd = ['python', 'quick_eval.py']
    result = subprocess.run(cmd, cwd='.')
    
    if result.returncode == 0:
        print("\n✓ Results saved to:")
        print("  - scheduler_comparison.csv (data)")
        print("  - scheduler_comparison.html (visualization)")
    
    return result.returncode


def cmd_view_results(args):
    """View latest results"""
    print_header("Latest Results")
    
    files_to_check = [
        ('scheduler_comparison.json', 'Baseline Results'),
        ('ppo_comparison_results.json', 'PPO Comparison'),
        ('scheduler_comparison.csv', 'CSV Data'),
    ]
    
    for filename, label in files_to_check:
        path = Path(filename)
        if path.exists():
            print(f"✓ {label}: {filename}")
            print(f"  Size: {path.stat().st_size / 1024:.1f} KB")
        else:
            print(f"✗ {label}: {filename} (not found)")
    
    # Try to load and display results
    if Path('scheduler_comparison.csv').exists():
        print("\n" + "-" * 80)
        print("Baseline Results (CSV)")
        print("-" * 80)
        with open('scheduler_comparison.csv') as f:
            print(f.read())
    
    return 0


def cmd_help(args):
    """Show help"""
    print_header("Improved RL Training - Quick Start")
    
    help_text = """
QUICK COMMANDS:

  python rl_quick_start.py baseline      Run quick baseline (Greedy vs FIFO)
  python rl_quick_start.py ppo [N]       Train PPO for N episodes (default: 30)
  python rl_quick_start.py ac [N]        Train Actor-Critic for N episodes (default: 50)
  python rl_quick_start.py compare-ppo   Full PPO comparison (train + eval)
  python rl_quick_start.py compare-ac    Full AC comparison (train + eval)
  python rl_quick_start.py results       View latest results
  python rl_quick_start.py help          Show this help

DETAILED EXAMPLES:

  # 1. Get baseline metrics (no training)
  python rl_quick_start.py baseline

  # 2. Train PPO for 50 episodes and compare
  python rl_quick_start.py compare-ppo 50 5
     (50 training episodes, 5 eval trials)

  # 3. Train Actor-Critic for 100 episodes
  python rl_quick_start.py ac 100

  # 4. Check results
  python rl_quick_start.py results

EXPECTED RUNTIME:

  baseline         ~5 minutes   (no training)
  ppo 30           ~15 minutes  (training + checkpoint saves)
  ac 50            ~25 minutes  (training + checkpoint saves)
  compare-ppo 30 3 ~20 minutes  (includes full comparison)

EXPECTED RESULTS:

  Greedy (baseline): 4.5s avg JCT, 255 goodput
  PPO (trained):     4.2-4.5s JCT, 250-270 goodput (should match/beat Greedy)
  AC (trained):      4.3-4.6s JCT, 245-265 goodput (should be close to Greedy)

FILES GENERATED:

  *.pkl             - Trained policy weights
  *.json            - Benchmark results (machine-readable)
  *.csv             - Summary statistics
  *.html            - Interactive visualization

TROUBLESHOOTING:

  ImportError: Check all files are in current directory
  Out of Memory: Reduce simulation_time in pollux_config.py
  Slow Training: Reduce num_episodes or set SIMULATION_TIME=3600 (1 hour)

COMPARING APPROACHES:

  To see which works best:
  1. Run: python rl_quick_start.py baseline         (get baseline)
  2. Run: python rl_quick_start.py compare-ppo 30 3 (evaluate PPO)
  3. Run: python rl_quick_start.py compare-ac 30    (evaluate AC)
  4. Run: python rl_quick_start.py results          (view all metrics)

NEXT STEPS:

  - Read PPO_IMPROVEMENTS.md for technical details
  - Customize reward in train_ppo_policy.py: compute_reward_shaped()
  - Tune hyperparameters: pollux_ppo_agent.py, pollux_improved_rl.py
  - Enable visualization: python generate_html_report.py (after benchmarks)
    """
    
    print(help_text)
    return 0


def main():
    """Main entry point"""
    
    commands = {
        'baseline': cmd_quick_baseline,
        'ppo': cmd_train_ppo,
        'ac': cmd_train_ac,
        'compare-ppo': cmd_compare_ppo,
        'compare-ac': cmd_compare_ac,
        'results': cmd_view_results,
        'help': cmd_help,
        '-h': cmd_help,
        '--help': cmd_help,
    }
    
    if len(sys.argv) < 2:
        return cmd_help([])
    
    cmd = sys.argv[1]
    args = sys.argv[2:]
    
    if cmd not in commands:
        print(f"❌ Unknown command: {cmd}")
        print(f"Available commands: {', '.join(commands.keys())}")
        return 1
    
    try:
        return commands[cmd](args)
    except KeyboardInterrupt:
        print("\n\n⚠ Interrupted by user")
        return 130
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit(main())
