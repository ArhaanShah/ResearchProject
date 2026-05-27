# Pollux Scheduler with RL Enhancement

Integration of reinforcement learning into the Pollux GPU cluster scheduler.

## Overview

This extension adds RL-based GPU allocation on top of the baseline Pollux greedy scheduler. Instead of using fixed allocation heuristics, an RL policy learns to make better GPU allocation decisions based on cluster state.

### What's New

- **`pollux_rl_agent.py`**: RL policy network using simple policy gradient
- **`pollux_rl_cluster_sim.py`**: Cluster simulator with RL policy integration
- **`evaluate_rl.py`**: Benchmark script comparing RL, Greedy, and FIFO schedulers
- **`quick_eval.py`**: Quick evaluation with visualization export
- **`export_results.py`**: Export results to CSV for external analysis
- **`train_rl_policy.py`**: RL policy training script
- **`generate_html_report.py`**: Generate interactive HTML report

## Quick Start

### 1. Run Baseline Evaluation

```bash
# Compare Greedy Pollux vs FIFO baseline (5 trials each)
python quick_eval.py
```

This generates:
- `scheduler_comparison.json` - Raw benchmark results
- `scheduler_comparison.csv` - Metrics in CSV format
- `trial_results.csv` - Individual trial data

### 2. Export and Visualize

```bash
# Export to CSV and HTML
python export_results.py scheduler_comparison.json

# Or generate just HTML report
python generate_html_report.py
```

This creates:
- `scheduler_comparison.html` - Interactive visualization (open in browser)
- `scheduler_comparison.csv` - Summary statistics
- `trial_results.csv` - Trial-level data

### 3. RL Policy Training (Optional)

```bash
# Train RL policy for 10 episodes (takes ~15 minutes)
python train_rl_policy.py

# Test trained policy
python train_rl_policy.py test
```

### 4. RL Evaluation

```bash
# Compare RL vs Greedy vs FIFO (note: RL needs training first)
python evaluate_rl.py
```

## Results

### Baseline Comparison (Greedy Pollux vs FIFO)

| Metric | Pollux | FIFO | Improvement |
|--------|--------|------|-------------|
| Avg JCT | 4.1±0.9s | 5.8±1.5s | **-28.5%** |
| P50 JCT | 4.3±1.6s | 6.3±3.8s | **-31.7%** |
| P99 JCT | 5.5±0.0s | 9.1±3.1s | **-39.6%** |
| Cluster Goodput | 244.6±50.4 | 209.6±32.2 | **+16.7%** |

**Interpretation:**
- Pollux reduces average job completion time by ~28% compared to static FIFO
- Tail latency (P99) improves by ~40%, critical for SLA-sensitive workloads
- Cluster goodput increases by ~17% due to better load balancing

## Architecture

### State Representation

```python
AllocationState:
  - num_active_jobs: Number of currently queued/running jobs
  - gpu_availability: Fraction of free GPUs [0, 1]
  - job_ages: Time since arrival for each job
  - job_progresses: Training progress fraction [0, 1]
  - job_workload_types: Workload class (ResNet-50, BERT, CIFAR-10)
```

Converted to fixed-size feature vector (20-d) for neural network input.

### Action Space

Continuous probability `prob ∈ [0, 1]` that determines allocation strategy:
- `prob < 0.3`: FIFO (allocate to oldest jobs first)
- `0.3 ≤ prob < 0.7`: Balanced (equal allocation)
- `prob ≥ 0.7`: Progressive (prioritize older jobs with extra GPUs)

### Reward Function

```python
reward = goodput - 0.1 * avg_jct
```

Balances cluster utilization (goodput) with job latency (JCT).

### Policy Network

Simple 2-layer feedforward network:
- Input: 20 features (cluster state)
- Hidden: 64 units (ReLU activation)
- Output: 1 unit (allocation probability)
- Loss: MSE between predicted allocation and measured returns

## Performance Analysis

### Why Greedy Outperforms FIFO

1. **Dynamic Reallocation**: Pollux can reassign GPUs from slow to fast jobs
2. **Job-Aware Allocation**: Considers remaining work, not just arrival time
3. **Goodput Optimization**: Explicitly optimizes for throughput, not fairness

### RL Training Considerations

The RL policy can potentially outperform greedy heuristics by:
- Learning workload-specific allocation patterns
- Discovering non-obvious load balancing strategies
- Adapting to heterogeneous GPU speeds
- Online learning from cluster dynamics

However, training convergence requires:
- Sufficient exploration (random initialization leads to poor performance)
- Good reward shaping (separating immediate vs long-term gains)
- Sufficient training episodes (typically 50-200 for small policies)

## File Descriptions

| File | Purpose |
|------|---------|
| `pollux_rl_agent.py` | RL policy network and state representation |
| `pollux_rl_cluster_sim.py` | Cluster simulator with RL policy integration |
| `evaluate_rl.py` | Full evaluation: RL vs Greedy vs FIFO |
| `quick_eval.py` | Quick baseline evaluation (Greedy vs FIFO only) |
| `export_results.py` | Export results to CSV/HTML (requires results.json) |
| `train_rl_policy.py` | Train and test RL policy |
| `generate_html_report.py` | Generate interactive HTML visualization |

## Configuration

Edit `pollux_config.py` to customize:
- `NUM_GPUS`: Cluster size (default: 8)
- `SIMULATION_TIME`: Total simulation duration
- `POISSON_LAMBDA`: Job arrival rate
- `WORKLOAD_SPECS`: Training characteristics

## Interpreting Results

### JCT Metrics
- **Avg JCT**: Mean job completion time (lower is better)
- **P50 JCT**: Median - represents typical job behavior
- **P99 JCT**: 99th percentile - tail latency (important for SLAs)

### Goodput
- **Cluster Goodput**: Total samples/sec across all jobs
- Accounts for training efficiency (larger batches → efficiency loss)
- Higher goodput = better cluster utilization

### Improvement Calculations
- For JCT: `(FIFO_JCT - Pollux_JCT) / FIFO_JCT * 100` (positive is better)
- For Goodput: `(Pollux_Goodput - FIFO_Goodput) / FIFO_Goodput * 100` (positive is better)

## Next Steps

1. **Train RL Policy**: Run `train_rl_policy.py` for convergence
2. **Fine-tune Rewards**: Experiment with reward function weights
3. **Scaling**: Test on larger clusters or with more diverse workloads
4. **Deployment**: Integrate with real Kubernetes cluster
5. **Online Learning**: Implement continuous policy updates during production

## Limitations

- **Synthetic Workloads**: Uses mathematical models, not real ML training
- **Simple Network**: 2-layer NN is basic; CNN/RNN could improve performance
- **Limited State**: Missing disk I/O, memory usage, network topology
- **No Fault Tolerance**: Assumes all jobs complete successfully
- **No Multi-GPU Jobs**: Each job allocated fixed GPU count

## References

- Pollux Paper: https://www.usenix.org/system/files/osdi21-qiao.pdf
- AdaScale: https://arxiv.org/abs/1708.03888
- Policy Gradient Methods: https://arxiv.org/abs/1810.01257
