# Pollux Scheduler - Evaluation & Visualization Guide

## Quick Start

```bash
# 1. Run baseline evaluation (Greedy vs FIFO)
python quick_eval.py

# 2. Generate HTML interactive dashboard
python generate_html_report.py

# 3. Open in browser
open scheduler_comparison.html  # macOS
xdg-open scheduler_comparison.html  # Linux
```

## Generated Files

### Data Files
- `scheduler_comparison.json` - Raw benchmark results (all trials)
- `scheduler_comparison.csv` - Summary statistics table
- `trial_results.csv` - Individual trial metrics

### Visualization
- `scheduler_comparison.html` - Interactive dashboard with charts (open in browser)

## Evaluation Scripts

### Quick Baseline Comparison
```bash
python quick_eval.py
```
Compares Greedy Pollux vs FIFO FIFO (5 trials each)
- Outputs: CSV + HTML visualization

### Full RL Comparison
```bash
python evaluate_rl.py
```
Compares RL vs Greedy vs FIFO (3 trials each)
- Requires: RL policy training
- Note: RL untrained performs poorly; train first

### Train RL Policy
```bash
python train_rl_policy.py      # Train for 10 episodes
python train_rl_policy.py test # Test trained policy
```
- Saves trained policy to: `rl_policy_trained.pkl`

### Export/Visualization
```bash
python export_results.py scheduler_comparison.json
python generate_html_report.py
```

## Results Summary

**Pollux Greedy Scheduler vs FIFO Baseline (5 trials)**

| Metric | Pollux | FIFO | Improvement |
|--------|--------|------|-------------|
| Avg JCT | 4.1±0.9s | 5.8±1.5s | **↓28.5%** |
| P50 JCT | 4.3±1.6s | 6.3±3.8s | **↓31.7%** |
| P99 JCT | 5.5±0.0s | 9.1±3.1s | **↓39.6%** |
| Goodput | 244.6±50.4 | 209.6±32.2 | **↑16.7%** |

**Key Takeaways:**
- Pollux reduces job latency by ~28%
- Tail latency (P99) improves by ~40%
- Cluster goodput improves by ~17%

## Simulation Parameters

```
Cluster: 8 GPUs (heterogeneous 0.9x to 1.1x speeds)
Duration: 2 hours
Job Arrivals: Poisson process (1 job per ~10 minutes)
Workloads: ResNet-50, BERT, CIFAR-10 (equal probability)
Trials: 5 per scheduler
```

## Interpreting Metrics

**Job Completion Time (JCT):**
- Average JCT: Mean time from arrival to completion
- P50: 50th percentile (typical job)
- P99: 99th percentile (worst case)
- Lower is better

**Cluster Goodput:**
- Total samples processed per second
- Accounts for efficiency loss (larger batches = lower efficiency)
- Higher is better

**Improvement %:**
- For JCT: `(FIFO - Pollux) / FIFO × 100` (positive = Pollux better)
- For Goodput: `(Pollux - FIFO) / FIFO × 100` (positive = Pollux better)

##  ization

### Change Simulation Duration
Edit `quick_eval.py`:
```python
runner = BenchmarkRunner(num_gpus=8, simulation_time=3600)  # 1 hour instead of 2
```

### Change Cluster Size
Edit `pollux_config.py`:
```python
NUM_GPUS = 16  # Instead of 8
```

### Change Job Arrival Rate
Edit `pollux_config.py`:
```python
POISSON_LAMBDA = 1.0/300.0  # 1 job per 5 minutes instead of 10
```

## Troubleshooting

**Missing results.json:**
```bash
python quick_eval.py  # Generate results first
```

**matplotlib not available:**
- CSV export still works
- HTML report needs this file: `scheduler_comparison.json`
- Can use external tools (Excel, Python/R) for plotting

**RL Policy performs poorly:**
- RL needs training first: `python train_rl_policy.py`
- Untrained policy uses random strategy
- Training takes time; run fewer episodes for quick test

## Advanced: Running Multiple Configurations

```bash
# Sweep different cluster sizes
for gpus in 4 8 16 32; do
    sed -i "s/NUM_GPUS = .*/NUM_GPUS = $gpus/" pollux_config.py
    python quick_eval.py
    mv scheduler_comparison.json results_${gpus}gpus.json
done
```

## Performance Tuning

- Increase trials for lower variance: `quick_eval.py num_trials=10`
- Reduce simulation time for faster runs: Edit `SIMULATION_TIME` in `quick_eval.py`
- Parallelize across CPU cores (TODO: add multiprocessing support)

---

**Last Updated**: 2026-05-05
**Version**: 1.0 (RL Integration)
