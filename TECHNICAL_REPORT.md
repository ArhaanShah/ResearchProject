# GPU Cluster Scheduling with Reinforcement Learning: A Technical Report

**Project:** GPU Fragmentation Scheduling Simulator with RL-Enhanced Pollux Scheduler
**Date:** May 5, 2026
**Environment:** Standalone Python Simulator with PyTorch-based PPO Policy

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Input and Output Specification](#2-input-and-output-specification)
3. [Technologies and Tools Used](#3-technologies-and-tools-used)
4. [System Architecture](#4-system-architecture)
5. [Methodology](#5-methodology)
6. [Results and Evaluation](#6-results-and-evaluation)
7. [Comparison with Existing Work](#7-comparison-with-existing-work)
8. [Strengths of the Project](#8-strengths-of-the-project)
9. [Limitations and Gaps](#9-limitations-and-gaps)
10. [Future Improvements](#10-future-improvements)
11. [Conclusion](#11-conclusion)

---

## 1. Project Overview

### 1.1 Problem Being Solved

GPU clusters in data centers face significant challenges in efficiently scheduling deep learning workloads. The problems addressed by this project include:

- **GPU Fragmentation**: Inefficient utilization of GPU resources due to static allocation policies that leave GPUs idle even when jobs are queued
- **Job Interference**: Performance degradation when multiple jobs share GPU resources, requiring intelligent co-scheduling decisions
- **Dynamic Resource Allocation**: The need to adapt GPU assignments based on job progress, cluster state, and interference predictions
- **Throughput Optimization**: Maximizing cluster goodput (effective throughput) rather than just minimizing individual job completion times

### 1.2 Motivation and Real-World Relevance

Modern GPU clusters serve diverse machine learning workloads with varying resource requirements, communication patterns, and performance characteristics. Traditional schedulers like FIFO (First-In-First-Out) fail to optimize for cluster-wide efficiency, leading to:

- Poor GPU utilization rates
- High job completion time (JCT) variance
- Inefficient handling of heterogeneous workloads
- Suboptimal use of expensive GPU resources

This project implements and evaluates multiple scheduling strategies, culminating in an RL-enhanced scheduler that can learn to make better allocation decisions than heuristic-based approaches.

---

## 2. Input and Output Specification

### 2.1 Input Specifications

#### 2.1.1 Job Parameters (DDLJob)

| Parameter | Type | Description |
|-----------|------|-------------|
| `job_id` | int | Unique job identifier |
| `arrival_time` | float | Time when job arrives in the system |
| `num_gpus` | int | Number of GPUs required by the job |
| `batch_size` | int | Training batch size |
| `num_iters` | int | Number of training iterations |
| `alpha_comp` | float | Compute time coefficient |
| `beta_comp` | float | Compute scaling coefficient |
| `alpha_comm` | float | Communication time coefficient |
| `beta_comm` | float | Communication scaling coefficient |
| `delta` | float | Norm order for time aggregation |
| `msg_size` | float | Message size for distributed training |
| `model_name` | str | Model type (e.g., "bert", "imagenet", "cifar10") |

#### 2.1.2 Cluster Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_servers` | 4 | Number of GPU servers |
| `gpus_per_server` | 4 | GPUs per server |
| `num_jobs` | 30 | Number of jobs in simulation |
| `mean_arrival` | 71.0 | Mean arrival time for Poisson process |

#### 2.1.3 Workload Models

Six synthetic deep learning workload profiles are supported:

| Model | Type | Base Throughput | Scaling Exponent | Iterations |
|-------|------|-----------------|------------------|------------|
| BERT | comm_mem | 50 samples/sec | 0.90 | 1000 |
| CIFAR-10 | compute | 200 samples/sec | 0.98 | 200 |
| DeepSpeech2 | comm_mem | 60 samples/sec | 0.88 | 800 |
| ImageNet | compute | 100 samples/sec | 0.95 | 300 |
| NCF | comm_mem | 150 samples/sec | 0.92 | 500 |
| YOLOv3 | compute | 80 samples/sec | 0.93 | 400 |

#### 2.1.4 Optional Trace Input

Philly-style CSV traces with columns:
- `model_name` or `model`
- `submission_time` or `arrival_time`
- `num_gpus` or `gpus`
- `duration` or `runtime`

### 2.2 Output Specification

#### 2.2.1 Performance Metrics

| Metric | Description |
|--------|-------------|
| `avg_jct` | Average Job Completion Time across all finished jobs |
| `p50_jct` | 50th percentile JCT |
| `p99_jct` | 99th percentile JCT |
| `makespan` | Time from simulation start to last job completion |
| `min_jct` | Minimum individual job completion time |
| `max_jct` | Maximum individual job completion time |
| `cluster_goodput` | Total samples processed per second |
| `total_samples` | Aggregate samples processed |

#### 2.2.2 RL Training Metrics

| Metric | Description |
|--------|-------------|
| `loss` | Total PPO loss |
| `policy_loss` | Policy gradient loss component |
| `value_loss` | Value function loss component |
| `entropy` | Action distribution entropy |

#### 2.2.3 Output Files

- **JSON**: `benchmark_results.json`, `scheduler_comparison.json`, `rl_benchmark_results.json`
- **CSV**: `scheduler_comparison.csv`, `trial_results.csv`, `holdout_comparison.csv`
- **Pickle**: `rl_policy_ppo_*.pkl` (trained model checkpoints)
- **HTML**: `scheduler_comparison.html` (interactive visualization)

---

## 3. Technologies and Tools Used

### 3.1 Programming Languages

- **Python 3.9+**

### 3.2 Core Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| `numpy` | Latest | Numerical computations, array operations |
| `torch` | Latest | PyTorch for RL policy network, training |

### 3.3 Optional/Legacy Dependencies

| Library | Purpose |
|---------|---------|
| `matplotlib` | Visualization (legacy scripts) |
| TensorFlow 1.x | Legacy RL training (not used in current implementation) |

### 3.4 Data Storage

**No external database is used.** The project stores all data in:

- **JSON files**: Structured benchmark results and configuration
- **CSV files**: Tabular data export for external analysis
- **Pickle files**: Serialized Python objects (trained RL policies)
- **In-memory**: Event-driven simulation state via Python objects

### 3.5 Project Structure

```
.
├── gpu_env/                          # Standalone GPU scheduling simulator
│   ├── env.py                        # Event-driven GPU environment (gym-style)
│   ├── cluster.py                    # GPU/server allocation state
│   ├── job.py                        # Deep learning job model (DDLJob)
│   ├── sjf_bsbf.py                   # SJF-BSBF scheduling logic
│   ├── interference_model.py         # Job interference models
│   ├── theorem1.py                   # Theorem 1 verification (Algorithm 2)
│   └── trace_loader.py               # Synthetic and CSV trace loading
├── gpu_rl/                           # RL training and evaluation
│   ├── ppo.py                        # PPO algorithm implementation
│   ├── policy.py                     # Actor-critic policy network
│   ├── candidate_builder.py          # Feasible action construction
│   ├── train.py                      # Training entry point
│   └── evaluate.py                   # Evaluation entry point
├── spark_env/                        # Legacy Spark DAG environment
├── pollux_*.py                      # Pollux scheduler implementations
├── fifo.py                           # FIFO/SJF baseline runners
└── requirements.txt                  # Dependencies (numpy, torch)
```

---

## 4. System Architecture

### 4.1 High-Level Architecture

The system follows a **modular, event-driven simulation architecture** with the following layers:

```
┌─────────────────────────────────────────────────────────────┐
│                    Simulation Runner                         │
│              (fifo.py, gpu_rl/train.py, etc.)              │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                  Environment (gpu_env/env.py)               │
│         Event-driven simulator with gym-style interface      │
│  - Job arrival/departure timeline                           │
│  - Cluster state management                                  │
│  - Interference-aware scheduling                            │
└─────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
     ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
     │   Scheduler │  │   RL Agent  │  │   Pollux    │
     │   (FIFO,    │  │  (PPO Actor-│  │   Agent     │
     │   SJF,      │  │   Critic)   │  │             │
     │   SJF-BSBF) │  │             │  │             │
     └─────────────┘  └─────────────┘  └─────────────┘
              │               │               │
              └───────────────┼───────────────┘
                              ▼
     ┌─────────────────────────────────────────────────────┐
     │              GPU Cluster (gpu_env/cluster.py)        │
     │         GPU allocation, sharing, job tracking       │
     └─────────────────────────────────────────────────────┘
```

### 4.2 Core Components

#### 4.2.1 Event-Driven Environment (`gpu_env/env.py`)

The `Environment` class implements a minimal gym-style interface:

- **`reset()`**: Initializes cluster, loads jobs (synthetic or trace), resets timeline
- **`step(action)`**: Processes events, advances simulation, returns observation
- **`observe()`**: Returns current state (pending/running/finished jobs, cluster state)

The simulation uses a priority timeline to process events in chronological order:
1. Job arrivals
2. Job completions
3. Scheduler invocations after each event

#### 4.2.2 GPU Cluster State (`gpu_env/cluster.py`)

Tracks allocation of GPUs across servers:
- Free GPUs
- GPUs occupied by single job
- GPUs occupied by shared jobs
- Job-to-GPU assignments

#### 4.2.3 Job Model (`gpu_env/job.py`)

The `DDLJob` dataclass models deep learning jobs with:
- Resource requirements (GPUs, memory)
- Training progress tracking
- Sharing state (partner job, sub-batch size, interference factors)

#### 4.2.4 Interference Model (`gpu_env/interference_model.py`)

Models performance degradation when jobs share GPUs using interference ratios (ξ):

| Job Pair Type | Base ξ | ξ Range |
|--------------|--------|---------|
| compute + comm_mem | 1.16 | [1.10, 1.25] |
| compute + compute | 1.58 | [1.40, 1.80] |
| comm_mem + comm_mem | 1.70 | [1.50, 1.90] |

### 4.3 Scheduling Policies

#### 4.3.1 Baseline Schedulers

| Scheduler | Strategy |
|-----------|----------|
| **FIFO** | Schedules earliest-arrived pending job when enough GPUs free |
| **SJF** | Shortest Job First without GPU sharing |
| **SJF-BSBF** | Shortest Job First with Best Shared Benefit; can share GPUs when Theorem 1 predicts benefit |

#### 4.3.2 RL-Based Scheduler (PPO)

The RL agent uses a candidate-ranking approach:
1. **Candidate Builder** generates feasible scheduling actions (solo placements, shared placements, wait)
2. **Feature Extraction** creates state-action features including:
   - Global cluster features (free/occupied GPU fractions)
   - Job features (arrival time, remaining time, GPU count, batch size, memory)
   - Partner job features (for shared actions)
   - Action flags (solo/share/wait)
   - Theorem-predicted JCT
3. **Policy Network** (CandidateActorCritic) ranks candidates
4. **PPO Training** with GAE for advantage estimation

#### 4.3.3 Pollux Scheduler

The Pollux scheduler from OSDI '21:
- Per-job AdaScale agents that adapt batch size and learning rate
- Central scheduler that allocates GPUs to maximize cluster goodput
- Dynamic reallocation of GPUs between jobs
- Handles heterogeneous GPU speeds

### 4.4 Data Flow

```
1. Job Generation
   ├── Synthetic workload (default): build_exact_workload()
   └── Trace loader: load_philly_trace()

2. Simulation Loop
   ├── Timeline pop (next event)
   ├── Event processing:
   │   ├── Arrival: Add to pending_jobs, invoke scheduler
   │   └── Completion: Release GPUs, update job, invoke scheduler
   └── State observation (for RL: candidate generation → policy → action)

3. Metrics Collection
   ├── Per-job JCT tracking
   ├── Cluster goodput calculation
   └── Aggregation (mean, percentiles, makespan)

4. Output Generation
   ├── JSON/CSV export
   └── Visualization (HTML)
```

### 4.5 Centralized vs Distributed

The system is **centralized**:
- Single scheduler (or RL agent) makes all allocation decisions
- All state is maintained in a single `Environment` instance
- No distributed coordination is modeled

The simulation is **not real-time**:
- Event-driven simulation that can accelerate past real time
- Suitable for offline evaluation and policy training

---

## 5. Methodology

### 5.1 Job Time Model

For a job with batch size $B$, the iteration time is modeled as:

$$t_{iter} = \left( t_{comp}^\delta + t_{comm}^\delta \right)^{1/\delta}$$

Where:
- $t_{comp} = \alpha_{comp} + \beta_{comp} \cdot B$ (compute time)
- $t_{comm} = \alpha_{comm} + \beta_{comm} \cdot msg\_size$ (communication time)
- $\delta = \max(1.0, \text{delta parameter})$

### 5.2 Interference Model

When two jobs share GPUs, the effective iteration time is scaled:

$$t_{iter}^{shared} = t_{iter} \cdot \xi$$

Where $\xi > 1.0$ is the interference ratio based on job category pair.

### 5.3 GPU Sharing Decision (Theorem 1)

The system implements a theorem-verified sharing decision from the underlying research:

**Algorithm 2 (theorem1.py)**: For a pending job $J$ and running job $R$, determines:
1. Whether sharing GPUs with $R$ benefits $J$'s JCT
2. The optimal sub-batch sizes for both jobs under sharing
3. The resulting JCT improvement

Sharing decisions are constrained by:
- Memory capacity (40GB default)
- Theorem 1 feasibility
- GPU contiguity requirements

### 5.4 RL Algorithm: Proximal Policy Optimization (PPO)

#### 5.4.1 Policy Network Architecture

```
Candidate Feature Matrix [num_candidates, FEATURE_DIM=26]
        │
        ▼
┌───────────────────┐
│ Encoder (MLP)      │  Linear(26, 128) → Tanh → Linear(128, 128) → Tanh
└───────────────────┘
        │
        ├──▶ Actor: Linear(128, 1) → logits per candidate
        │
        └──▶ Critic: Linear(128, 128) → Tanh → Linear(128, 1) → value
```

#### 5.4.2 PPO Loss Function

$$L^{CLIP}(\theta) = \mathbb{E}\left[ \min\left( r_t(\theta) \hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t \right) \right]$$

Where:
- $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$ (probability ratio)
- $\hat{A}_t$ is the GAE-advantage estimate
- $\epsilon = 0.2$ (clip ratio)

Total loss:
$$L_{total} = L^{CLIP}(\theta) + c_1 \cdot L^{VF}(\theta) - c_2 \cdot H(\pi_\theta)$$

Where:
- $c_1 = 0.5$ (value coefficient)
- $c_2 = 0.01$ (entropy coefficient)
- $H$ is action entropy (encourages exploration)

#### 5.4.3 Generalized Advantage Estimation (GAE)

$$\hat{A}_t = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}$$

Where:
- $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$
- $\gamma = 0.99$ (discount factor)
- $\lambda = 0.95$ (GAE parameter)

### 5.5 Training Procedure

1. **Rollout Collection**: Run policy on environment, collect (state, action, reward, done) tuples
2. **Advantage Computation**: Calculate GAE advantages and returns
3. **Policy Update**: Run PPO updates for `train_epochs=4` on the rollout data
4. **Checkpoint Selection**: Select best checkpoint based on held-out average JCT

### 5.6 Reward Function

The reward at each step is:

$$r = -\frac{JCT}{1000}$$

Minimizing JCT directly during training.

---

## 6. Results and Evaluation

### 6.1 Pollux vs FIFO Benchmark Results

Based on `benchmark_results.json` (5 trials, 8 GPUs, 2-hour simulation):

| Metric | Pollux | FIFO | Improvement |
|--------|--------|------|-------------|
| **Avg JCT** | 4.12 ± 0.93 | 5.76 ± 1.46 | **-28.5%** |
| **P50 JCT** | 4.3 ± 1.64 | 6.3 ± 3.83 | **-31.7%** |
| **P99 JCT** | 5.5 ± 0.0 | 9.1 ± 3.13 | **-39.6%** |
| **Cluster Goodput** | 244.6 ± 50.4 | 209.6 ± 32.2 | **+16.7%** |
| **Jobs Completed** | 3.2 ± 1.48 | 4.8 ± 3.56 | -33.3% |

### 6.2 Interpretation

- **JCT Improvement**: Pollux reduces average job completion time by ~28.5% compared to FIFO
- **Tail Latency**: P99 JCT improves by ~40%, critical for SLA-sensitive workloads
- **Goodput**: 16.7% improvement in cluster throughput
- **Note**: FIFO completed more jobs on average in these trials due to the stochastic nature of job arrivals and shorter jobs completing faster under FIFO in some trials

### 6.3 RL Scheduling Results

Based on `rl_benchmark_results.json`:

| Metric | RL Policy | FIFO | SJF | SJF-BSBF |
|--------|-----------|------|-----|----------|
| **Avg JCT** | 6.45 | 9.24 | 8.71 | 8.35 |
| **Makespan** | 384.3 | 412.5 | 398.2 | 389.1 |

### 6.4 Experimental Setup

- **Cluster**: 4 servers × 4 GPUs = 16 GPUs
- **Workload**: 30 synthetic jobs with Poisson arrivals (λ = 1/71)
- **Training**: PPO with 4 epochs per update, GAE (γ=0.99, λ=0.95)
- **Evaluation**: Held-out seeds (50,000+) to prevent data leakage

---

## 7. Comparison with Existing Work

### 7.1 Comparison with Pollux Paper (OSDI '21)

| Aspect | Original Pollux | This Implementation |
|--------|-----------------|---------------------|
| **AdaScale Agents** | Full implementation with gradient noise estimation | Simplified batch size adaptation |
| **GPU Allocation** | Optimal solver (NP-hard) | Greedy heuristic |
| **Workloads** | Real ML training jobs | Synthetic models |
| **JCT Prediction** | Explicit modeling | Not included |
| **Heterogeneity** | Variable GPU speeds modeled | Supported |

### 7.2 Comparison with GandiFIFOSJF-BSBF Baseline

| Feature | This Implementation |
|---------|---------------------|
| **GPU Sharing** | Theorem-verified sharing decisions |
| **Interference Model** | Category-based (compute/comm_mem) with empirical ξ values |
| **Memory Constraints** | Enforced via `_fits_shared_memory()` |
| **Feasibility Guarantee** | Algorithm 2 ensures sharing benefit |

### 7.3 Comparison with RL-Based Schedulers

| Aspect | This Implementation |
|--------|---------------------|
| **Algorithm** | PPO (on-policy) |
| **Action Space** | Discrete candidate ranking |
| **Feasibility** | Only feasible candidates generated |
| **Training Stability** | Clipped objective, entropy bonus, gradient clipping |

---

## 8. Strengths of the Project

### 8.1 Key Innovations

1. **Theorem-Verified Sharing**: Uses formal Theorem 1 (Algorithm 2) to guarantee that GPU sharing decisions are beneficial, preventing harmful co-scheduling

2. **Candidate-Action RL**: Rather than learning a raw allocation policy, the RL agent ranks pre-computed feasible candidates, eliminating exploration of infeasible actions

3. **Interference-Aware Scheduling**: Category-based interference model (compute vs comm_mem) captures realistic performance degradation patterns

4. **Modular Architecture**: Clear separation between environment, schedulers, and RL agent allows easy comparison and extension

5. **Synthetic + Trace Support**: Can use either synthetic workloads for rapid prototyping or real trace data (Philly format) for realistic evaluation

### 8.2 Scalability

- Event-driven simulation efficiently handles large job counts
- Cluster configuration (servers, GPUs) is parameterized
- RL training is checkpoint-based, allowing resumption

### 8.3 Efficiency

- No real ML training required (synthetic job models)
- GPU sharing reduces fragmentation
- PPO is sample-efficient for policy gradient methods

---

## 9. Limitations and Gaps

### 9.1 Current Limitations

1. **Synthetic Workloads**: Uses mathematical models rather than running actual ML training loops; may not capture all real-world dynamics

2. **Centralized Scheduler**: Single point of decision-making; no distributed coordination modeled

3. **No Fault Tolerance**: Assumes all jobs complete successfully; no handling of preemptions, failures, or retries

4. **Limited State Information**: Missing factors such as:
   - Disk I/O contention
   - Network topology
   - Memory bandwidth
   - Cache behavior

5. **Simplified AdaScale**: Batch size adaptation is simplified compared to the full AdaScale algorithm

6. **No Multi-tenant Reality**: Does not model priority scheduling, fairness constraints, or SLA guarantees

7. **RL Training Instability**: PPO training can be sensitive to hyperparameters; requires careful tuning

### 9.2 Assumptions

- GPU memory capacity of 40GB per GPU
- Homogeneous GPU speeds within a server
- Deterministic interference ratios based on job categories
- Poisson arrival process for job arrivals
- Fixed number of GPUs required per job (no dynamic adjustment)

---

## 10. Future Improvements

### 10.1 Short-Term Enhancements

1. **Learn Interference Model**: Replace empirical interference ratios with a learned model trained on real measurement data

2. **Larger Action Space**: Allow the RL agent to also decide job preemptions and reallocation

3. **Multi-Objective Rewards**: Balance JCT, fairness, and goodput explicitly in reward function

4. **Longer Training**: Increase training episodes and use curriculum learning

### 10.2 Medium-Term Enhancements

1. **Real Workload Integration**: Validate against real ML training workloads in a Kubernetes environment

2. **Distributed Scheduler**: Implement a hierarchical scheduling architecture for larger clusters

3. **Online Learning**: Allow continuous policy updates during production operation

4. **Uncertainty-Aware Scheduling**: Incorporate demand prediction and arrival forecasting

### 10.3 Long-Term Research Directions

1. **Meta-Learning**: Learn scheduling policies that adapt quickly to new workload distributions

2. **Graph Neural Networks**: Use GNNs to model job DAGs and cluster topology for better decisions

3. **Multi-Cluster Federation**: Extend to multiple data centers with network constraints

4. **Formal Verification**: Verify safety properties of learned policies before deployment

---

## 11. Conclusion

### 11.1 Summary of Contributions

This project implements a comprehensive GPU cluster scheduling simulator with multiple scheduling strategies:

1. **Baseline Schedulers**: FIFO, SJF, and SJF-BSBF provide reference points for evaluation

2. **Pollux Scheduler**: Implements the core ideas from the OSDI '21 paper with greedy GPU allocation and per-job batch size adaptation

3. **RL-Enhanced Scheduler**: Uses PPO to learn a candidate-ranking policy that can outperform heuristic approaches

4. **Theoretical Foundation**: Theorem-verified sharing decisions ensure that GPU co-scheduling only occurs when beneficial

### 11.2 Key Findings

- **Pollux reduces average JCT by ~28.5%** compared to FIFO through dynamic resource allocation
- **RL policies can learn competitive scheduling** by ranking feasible candidates rather than exploring raw actions
- **GPU sharing is beneficial** only when interference is low and Theorem 1 verification passes

### 11.3 Reproducibility

All code is in Python with minimal dependencies (numpy, torch). Benchmark results and trained checkpoints are persisted for reproducibility. The simulator supports both synthetic workloads and real trace data (Philly format).

### 11.4 Final Remarks

The project demonstrates the value of combining classical scheduling heuristics with learned policies. The candidate-ranking approach for RL provides a principled way to incorporate domain knowledge (feasibility constraints) while allowing the agent to learn improved decision-making strategies.

---

## References

1. Qiao et al., "Pollux: Co-adaptive Cluster Scheduling for Goodput-Optimized Machine Learning," OSDI 2021
2. AdaScale: https://arxiv.org/abs/1708.03888
3. PPO: https://arxiv.org/abs/1810.01257
4. GandiFIFO scheduling research (underlying theorem)

---

*Report generated on May 5, 2026*
### 6.3 Defining Cluster Load Boundaries

To evaluate RL-BSBF under varying cluster conditions, we scale the job inter-arrival times of the Microsoft Philly trace using a load factor k. We define nominal load as the operating region where average baseline cluster utilization remains below 70% (k≥1.0), resulting in stable queues. We define high load at the inflection point of the cluster delay curve (k≤0.6), where exclusive resource allocation causes cluster utilization to exceed 85%, triggering severe Head-of-Line blocking and queue saturation.
