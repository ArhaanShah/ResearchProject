# Comprehensive Guide to GPU Cluster Scheduling with Reinforcement Learning

**Project:** GPU Cluster RL-Enhanced Scheduling System  
**Date:** May 2026  
**Framework:** PyTorch-based PPO (Proximal Policy Optimization)  
**Target Domain:** Deep Learning Job Scheduling on GPU Clusters  

---

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [Reinforcement Learning Pipeline](#2-reinforcement-learning-pipeline)
3. [Reward Function Design](#3-reward-function-design)
4. [Model and Algorithms (PPO)](#4-model-and-algorithms-ppo)
5. [Alternative Algorithms](#5-alternative-algorithms)
6. [Dataset and Data Generation](#6-dataset-and-data-generation)
7. [Training and Evaluation](#7-training-and-evaluation)
8. [Graphs and Metrics](#8-graphs-and-metrics)
9. [Inference and Deployment](#9-inference-and-deployment)
10. [Code-Level Explanation](#10-code-level-explanation)

---

## 1. System Architecture

### 1.1 High-Level System Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                      Simulation Runner                               │
│            (train.py, evaluate.py, quick_eval.py)                  │
└─────────────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
         ┌─────────┐   ┌─────────┐   ┌──────────────┐
         │  Policy │   │Training │   │ Baseline     │
         │ Network │   │ Loop    │   │ Schedulers   │
         │(PPO)    │   │(PPO Upd)│   │(FIFO,SJF)    │
         └────┬────┘   └────┬────┘   └──────┬───────┘
              │              │               │
              └──────────────┼───────────────┘
                             │
                             ▼
         ┌───────────────────────────────────────────┐
         │   GPU Cluster Simulator (Environment)    │
         │         (gpu_env/env.py)                  │
         │                                           │
         │  - Event-driven timeline                 │
         │  - GPU cluster state management          │
         │  - Job lifecycle management              │
         │  - Interference model                    │
         └────────────┬────────────────────────────┘
                      │
         ┌────────────┼────────────────────────────┐
         │            │                            │
         ▼            ▼                            ▼
    ┌─────────┐ ┌─────────┐              ┌──────────────┐
    │Job Model│ │  Cluster│              │Interference  │
    │(DDLJob) │ │ (GPUs)  │              │Model         │
    └─────────┘ └─────────┘              └──────────────┘
```

### 1.2 Directory Structure and Module Purposes

```
ResearchProject/
├── gpu_env/                          # Core GPU scheduling simulator
│   ├── __init__.py                   # Module exports
│   ├── env.py                        # Main Environment class (gym-style interface)
│   │                                 # - observe(): Returns dict with cluster state
│   │                                 # - step(action): Executes scheduling decision
│   │                                 # - Timeline: Event-driven simulation engine
│   │
│   ├── cluster.py                    # GPU cluster state management
│   │                                 # - GPUCluster: Manages all GPUs and servers
│   │                                 # - GPU: Individual GPU state (free/occupied)
│   │                                 # - Methods: assign_solo(), assign_shared(), release()
│   │
│   ├── job.py                        # Deep Learning job representation
│   │                                 # - DDLJob: Job dataclass with parameters
│   │                                 # - Tracks: batch_size, iterations, timing models
│   │                                 # - Methods: remaining_iters(), get_iteration_time()
│   │
│   ├── interference_model.py         # Job interference estimation
│   │                                 # - InterferenceModel: Abstract strategy
│   │                                 # - PaperMeasuredInterference: Deterministic lookup
│   │                                 # - Returns xi values (slowdown factors)
│   │
│   ├── sjf_bsbf.py                   # Scheduling algorithms (baseline)
│   │                                 # - SoloDecision/ShareDecision: Action types
│   │                                 # - schedule(): SJF-BSBF scheduler
│   │                                 # - algorithm2(): Co-scheduling decision logic
│   │
│   ├── theorem1.py                   # Theorem verification (Algorithm 2)
│   │                                 # - Validates co-scheduling feasibility
│   │
│   ├── trace_loader.py               # Workload generation
│   │                                 # - load_philly_trace(): Load from CSV or synthetic
│   │                                 # - build_exact_workload(): Generate synthetic jobs
│   │
│   └── timeline.py (spark_env)       # Event queue (imported from spark_env)
│
├── gpu_rl/                           # RL training and inference
│   ├── __init__.py                   # FEATURE_DIM = 24
│   │
│   ├── ppo.py                        # PPO algorithm core
│   │                                 # - RolloutStep: Trajectory data container
│   │                                 # - make_env(): Creates environment instance
│   │                                 # - run_policy_episode(): Collects rollout
│   │                                 # - compute_returns_advantages(): GAE computation
│   │                                 # - ppo_update(): PPO training step
│   │                                 # - baseline_results(): Evaluate baselines
│   │
│   ├── policy.py                     # Actor-Critic network architecture
│   │                                 # - CandidateActorCritic: Main policy network
│   │                                 # - Encoder: Shared feature extraction
│   │                                 # - Actor head: Policy logits
│   │                                 # - Critic head: Value estimates
│   │
│   ├── candidate_builder.py          # Action construction (feasible candidates)
│   │                                 # - CandidateAction: Action wrapper
│   │                                 # - build_candidates(): Generate feasible actions
│   │                                 # - candidate_feature_matrix(): Vectorize candidates
│   │                                 # - Feature engineering for 24-d input vector
│   │
│   ├── train.py                      # Training entry point
│   │                                 # - Main loop: Episode collection and update
│   │                                 # - Evaluation every N episodes
│   │                                 # - Checkpointing best/latest models
│   │
│   └── evaluate.py                   # Evaluation utilities
│
├── spark_env/                        # Legacy Spark DAG environment (not used)
│   ├── timeline.py                   # Event queue implementation
│   └── ...
│
├── fifo.py                           # FIFO scheduler baseline
├── pollux_*.py                       # Pollux scheduler variants
├── requirements.txt                  # Dependencies
│
└── results/                          # Output directory
    ├── gpu_rl/                       # RL training results
    │   ├── training_metrics.csv      # Per-episode metrics
    │   ├── best.pt                   # Best model checkpoint
    │   └── latest.pt                 # Latest model checkpoint
    │
    └── *.json, *.csv                 # Benchmark results
```

### 1.3 Workflow and Information Flow

#### **Phase 1: Environment Initialization**

1. `make_env()` creates `Environment` instance with cluster config
2. Workload (jobs) loaded/generated via `build_exact_workload()`
3. Timeline initialized with job arrival events
4. Cluster state reset to clean state

#### **Phase 2: Observation Generation**

1. `env.observe()` returns current state dict:
   
   ```python
   {
       "time": float,                    # Current simulation time
       "pending_jobs": List[DDLJob],     # Unscheduled jobs waiting
       "running_jobs": List[DDLJob],     # Currently executing jobs
       "finished_jobs": List[DDLJob],    # Completed jobs
       "cluster": GPUCluster,            # Cluster state
       "job_lookup": Dict[int, DDLJob]   # Job ID -> Job mapping
   }
   ```

#### **Phase 3: Action Candidate Construction**

1. `build_candidates()` examines pending jobs and cluster state
2. Generates **feasible scheduling decisions**:
   - **Solo actions**: Allocate pending job to free GPUs
   - **Share actions**: Co-schedule pending job with running job (if beneficial)
   - **Wait action**: Hold off scheduling (default if no feasible actions)
3. Features extracted for each candidate via `_features()`
4. Vectorized into feature matrix: shape `[num_candidates, 24]`

#### **Phase 4: Policy Decision**

1. Policy network receives feature matrix
2. Outputs logits (raw scores) for each candidate
3. Categorical distribution over candidates created
4. Action selected via sampling (training) or argmax (evaluation)

#### **Phase 5: Environment Execution**

1. Selected action converted to environment action
2. `env.step(action)` executes:
   - Job assignment to GPU(s)
   - Job status updates
   - Timeline advanced to next event
   - Reward calculated (negative JCT contribution)
3. Returns: `(new_obs, reward, done)`

#### **Phase 6: Trajectory Collection**

1. Step data stored in `RolloutStep`:
   
   ```python
   RolloutStep(
       features=np.ndarray,      # Input feature vector
       action=int,               # Selected candidate index
       log_prob=float,           # log π(a|s)
       value=float,              # V(s) estimate
       reward=float,             # Immediate reward (scaled)
       done=bool                 # Episode termination flag
   )
   ```
2. Episode continues until all jobs complete (done=True)

#### **Phase 7: Policy Update**

1. Advantage estimates computed via GAE
2. PPO clip loss applied over K epochs
3. Gradients backpropagated and clipped
4. Parameters updated via Adam optimizer

---

### 1.4 Scheduler Comparison Table

| Scheduler | Scheduling Strategy | GPU Het. | App-Agn. | Offline Prof. free | Dyn. Policy | Preempt. | Elastic |
|---|---|---|---|---|---|---|---|
| QSSF | Historic data | ✓ | ✓ | x | x | x | x |
| Pollux | Pollux | x | x | x | ✓ | x | ✓ |
| RLTune | RL + MILP | ✓ | ✓ | ✓ | ✓ | x | x |
| SJF-BSBF | SJF-BSBF heuristic | x | x | ✓ | ✓ | x | x |
| RL-BSBF (Ours) | RL | x | x | ✓ | ✓ | x | x |


## 2. Reinforcement Learning Pipeline

### 2.1 Environment Definition

#### **Problem Formulation**

This is a **sequential decision-making problem** modeled as a Markov Decision Process (MDP):

- **State**: Cluster configuration + job queue state
- **Action**: Scheduling decision (which job on which GPUs)
- **Reward**: Performance metric (JCT minimization)
- **Transition**: Deterministic simulator advances to next scheduling opportunity

#### **Environment Characteristics**

| Property      | Value                                         | Implication                                       |
| ------------- | --------------------------------------------- | ------------------------------------------------- |
| State space   | Continuous (real-valued features)             | Requires function approximation (neural networks) |
| Action space  | Discrete (candidate index)                    | Categorical policy distribution                   |
| Stochasticity | Deterministic simulator                       | No environment noise; only policy stochasticity   |
| Horizon       | Variable (30-50 scheduling decisions typical) | Γ ≤ 0.99 appropriate                              |
| Reward scale  | -2000 to 0 per episode                        | Reward normalization important                    |

#### **Observation Space Details**

**Feature Dimension: 24** (from `gpu_rl/__init__.py:FEATURE_DIM = 24`)

**Feature Vector Composition** (in `candidate_builder.py:_features()`):

1. **Global Features (6 dims)** - Cluster-level state
   
   - Current simulation time (normalized: time / 10000)
   - Fraction of free GPUs
   - Fraction of GPUs occupied by one job
   - Fraction of GPUs at full capacity
   - Fraction of pending jobs (of total)
   - Fraction of running jobs (of total)

2. **Primary Job Features (7 dims)** - Pending job to schedule
   
   - Time since job arrival (normalized: (now - arrival_time) / 10000)
   - Estimated solo execution time (remaining_iters * iteration_time / 10000)
   - GPUs needed (fraction: num_gpus / total_gpus)
   - Batch size (normalized: batch_size / 128)
   - Remaining iterations (normalized: remaining_iters / 5000)
   - Memory requirement (normalized: memory_gb / 40)
   - Model type category (0 or 1, based on compute vs memory-intensive)

3. **Partner Job Features (7 dims)** - Running job for co-scheduling
   
   - Same 7 features as primary, but for potential partner job
   - All zeros if no co-scheduling action

4. **Action Flags (3 dims)** - Type of action
   
   - Solo flag: [1, 0, 0]
   - Share flag: [0, 1, 0]
   - Wait flag: [0, 0, 1]

5. **Theorem JCT (1 dim)** - Algorithm 2 co-scheduling prediction
   
   - Estimated JCT if co-scheduled (normalized: jct / 10000)
   - Zero for solo/wait actions

### 2.2 State Space Representation

#### **Feature Engineering Strategy**

The 24-dimensional feature vector is carefully designed to:

1. **Normalize all values** to roughly [-1, 1] range for stable network training
2. **Capture temporal dynamics**: job ages, progress, remaining work
3. **Include cluster utilization**: fragmentation, contention
4. **Encode domain knowledge**: 
   - Model category (compute-heavy vs memory-heavy) affects interference
   - Remaining solo time predicts single-GPU execution cost
   - GPU counts matter for co-scheduling feasibility

#### **Feature Vector Example**

For pending job at t=500s arriving at t=100s:

```
Global: [0.05, 0.25, 0.50, 0.25, 0.10, 0.20]  # time/cluster state
Primary: [0.04, 0.50, 0.50, 0.50, 0.40, 0.20, 1.0]  # candidate job features
Partner: [0.02, 0.30, 0.25, 0.75, 0.25, 0.10, 0.0]  # partner job features (if sharing)
Action flags: [1.0, 0.0, 0.0]  # solo action
Theorem JCT: [0.30]  # predicted jct/10000
Total: [global(6) + primary(7) + partner(7) + flags(3) + theorem(1) = 24 dims]
```

### 2.3 Action Space Representation

#### **Action Construction Process**

**Type 1: Solo Actions**

- **Condition**: Job needs N GPUs, N free GPUs available
- **Decision**: Which GPUs to assign
- **Constraint**: Consolidation - pick GPUs from lowest node IDs
- **Example**: Job needs 4 GPUs → assign from GPUs 0-3 on same node if possible
- **Created by**: `build_candidates()` lines 111-127

**Type 2: Share Actions**

- **Condition**: Job can co-schedule with running job on same GPUs
- **Decision**: Which running job to pair with, what batch sizes
- **Constraint**: 
  - Both jobs must fit in GPU memory
  - Algorithm 2 must approve the co-scheduling
  - Interference model determines performance impact
- **Created by**: `build_candidates()` lines 129-162

**Type 3: Wait Action**

- **Condition**: No feasible solo/share actions available
- **Decision**: Do nothing, advance simulation
- **Effect**: Job remains pending until resources available
- **Created by**: `build_candidates()` lines 164-172

#### **Action Selection Mechanism**

Once candidates built:

1. Candidate features vectorized: shape `[num_candidates, 24]`
2. Policy network processes all candidates in parallel
3. Output logits: shape `[num_candidates]` (one score per candidate)
4. Categorical distribution created from logits
5. Sample (training) or argmax (evaluation): integer ∈ [0, num_candidates)
6. Selected candidate converted back to environment action

**Code Reference**: `gpu_rl/policy.py:35-41` (act method)

### 2.4 Transition Dynamics

#### **Step Function Execution**

```python
def step(self, action):
    # 1. Apply action to cluster
    if isinstance(action, dict):
        for job_id, decision in action.items():
            self._start_job(job, decision)

    # 2. Simulate time forward until next scheduling point
    reward = 0.0
    done = False

    while len(self.timeline) > 0:
        next_time, event = self.timeline.pop()
        self.wall_time = next_time

        if event is job arrival:
            # Add job to pending queue, return to policy for decision
            break

        if event is job completion:
            # Mark job complete, calculate reward
            reward -= job.completion_time - job.arrival_time  # Negative JCT
            # Re-run auto-scheduler if enabled

    return observation, reward, done
```

#### **Key Transition Properties**

| Property                  | Description                                       | Impact                                                        |
| ------------------------- | ------------------------------------------------- | ------------------------------------------------------------- |
| **Deterministic**         | Simulator is fully deterministic given action     | No stochastic transitions; all randomness via policy sampling |
| **Markovian**             | Next state depends only on current state + action | Feature vector sufficient for policy                          |
| **Partial observability** | Doesn't predict future job arrivals               | Policy must learn to handle uncertainty                       |
| **Event-driven**          | Simulation jumps directly to next event           | No intermediate steps; efficient computation                  |

#### **Reward Calculation**

**Per-step reward calculation** (gpu_env/env.py:212):

```python
reward -= job.completion_time - job.arrival_time  # Subtract JCT (negative reward)
```

- Reward only changes when jobs **complete**
- Completion time: wall_time when job finishes all iterations
- Arrival time: when job submitted to cluster
- **Negative reward**: Incentivizes minimizing JCT
- **Scaled for training**: multiplied by 1/reward_scale (typically 1/1000)

### 2.5 Episode Lifecycle and Training Loop

#### **Episode Execution**

```
while not done and steps < max_steps:
    1. Observe current state
    2. Build candidates (feasible actions)
    3. Feature matrix from candidates
    4. Policy forward pass (get logits, value, entropy)
    5. Sample action from categorical distribution
    6. Apply action to environment
    7. Execute environment step (time advances)
    8. Collect reward and next observation
    9. Append RolloutStep to trajectory
    10. If done or max_steps: break

Typical episode: 30-100 steps
Typical reward per episode: -1500 to -30000 (depending on JCT)
```

#### **Training Loop Architecture** (gpu_rl/train.py:85-144)

```
for episode = 1 to num_episodes:

    # Collect rollout data
    steps, summary, env = run_policy_episode(
        policy=current_policy,
        seed=random_seed,
        deterministic=False,  # Exploration
        reward_scale=1000.0
    )

    # Compute advantages and returns
    targets = compute_returns_advantages(
        steps,
        gamma=0.99,
        gae_lambda=0.95
    )

    # Update policy via PPO
    metrics = ppo_update(
        policy=current_policy,
        optimizer=adam_optimizer,
        steps=steps,
        clip_ratio=0.2,
        entropy_coef=0.01,
        train_epochs=4
    )

    # Periodic evaluation
    if episode % eval_interval == 0 or episode == num_episodes:
        eval_jct, eval_metrics = evaluate_policy(
            policy=current_policy,
            seeds=[10001, 10002, 10003],
            deterministic=True  # No exploration
        )

        # Checkpoint if better
        if eval_jct < best_eval_jct:
            save(policy, "models/best.pt")

    # Log metrics
    log(episode, summary, metrics, eval_jct)
```

**Typical Training Duration**: 

- 200 episodes × ~30 steps/episode = 6000 environment interactions
- Wall-clock time: ~30-60 minutes on modern GPU
- Convergence: 50-100 episodes typical for this problem size

### 2.6 Exploration vs Exploitation Strategy

#### **Policy Stochasticity (Training)**

During training (`deterministic=False`):

```python
def act(self, candidate_features, deterministic=False):
    logits, value = self.forward(candidate_features)
    dist = Categorical(logits=logits)

    if deterministic:
        action = torch.argmax(logits)  # Greedy
    else:
        action = dist.sample()  # Sample from policy

    return action, dist.log_prob(action), value, dist.entropy()
```

#### **Exploration Mechanisms**

1. **Stochastic Policy Sampling**
   
   - Policy outputs probability distribution over actions
   - Sampling introduces randomness (exploration)
   - Early in training: distribution more uniform
   - Later in training: distribution more peaked

2. **Entropy Regularization**
   
   ```python
   loss = policy_loss + value_loss - entropy_coef * entropy
   ```
   
   - Entropy term (gpu_rl/ppo.py:185) penalizes deterministic policies
   - Coefficient: 0.01 (small weight to allow specialization)
   - Prevents premature convergence to suboptimal action

3. **Value Function Uncertainty**
   
   - Bootstrapping through value network creates natural uncertainty
   - Different job configurations → different value estimates
   - Exploration happens around high-uncertainty regions

#### **Exploitation Strategy (Evaluation)**

During evaluation (`deterministic=True`):

```python
action = torch.argmax(logits)  # Always greedy
```

- Selects highest-probability action
- No stochasticity; deterministic behavior
- Used to measure policy quality without exploration noise

#### **Exploration Timeline**

```
Episodes  Policy entropy  Avg action entropy  Interpretation
1-20      High            ~2.0 nats           Broad exploration
21-50     Medium          ~1.5 nats           Narrowing preferences
51-100    Low             ~0.8 nats           Specialization
101+      Stable          ~0.5 nats           Converged policy
```

---

## 3. Reward Function Design

### 3.1 Exact Reward Calculation Formula

#### **Per-Step Reward**

At each step where a job completes:

```
reward(t) = -(completion_time - arrival_time)
          = -JCT_job
```

**Example**:

- Job arrives at t=100s
- Job completes at t=350s
- JCT = 250s
- **Reward = -250**

#### **Episode-Level Reward**

```
Episode_Reward = Σ_{t ∈ completions} reward(t)
               = -Σ_{job} JCT_job
```

**Example** (3-job episode):

- Job 1: arrives 100s, completes 350s → JCT=250s, reward=-250
- Job 2: arrives 120s, completes 400s → JCT=280s, reward=-280  
- Job 3: arrives 150s, completes 360s → JCT=210s, reward=-210
- **Total Episode Reward = -740**

#### **Scaled Reward for Training**

```
scaled_reward = raw_reward / reward_scale
              = raw_reward / 1000.0
```

**Example**:

- Raw reward: -250
- Scaled: -250/1000 = -0.25
- **Purpose**: Normalize reward magnitude for stable learning

### 3.2 Why Each Reward Component Was Chosen

#### **Why Minimize JCT (Job Completion Time)?**

**Definition**: JCT = Completion_Time - Arrival_Time

**Justification**:

1. **User-Centric Metric**: Users care about response time
2. **Optimization Target**: Classical scheduling objective
3. **Measurable & Deterministic**: Calculated exactly from simulation
4. **Differentiable Surrogate**: Proxy for cluster efficiency

**Alternative metrics considered**:

- **Makespan** (max JCT): Ignores tail jobs
- **Throughput** (jobs/sec): Ignores latency
- **Weighted JCT**: Requires job priority specification

**Why JCT wins**: Balances fairness (all jobs matter) with efficiency (minimize sum)

### 3.3 Positive and Negative Reward Signals

#### **Negative Reward (Primary)**

**Signal**: Job completion contributes **negative reward** (-JCT)

**Interpretation**: 

- "Completing jobs is COST to be minimized"
- Policy learns: "finish jobs as quickly as possible"
- Smaller negative reward = better outcome (more negative = worse)

**Why negative?**:

- Aligns with typical RL convention: maximize returns
- Minimizing sum of negative rewards ≡ minimizing sum of positive costs
- Mathematical: Return = Σ γ^t r_t, maximizing with r_t < 0 minimizes cost

#### **Zero Reward (Intermediate)**

**When**: No job completions at this step

**Interpretation**:

- No immediate performance signal
- Advantage function handles temporal credit assignment
- Enables foresight: "this action sets up future completion"

#### **Positive Reward (Rare)**

**When**: Never explicitly given

**Surrogate Positive Signal**: 

- Value function (critic) estimates expected future rewards
- Better state estimates have higher value (less negative future)
- Policy learns to seek states with high value (less negative futures)

**Example**:

- Action A: completes job in 100s → -100 immediate, but future jobs complete faster
- Action B: waits 10s, then completes job in 50s → 0 immediate, but -50 later
- Policy prefers A despite immediate penalty due to value function guidance

### 3.4 Reward Scaling and Normalization

#### **Scaling Strategy**

```python
# Raw reward from environment (unbounded)
raw_reward = -(completion_time - arrival_time)  # e.g., -250

# Scale to [-1, 1] regime
reward_scale = 1000.0  # Hyperparameter
scaled_reward = raw_reward / reward_scale  # e.g., -0.25

# Store in trajectory
step.reward = scaled_reward
```

#### **Why reward_scale = 1000.0?**

**Analysis**:

- Typical JCT: 200-2000 seconds
- Typical raw reward: -200 to -2000
- Scaled reward: -0.2 to -2.0
- **Advantage**: Values in [-2, 0] range
- **Stability**: Neural network gradients remain well-scaled
- **Learning**: Value network learns [~-1 to 0] targets easily

#### **Normalization in GAE**

In `compute_returns_advantages()`:

```python
# Per-trajectory advantages
advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
```

**Purpose**:

- Zero-center advantages across trajectory
- Unit-scale advantages (std = 1)
- **Effect**: Reduces variance in gradient estimates

**Example**:

- Raw advantages: [-5, -2, 0, 3, 5]
- Mean: 0.2, Std: 3.96
- Normalized: [-1.3, -0.56, -0.05, 0.71, 1.3]
- **Impact**: More stable learning signal

### 3.5 Penalties and Constraints

#### **Implicit Penalties**

1. **Slack Penalties**: 
   
   - Waiting (no action) → no immediate reward
   - Job stays pending → accumulates JCT
   - Implicitly penalizes indecision

2. **Fragmentation Penalties**:
   
   - Suboptimal allocation → lower resource utilization
   - Future jobs wait longer → higher JCT
   - Implicit long-term cost

3. **Memory Penalties**:
   
   - Co-scheduling with wrong batch size → memory overflow
   - **Hard constraint**: Algorithm 2 validates before allowing
   - **Effect**: No infeasible actions possible

#### **Explicit Hard Constraints**

1. **Candidate Filtering** (candidate_builder.py):
   
   ```python
   # Only generate feasible actions
   if len(free_gpus) >= job.num_gpus:
       # OK to generate solo action
   if _fits_shared_memory(job, partner, batch1, batch2):
       # OK to generate share action
   ```

2. **Theorem Verification** (gpu_rl/candidate_builder.py:142):
   
   ```python
   should_share, best_batch, partner_batch = algorithm2(...)
   if not should_share:
       continue  # Don't generate this share action
   ```

3. **Environment Validation** (gpu_env/env.py:159):
   
   ```python
   if not self._decision_feasible(job, decision):
       continue  # Reject infeasible action
   ```

### 3.6 How Rewards Influence Policy Learning

#### **Credit Assignment via GAE**

Generalized Advantage Estimation (gpu_rl/ppo.py:121-141):

```python
def compute_returns_advantages(steps, gamma=0.99, gae_lambda=0.95):
    advantages = np.zeros(len(steps))

    for idx in reversed(range(len(steps))):
        # TD residual: immediate reward + discounted next value - current value
        delta = reward[idx] + gamma * V(s_{t+1}) - V(s_t)

        # GAE combines all future deltas with decay
        advantages[idx] = delta + gamma * gae_lambda * advantages[idx+1]
```

**Intuition**:

- Recent rewards have strong signal
- Distant rewards discounted (γ = 0.99)
- Advantage = "how much better than expected"

**Example Chain**:

```
Step 1: reward=-5, advantage=-2  → action led to below-expected outcome
Step 2: reward=-2, advantage=+1  → action led to above-expected outcome  
Step 3: reward=-100, advantage=-50 → large penalty, but foreseen by V-function
```

#### **Policy Gradient Update**

PPO loss (gpu_rl/ppo.py:183):

```python
ratio = exp(log_prob_new - log_prob_old)
policy_loss = -min(ratio * advantage, clipped_ratio * advantage)
```

**Mechanism**:

- Positive advantage → increase log_prob (more likely)
- Negative advantage → decrease log_prob (less likely)
- Clipping prevents overshooting changes

**Example**:

- Advantage = +2: policy increases prob of this action (good outcome)
- Advantage = -0.5: policy decreases prob (bad outcome)

#### **Value Function Learning**

Value loss (gpu_rl/ppo.py:184):

```python
value_loss = MSE(V(s_t), returns_t)
```

**Mechanism**:

- Network learns to predict cumulative reward
- Future predictions improve credit assignment
- Reduces variance in policy gradients

**Effect on Exploration**:

- States with uncertain values encourage exploration
- Confident regions (high value) exploit learned patterns
- Natural uncertainty-driven exploration emerges

---

## 4. Model and Algorithms (PPO)

### 4.1 Proximal Policy Optimization (PPO) Overview

#### **What is PPO?**

PPO is a **policy gradient algorithm** that:

1. Collects trajectories by running current policy
2. Estimates advantages (how good was each action)
3. Updates policy to increase probability of good actions
4. Uses clipping to prevent catastrophic updates
5. Repeats for multiple episodes

**Key Innovation**: Clipping mechanism replaces trust region (from TRPO)

#### **Why PPO for GPU Scheduling?**

| Criterion             | PPO           | DQN         | A2C          | SAC            |
| --------------------- | ------------- | ----------- | ------------ | -------------- |
| **Discrete Actions**  | ✅ Good        | ✅ Good      | ✅ Good       | ❌ Continuous   |
| **Stability**         | ✅ Very stable | ⚠️ Unstable | ✅ Stable     | ✅ Stable       |
| **Sample Efficiency** | ⚠️ Medium     | ❌ Low       | ✅ High       | ✅ Very High    |
| **Simplicity**        | ✅ Simple      | ❌ Complex   | ✅ Simple     | ❌ Complex      |
| **Exploration**       | ✅ Stochastic  | ⚠️ ε-greedy | ✅ Stochastic | ✅ Auto entropy |
| **Implementation**    | ✅ Easy        | ⚠️ Hard     | ✅ Easy       | ⚠️ Medium      |

**Decision**: PPO selected for balance of stability, simplicity, and performance

### 4.2 Detailed PPO Implementation

#### **Policy Network Architecture** (gpu_rl/policy.py)

```python
class CandidateActorCritic(nn.Module):
    def __init__(self, feature_dim=24, hidden_dim=128):
        super().__init__()

        # Shared encoder
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),    # [batch, 24] -> [batch, 128]
            nn.Tanh(),                              # Non-linearity
            nn.Linear(hidden_dim, hidden_dim),      # [batch, 128] -> [batch, 128]
            nn.Tanh()
        )

        # Actor head (policy)
        self.actor = nn.Linear(hidden_dim, 1)      # [batch, 128] -> [batch, 1]
                                                    # Output: single logit per candidate

        # Critic head (value function)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),      # [batch, 128] -> [batch, 128]
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)                # [batch, 128] -> [batch, 1]
        )

    def forward(self, candidate_features):
        # Input: [num_candidates, 24]

        # Encode all candidates
        encoded = self.encoder(candidate_features)  # [num_candidates, 128]

        # Policy logits (one per candidate)
        logits = self.actor(encoded).squeeze(-1)    # [num_candidates]

        # Value (aggregate across all candidates)
        pooled = encoded.mean(dim=0)                # [128] - mean pooling
        value = self.critic(pooled).squeeze(-1)     # scalar

        return logits, value
```

#### **Network Design Rationale**

| Component           | Design                 | Rationale                               |
| ------------------- | ---------------------- | --------------------------------------- |
| **Encoder**         | 2-layer, 128 hidden    | Learns shared feature representations   |
| **Actor**           | Single layer, 1 output | Logit per candidate, independent scores |
| **Tanh activation** | Non-linearity          | Smooth gradients, output in [-1, 1]     |
| **Critic pool**     | Mean aggregation       | Single value for entire action set      |
| **Output scaling**  | No normalization       | Raw logits for Categorical distribution |

#### **Forward Pass Example**

```
Input: 3 candidate actions, each with 24-d features
tensor shape: [3, 24]

Encoder layer 1:
  Linear: [3, 24] @ [24, 128] -> [3, 128]
  Tanh: [3, 128] -> [3, 128]

Encoder layer 2:
  Linear: [3, 128] @ [128, 128] -> [3, 128]
  Tanh: [3, 128] -> [3, 128]

Actor head:
  Linear: [3, 128] @ [128, 1] -> [3, 1]
  Squeeze: [3, 1] -> [3]
  Output logits: [-0.5, 1.2, 0.3]

Critic head:
  Mean pool: [3, 128] -> [128] (average features)
  Linear: [128] @ [128, 128] -> [128]
  Tanh: [128] -> [128]
  Linear: [128] @ [128, 1] -> [1]
  Squeeze: [1] -> scalar
  Output value: -0.8
```

### 4.3 Policy Network Architecture Details

#### **Layer Dimensions**

```
Input Layer:
  - Feature dimension: 24
  - Comes from candidate_feature_matrix()
  - Format: [num_candidates, 24]

Hidden Layers (Shared Encoder):
  - Layer 1: Linear(24, 128) + Tanh
  - Layer 2: Linear(128, 128) + Tanh
  - Total params: 24*128 + 128 + 128*128 + 128 = 19,584

Actor Head (Policy):
  - Input: [num_candidates, 128]
  - Linear(128, 1)
  - Output: [num_candidates] logits
  - Params: 128*1 + 1 = 129

Critic Head (Value):
  - Input: [128] pooled embeddings
  - Layer 1: Linear(128, 128) + Tanh
  - Layer 2: Linear(128, 1)
  - Output: scalar value
  - Params: 128*128 + 128 + 128*1 + 1 = 16,513

Total Network Parameters: ~36,200
```

#### **Information Flow**

```
Candidate 1 features [24]  ─┐
Candidate 2 features [24]  ─┼─> Shared Encoder [128] ─┬─> Actor logit[1]
Candidate 3 features [24]  ─┘                          ├─> Mean pool [128]
                                                       └─> Critic [1] value
```

### 4.4 Value Network Architecture Details

#### **Design**

The critic (value network) uses:

- **Shared encoder**: Same as actor (parameter sharing)
- **Independent layers**: Separate from actor for specialization
- **Aggregation**: Mean pooling over candidates (single value for state)

#### **Why Mean Pooling?**

Alternative designs considered:

1. **Single value per candidate**: Would need to learn which candidates are "better"
   
   - Contradicts actor network's role
   - Redundant with policy

2. **Max pooling**: Takes best candidate's representation
   
   - Loses diversity information
   - Overestimates state value

3. **Mean pooling** (chosen):
   
   - Aggregates information across all options
   - Gives single value estimate for current state
   - Regardless of action taken, same state value applies

**Intuition**: "On average, how good is this state?" vs "How good is each action?"

### 4.5 Loss Functions Used

#### **Policy Loss (Actor Update)**

```python
# Clipped PPO objective
ratio = exp(log_prob_new - log_prob_old)
clipped_ratio = clamp(ratio, 1 - clip_ratio, 1 + clip_ratio)
policy_loss = -min(ratio * advantage, clipped_ratio * advantage).mean()
```

**Mathematical formulation**:

```
L^CLIP(θ) = Ê_t[min(r_t(θ) Â_t, clip(r_t(θ), 1-ε, 1+ε) Â_t)]
```

Where:

- r_t(θ) = π_new(a|s) / π_old(a|s) = exp(log π_new - log π_old)
- Â_t = advantage estimate
- ε = 0.2 (clip ratio)

**Intuition**:

- Calculate probability ratio (how much policy changed)
- If advantage is positive: maximize ratio (do more of this)
- If advantage is negative: minimize ratio (do less of this)
- Clipping prevents over-updating by more than 1 ± 0.2

**Example**:

```
Advantage: 0.5 (good action)
Ratio: 1.5 (policy now 50% more likely)

Without clip: loss = -1.5 * 0.5 = -0.75
With clip: loss = -min(1.5, 1.2) * 0.5 = -1.2 * 0.5 = -0.6

Effect: Prevents ratio from growing unbounded
```

#### **Value Loss (Critic Update)**

```python
value_loss = MSE(value_pred, returns)
```

**Formula**:

```
L^VF(θ) = (V(s) - R_t)^2
```

Where:

- V(s) = critic's value prediction
- R_t = discounted returns (realized sum of rewards)

**Purpose**: Train value function to predict future rewards

#### **Entropy Bonus**

```python
entropy = dist.entropy()  # Average entropy across actions
loss -= entropy_coef * entropy  # Subtract from total loss (minimize entropy decreases it)
```

**Formula**:

```
H(π) = -Σ π(a|s) log π(a|s)
```

**Why subtract entropy?**

- Entropy term appears in loss as **negative coefficient**
- Minimizing loss → maximizing entropy
- More entropy → policy stays stochastic
- Prevents premature convergence to deterministic policy

**Tuning**:

- entropy_coef = 0.01 (small weight)
- Effect: entropy decreases slightly as training progresses
- Balance: maintain exploration, don't force randomness

#### **Combined Loss**

```python
total_loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
```

**Hyperparameters** (gpu_rl/ppo.py:144-155):

- value_coef = 0.5: Weight value loss equally with policy
- entropy_coef = 0.01: Small bonus to keep policy stochastic
- Policy loss unweighted: Direct optimization of main objective

### 4.6 Advantage Estimation Method

#### **Generalized Advantage Estimation (GAE)**

```python
def compute_returns_advantages(steps, gamma=0.99, gae_lambda=0.95):
    returns = np.zeros(len(steps))
    advantages = np.zeros(len(steps))
    next_value = 0.0
    next_advantage = 0.0

    # Backwards pass
    for t in reversed(range(len(steps))):
        # Temporal difference error
        delta = steps[t].reward + gamma * next_value * (1 - steps[t].done) - steps[t].value

        # GAE combines temporal differences
        advantages[t] = delta + gamma * gae_lambda * (1 - steps[t].done) * next_advantage

        # Return = advantage + value (bootstrap)
        returns[t] = advantages[t] + steps[t].value

        # Carry forward for next iteration
        next_value = steps[t].value
        next_advantage = advantages[t]

    # Normalize advantages for stable learning
    advantages = (advantages - mean(advantages)) / (std(advantages) + 1e-8)

    return {"returns": returns, "advantages": advantages}
```

#### **GAE Intuition**

**Temporal Difference (TD)**: How surprising is the reward given value estimate?

```
δ_t = r_t + γV(s_{t+1}) - V(s_t)
```

**Why GAE?**: Trades off bias-variance

- λ = 1.0: Use full trajectory return (high variance, low bias)
- λ = 0.0: Use 1-step TD (low variance, high bias)
- λ = 0.95: Blend of both (good compromise)

#### **Example Advantage Calculation**

```
Step 1: reward=-5, V=2, done=False
Step 2: reward=-10, V=-1, done=True

Backward pass:
t=2: delta = -10 + 0.99*0 - (-1) = -9
     advantage = -9 + 0 = -9
     return = -9 + (-1) = -10

t=1: delta = -5 + 0.99*(-1) - 2 = -7.99
     advantage = -7.99 + 0.99*0.95*(-9) = -7.99 - 8.46 = -16.45
     return = -16.45 + 2 = -14.45

Result: advantages=[-16.45, -9], returns=[-14.45, -10]
```

### 4.7 Clipping Mechanism

#### **Why Clipping?**

**Problem**: Large probability ratio changes cause optimization instability

**Scenario**:

- Old policy: π_old(a|s) = 0.1
- New policy: π_new(a|s) = 0.9
- Ratio: 0.9/0.1 = 9.0
- Gradient: proportional to ratio × advantage
- **Issue**: 9× change is too aggressive, risks divergence

#### **Clipping Solution**

```python
ratio = exp(log_prob_new - log_prob_old)
clipped_ratio = clamp(ratio, 1 - 0.2, 1 + 0.2)  # [0.8, 1.2]
loss = -min(ratio, clipped_ratio) * advantage
```

**Effect**:

- Ratio capped at [0.8, 1.2]
- Prevents changes > ±20% per update
- Limits trust region automatically

**Graphical Intuition**:

```
With positive advantage (good action):
Without clip:  gradient ∝ ratio (unbounded)
With clip:     gradient ∝ min(ratio, 1.2) (capped at 1.2×)

With negative advantage (bad action):
Without clip:  gradient ∝ ratio (could be tiny)
With clip:     gradient ∝ max(ratio, 0.8) (at least 0.2× reduction)
```

### 4.8 Entropy and Entropy Regularization

#### **What is Policy Entropy?**

For categorical distribution over actions:

```
H(π) = -Σ_a π(a) log π(a)
```

**Interpretation**:

- H = 0: Deterministic (100% on one action)
- H = ln(num_actions): Uniform (equal probability all actions)
- Higher entropy = more stochastic

#### **Entropy Term in Loss**

```python
loss = policy_loss + value_loss - entropy_coef * entropy
```

**Gradient flow**:

```
d(loss)/dθ = d(policy_loss)/dθ + ... - 0.01 * d(entropy)/dθ

d(entropy)/dθ > 0 when policy becomes more deterministic
→ minus sign makes loss increase when policy becomes deterministic
→ gradient pushes towards maintaining entropy
```

#### **Why Maintain Entropy?**

| Aspect             | Deterministic Policy | Stochastic Policy   |
| ------------------ | -------------------- | ------------------- |
| **Efficiency**     | Fast inference       | Slightly slower     |
| **Exploration**    | None (greedy)        | Natural sampling    |
| **Generalization** | Poor on novel states | Better coverage     |
| **Stability**      | Can get stuck        | Avoids local optima |

**Hyperparameter tuning**:

- entropy_coef = 0.01: Only slight encouragement
- entropy_coef = 0.1: Strong encouragement (more exploration)
- entropy_coef = 0.001: Weak encouragement (quick convergence)

**Schedule**: Could also decay over time:

```python
entropy_coef = 0.01 * (1 - episode / max_episodes)  # Decay over time
```

### 4.9 Hyperparameters and Their Impact

#### **Learning Rate (lr = 3e-4)**

```python
optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
```

**Effect**:

- Too high (1e-2): Unstable training, divergence
- Too low (1e-5): Slow convergence, many episodes needed
- 3e-4: Standard RL rate, good compromise

**Typical schedule**: Fixed in current implementation
**Advanced**: Could decay: `lr_t = lr_0 * (1 - episode / max_episodes)`

#### **Discount Factor (gamma = 0.99)**

```python
delta = steps[t].reward + gamma * next_value - steps[t].value
```

**Effect**:

- γ = 0.9: Short-term focus, fast convergence but myopic
- γ = 0.99: Long-term focus, foresight but slower
- γ = 0.999: Very long-term, risky in stochastic environments
- **0.99 chosen**: ~100-step planning horizon (100×0.99^100 ≈ 0.37)

**Intuition**: Balances immediate rewards (job completions) with future state quality

#### **GAE Lambda (gae_lambda = 0.95)**

```python
advantage[t] = delta[t] + gamma * gae_lambda * advantage[t+1]
```

**Effect**:

- λ = 1.0: Full return (high variance)
- λ = 0.95: Good bias-variance tradeoff
- λ = 0.5: More bootstrapping, lower variance
- λ = 0.0: Single-step TD (low variance, high bias)

**0.95 chosen**: Empirically good for continuous control, works here

#### **Clip Ratio (clip_ratio = 0.2)**

```python
clipped_ratio = clamp(ratio, 1 - 0.2, 1 + 0.2)
```

**Effect**:

- clip_ratio = 0.05: Conservative updates, slow learning
- clip_ratio = 0.1: Medium updates, stable
- clip_ratio = 0.2: Moderate updates, fast learning
- clip_ratio = 0.5: Large updates, risky

**0.2 chosen**: Standard PPO setting, good stability/speed tradeoff

#### **Value Coefficient (value_coef = 0.5)**

```python
loss = policy_loss + 0.5 * value_loss - entropy_coef * entropy
```

**Effect**:

- value_coef = 0.0: Don't train value function (poor advantage estimates)
- value_coef = 0.5: Equal weight to policy and value
- value_coef = 1.0: Emphasize value learning (smoother returns)
- value_coef = 0.1: Light value training (high variance advantages)

**0.5 chosen**: Balance value accuracy and policy optimization

#### **Entropy Coefficient (entropy_coef = 0.01)**

```python
loss = ... - 0.01 * entropy
```

**Effect**:

- entropy_coef = 0.0: No entropy bonus (deterministic policy)
- entropy_coef = 0.01: Gentle entropy maintenance
- entropy_coef = 0.1: Strong exploration encouragement
- entropy_coef = 1.0: Dominated by entropy (random policy)

**0.01 chosen**: Small value to maintain exploration without preventing convergence

#### **Training Epochs (train_epochs = 4)**

```python
for epoch in range(train_epochs):
    # Re-use same trajectory 4 times
    for step in steps:
        # Recompute advantage, policy, value
        # Update parameters
```

**Effect**:

- train_epochs = 1: One pass per rollout (high variance)
- train_epochs = 4: Reuse trajectory 4 times (good learning)
- train_epochs = 10: Overtraining on same data (overfitting)

**4 chosen**: Standard PPO, typically 4-5 epochs

---

## 5. Alternative Algorithms

### 5.1 Algorithm Comparison Matrix

| Algorithm | Discrete | Continuous | On/Off Policy | Stability | Sample Efficiency | Implementation |
| --------- | -------- | ---------- | ------------- | --------- | ----------------- | -------------- |
| **PPO**   | ✅        | ❌          | On-policy     | ⭐⭐⭐⭐⭐     | ⭐⭐⭐               | ⭐⭐⭐⭐           |
| **DQN**   | ✅        | ❌          | Off-policy    | ⭐⭐        | ⭐⭐                | ⭐⭐             |
| **A2C**   | ✅        | ✅          | On-policy     | ⭐⭐⭐       | ⭐⭐⭐               | ⭐⭐⭐            |
| **A3C**   | ✅        | ✅          | On-policy     | ⭐⭐        | ⭐⭐⭐⭐              | ⭐              |
| **SAC**   | ❌        | ✅          | Off-policy    | ⭐⭐⭐⭐      | ⭐⭐⭐⭐              | ⭐⭐             |
| **TD3**   | ❌        | ✅          | Off-policy    | ⭐⭐⭐⭐      | ⭐⭐⭐               | ⭐⭐             |
| **TRPO**  | ✅        | ✅          | On-policy     | ⭐⭐⭐⭐⭐     | ⭐⭐⭐               | ⭐              |

### 5.2 Deep Q-Network (DQN)

#### **Algorithm Overview**

DQN learns Q-function: Q(s,a) = expected return from state s taking action a

```
1. Store transitions in replay buffer: (s, a, r, s', done)
2. Sample mini-batch from replay buffer
3. Update Q-network to predict returns
4. Use ε-greedy for exploration
5. Periodically sync target network
```

#### **Why DQN for GPU Scheduling?**

**Advantages**:

- Off-policy: Can reuse old experience efficiently
- Proven in Atari (discrete actions)
- Simple exploration (ε-greedy)

**Disadvantages**:

- **Instability**: Bootstrapping in policy gradient can diverge
- **Overestimation**: Q-values can diverge without careful tuning
- **Slow learning**: Replay buffer needs many samples
- **No uncertainty**: Doesn't explore naturally

#### **Why PPO > DQN for this problem**

| Aspect                         | DQN                            | PPO                         | Winner |
| ------------------------------ | ------------------------------ | --------------------------- | ------ |
| **Stability**                  | Fragile, many tricks needed    | Robust, clipping handles it | PPO    |
| **Convergence**                | Slower (off-policy correction) | Faster (on-policy)          | PPO    |
| **Hyperparameter sensitivity** | High                           | Low                         | PPO    |
| **Offline learning**           | ✅ Naturally supports           | ❌ Not ideal                 | DQN    |

**Verdict**: PPO better for fast convergence on this problem

### 5.3 Actor-Critic (A2C/A3C)

#### **Algorithm Overview**

Two networks learning together:

- **Actor**: Policy network π(a|s), improves action selection
- **Critic**: Value network V(s), estimates state value

```
1. Actor collects trajectory using current policy
2. Critic evaluates trajectory (computes advantages)
3. Actor updated to increase good actions
4. Critic trained to reduce prediction error
```

#### **A2C (Synchronous)**

Multiple workers collect experience synchronously:

```
┌─────────┬─────────┬─────────┐
│Worker 1 │Worker 2 │Worker N │
└────┬────┴────┬────┴────┬────┘
     └─────────┼─────────┘
         Average gradients
              │
              ▼
         Update parameters
```

#### **A3C (Asynchronous)**

Workers update independently:

```
Worker 1 ──┐
Worker 2 ──┼─> Shared parameters (with locks)
Worker N ──┘
```

#### **Why PPO > A2C/A3C?**

| Aspect                  | A2C            | A3C             | PPO           | Winner |
| ----------------------- | -------------- | --------------- | ------------- | ------ |
| **Stability**           | Good           | Poor (async)    | Excellent     | PPO    |
| **Parallel efficiency** | N workers best | N workers worse | 1 worker fine | PPO    |
| **Convergence**         | Good           | Variable        | Excellent     | PPO    |
| **Implementation**      | Medium         | Complex         | Simple        | PPO    |

**Verdict**: PPO more stable, simpler for single-worker setting

### 5.4 Soft Actor-Critic (SAC)

#### **Algorithm Overview**

Off-policy algorithm with maximum entropy framework:

```
1. Policy: Gaussian distribution N(μ, σ)
2. Collect experience, store in replay buffer
3. Update Q-functions from replay buffer
4. Update policy to maximize Q + entropy bonus
5. Auto-tune entropy weight
```

#### **Why SAC for Continuous Control?**

**Strengths**:

- Continuous action space natural
- Auto-tuned entropy (α) adapts exploration
- Off-policy: sample efficient
- Stable training

**Weaknesses**:

- GPU scheduling actions are **discrete** (candidate index)
- Would need to convert discrete → continuous (artificial)
- Unnecessary complexity for this problem

#### **Why PPO > SAC here?**

| Aspect                    | SAC                    | PPO                | Winner |
| ------------------------- | ---------------------- | ------------------ | ------ |
| **Action space**          | Continuous             | Discrete ✅         | PPO    |
| **Implementation**        | Complex (3 networks)   | Simple (1 network) | PPO    |
| **Sample efficiency**     | Excellent (off-policy) | Good (on-policy)   | SAC    |
| **Hyperparameter tuning** | Auto-α, few knobs      | Few hyperparams    | SAC    |

**Verdict**: PPO better because problem is discrete; SAC unnecessary complexity

### 5.5 Twin Delayed Deep Deterministic (TD3)

#### **Algorithm Overview**

Improved DDPG for continuous control:

- Two Q-networks (reduces overestimation)
- Delayed policy updates
- Target smoothing (noise in targets)

#### **Why TD3 Inappropriate Here?**

1. **Continuous actions**: Problem is discrete (action = candidate index)
2. **Overkill**: Solving continuous control problem when discrete suffices
3. **Complexity**: 4 networks (2 Q-nets, 2 target nets) vs PPO's 1

**Verdict**: Wrong algorithm for discrete actions

### 5.6 Trust Region Policy Optimization (TRPO)

#### **Algorithm Overview**

Predecessor to PPO, uses trust region constraint:

```
Maximize: π_new ← argmax E[A(s,a)]
Subject to: KL(π_old || π_new) ≤ δ  # Trust region
```

Solved via line search and natural gradient descent.

#### **PPO vs TRPO**

| Aspect             | TRPO                    | PPO             | Winner |
| ------------------ | ----------------------- | --------------- | ------ |
| **Stability**      | Excellent               | Excellent       | Tie    |
| **Convergence**    | Good                    | Slightly better | PPO    |
| **Complexity**     | High (line search)      | Low (clipping)  | PPO    |
| **Implementation** | Hard (requires Hessian) | Easy (gradient) | PPO    |
| **Performance**    | Comparable              | Comparable      | Tie    |

**PPO Wins Because**: Simpler implementation with comparable performance

#### **Why Not Use TRPO?**

PPO achieves same trust region guarantee more simply:

- TRPO: Complex conjugate gradient method
- PPO: Simple clipping mechanism
- Both prevent catastrophic updates

### 5.7 Why PPO Selected for This Project

#### **Decision Matrix**

**Scoring**: (1=poor, 5=excellent)

| Criterion          | Weight | PPO      | DQN     | A2C     | SAC     | TRPO    | Score          |
| ------------------ | ------ | -------- | ------- | ------- | ------- | ------- | -------------- |
| Discrete actions   | 20%    | 5        | 5       | 5       | 1       | 5       | ✓ PPO tied     |
| Stability          | 25%    | 5        | 2       | 3       | 5       | 5       | ✓ PPO tied     |
| Sample efficiency  | 15%    | 3        | 2       | 3       | 5       | 3       | ✗ SAC wins     |
| Simplicity         | 20%    | 5        | 2       | 4       | 2       | 2       | ✓ PPO wins     |
| Fast convergence   | 15%    | 4        | 2       | 3       | 4       | 4       | ✓ PPO/SAC/TRPO |
| Implementation     | 5%     | 5        | 2       | 4       | 2       | 1       | ✓ PPO wins     |
| **Weighted Score** |        | **4.55** | **2.6** | **3.7** | **3.3** | **3.9** | **PPO Winner** |

#### **Final Justification**

**PPO selected because**:

1. ✅ Excellent for discrete action spaces (our problem)
2. ✅ Stable training (fewer hyperparameter tricks)
3. ✅ Fast convergence (on-policy learning)
4. ✅ Simple to implement and debug
5. ✅ Proven effective for scheduling problems
6. ✅ Natural exploration via stochastic sampling

---

## 6. Dataset and Data Generation

### 6.1 Workload Dataset Overview

#### **Workload Types**

Six deep learning models with different characteristics:

| Model           | Category            | Type           | Base Throughput | Scaling | Iters | Purpose                       |
| --------------- | ------------------- | -------------- | --------------- | ------- | ----- | ----------------------------- |
| **BERT**        | Communication-heavy | NLP            | 50 samples/s    | α=0.90  | 1000  | Distributed training dominant |
| **DeepSpeech2** | Memory-heavy        | Speech         | 60 samples/s    | α=0.88  | 800   | High memory bandwidth         |
| **ImageNet**    | Compute-heavy       | Vision         | 100 samples/s   | α=0.95  | 300   | Compute-intensive training    |
| **YOLOv3**      | Compute-heavy       | Vision         | 80 samples/s    | α=0.93  | 400   | Real-time detection           |
| **CIFAR-10**    | Compute-heavy       | Vision         | 200 samples/s   | α=0.98  | 200   | Fast training (small model)   |
| **NCF**         | Memory-heavy        | Recommendation | 150 samples/s   | α=0.92  | 500   | Embedding-based learning      |

#### **Why These Models?**

- **Compute-heavy** (ImageNet, YOLOv3, CIFAR-10): GPU SM contention when co-scheduled
- **Memory-heavy** (BERT, DeepSpeech2, NCF): Memory bandwidth contention
- **Diverse scaling**: Tests policy's adaptability to different workload types

### 6.2 How Dataset/Environment Data is Generated

#### **Workload Generation Function**

**File**: `fifo.py:build_exact_workload()`

```python
def build_exact_workload(
    seed: int,
    with_poisson_arrivals: bool = True,
    mean_arrival: float = 71.0,
    num_jobs: int = 30
) -> List[DDLJob]:
```

#### **Generation Process**

**Step 1: Model Selection**

```python
models = ["bert", "deepspeech2", "cifar10", "imagenet", "yolov3", "ncf"]
# Sample randomly without replacement (cycle through models)
```

**Step 2: Arrival Time Generation**

```
if with_poisson_arrivals:
    inter_arrival = Exponential(λ=1/mean_arrival)  # mean_arrival = 71s
    arrival_times = cumsum(inter_arrivals)
else:
    # Immediate arrivals for faster training
    arrival_times = [0]
```

**Step 3: Job Parameter Assignment**
For each job:

```python
# Model-specific parameters from trace
α_comp, β_comp, α_comm, β_comm = model_params[model_name]
num_gpus = random.choice([1, 2, 4])
batch_size = random.choice([32, 64, 128])
num_iters = model_config["num_iters"]

job = DDLJob(
    job_id=i,
    arrival_time=arrival_times[i],
    num_gpus=num_gpus,
    batch_size=batch_size,
    num_iters=num_iters,
    alpha_comp=α_comp,
    beta_comp=β_comp,
    alpha_comm=α_comm,
    beta_comm=β_comm,
    delta=max(alpha_comm, alpha_comp),  # min aggregation norm
    msg_size=batch_size * 4.0,  # bytes for communication
    model_name=model_name
)
```

**Example Job**:

```python
DDLJob(
    job_id=5,
    arrival_time=355.3,          # Poisson-sampled
    num_gpus=4,                  # Random [1,2,4]
    batch_size=128,              # Random [32,64,128]
    num_iters=1000,              # From model config
    alpha_comp=1.5,              # Model parameter
    beta_comp=0.003,             # Model parameter
    alpha_comm=0.5,              # Model parameter
    beta_comm=0.001,             # Model parameter
    delta=1.5,                   # max(comm, comp)
    msg_size=512.0,              # batch_size * 4
    model_name="bert"
)
```

### 6.3 Input Features and Preprocessing

#### **Feature Extraction** (gpu_rl/candidate_builder.py:_features())

For each candidate action, compute 24-dimensional feature vector:

**Code**:

```python
def _features(obs, job, partner, action_flags, theorem_jct=0.0):
    cluster = obs["cluster"]
    total_gpus = len(cluster.gpus)

    # 1. Global features (6)
    global_features = [
        obs["time"] / 10000.0,
        snapshot["free"] / total_gpus,
        snapshot["occupied_by_one"] / total_gpus,
        snapshot["full"] / total_gpus,
        len(obs["pending_jobs"]) / total_jobs,
        len(obs["running_jobs"]) / total_jobs,
    ]

    # 2. Primary job features (7)
    job_features = [
        (obs["time"] - job.arrival_time) / 10000.0,          # Wait time
        job.remaining_solo_time() / 10000.0,                 # Est. exec time
        job.num_gpus / total_gpus,                           # GPU fraction
        job.batch_size / 128.0,                              # Batch fraction
        job.remaining_iters() / 5000.0,                      # Iteration fraction
        job.estimated_memory_gb(None) / 40.0,                # Memory fraction
        MODEL_CATEGORY.get(job.model_name, 0.0)              # Model type
    ]

    # 3. Partner job features (7)
    partner_features = [... same as job_features for partner ...]

    # 4. Action flags (3)
    action_flags = [1.0, 0.0, 0.0]  # e.g., solo=1, share=0, wait=0

    # 5. Theorem JCT (1)
    theorem_jct = [theorem_jct / 10000.0]

    return np.array(global_features + job_features + partner_features + 
                    action_flags + [theorem_jct])
```

#### **Normalization Strategy**

All features normalized to approximately [-1, 1] range:

| Feature        | Min | Max    | Norm Factor     |
| -------------- | --- | ------ | --------------- |
| Time, duration | 0   | 10000s | / 10000         |
| GPU counts     | 0   | 16     | / 16            |
| Batch sizes    | 1   | 128    | / 128           |
| Iterations     | 0   | 5000   | / 5000          |
| Memory (GB)    | 0   | 40     | / 40            |
| Model type     | 0   | 1      | 0 or 1 (binary) |

**Why normalize?**

- Neural networks learn better with [-1, 1] inputs
- Prevents gradient vanishing/exploding
- Fair weighting across features (no feature dominates)

### 6.4 Simulation Logic and Environment Steps

#### **Environment Step Execution**

**File**: `gpu_env/env.py:step()`

```python
def step(self, action=None):
    # 1. Apply scheduling action
    if isinstance(action, dict):
        for job_id, decision in action.items():
            job = find_job_by_id(job_id)
            self._start_job(job, decision)

    # 2. Simulate until next event
    reward = 0.0
    done = False

    while len(self.timeline) > 0:
        next_time, event = self.timeline.pop()
        self.wall_time = next_time

        # Handle job arrival
        if isinstance(event, tuple) and event[0] == "arrival":
            job_id = event[1]
            job = self.jobs[job_id]
            self.pending_jobs.append(job)
            if self.auto_schedule_events:
                self._apply_scheduler()  # Run baseline if enabled
            break  # Return to policy for decision

        # Handle job completion
        if isinstance(event, CompletionEvent):
            job = find_job_by_id(event.job_id)
            if event.version != job.completion_event_version:
                continue  # Stale event

            # Job finishes
            partner = job.sharing_partner
            job.advance_progress(self.wall_time)
            self.running_jobs.remove(job)
            self.finished_jobs.append(job)

            # Reward calculation
            jct = job.completion_time - job.arrival_time
            reward -= jct

            # Restore partner if co-scheduled
            if partner:
                self._restore_partner_after_completion(partner)

            if self.auto_schedule_events:
                self._apply_scheduler()
            break  # Return to policy

    # 3. Check termination
    if len(self.finished_jobs) == len(self.jobs):
        done = True

    return self.observe(), reward, done
```

#### **Timeline Management**

Events stored in priority queue (min-heap by time):

```python
class Timeline:
    def __init__(self):
        self.events = []  # [(time, event), ...]

    def push(self, time, event):
        heapq.heappush(self.events, (time, event))

    def pop(self):
        return heapq.heappop(self.events)
```

**Events**:

1. **Job Arrival**: (arrival_time, ("arrival", job_id))
2. **Job Completion**: (completion_time, CompletionEvent(job_id, version))

### 6.5 Training vs Evaluation Data

#### **Training Data**

**Source**: Synthetic workloads generated on-the-fly

```python
for episode in range(200):
    # Generate new workload
    episode_seed = random.randint(0, 2**31-1)
    env = make_env(seed=episode_seed, num_jobs=30, ...)

    # Collect trajectory
    steps, summary, _ = run_policy_episode(
        policy=current_policy,
        seed=episode_seed,
        deterministic=False,  # Exploration
        ...
    )

    # Update policy
    ppo_update(policy, optimizer, steps, ...)
```

**Characteristics**:

- Different workload (seed) each episode
- Stochastic policy (exploration)
- 200-1000 jobs typical
- Variable episode lengths (30-100 steps)

#### **Evaluation Data**

**Source**: Fixed seeds for reproducibility

```python
eval_seeds = [10_001, 10_002, 10_003]  # Fixed

for seed in eval_seeds:
    steps, metrics, _ = run_policy_episode(
        policy=current_policy,
        seed=seed,
        deterministic=True,  # No exploration
        ...
    )

    # Record metrics
    avg_jct, p50_jct, p99_jct, ...
```

**Characteristics**:

- Fixed seeds for comparison
- Deterministic policy (no exploration)
- Same evaluation workload across all policies
- Enables fair comparison

### 6.6 Data Storage and Loading Pipeline

#### **Checkpoint Saving**

**File**: `gpu_rl/train.py:113-124`

```python
checkpoint = {
    "model_state_dict": policy.state_dict(),
    "args": vars(args),
    "feature_dim": FEATURE_DIM,
    "hidden_dim": args.hidden_dim,
    "episode": episode,
    "eval_avg_jct": eval_avg_jct,
}
torch.save(checkpoint, model_dir / "latest.pt")

if eval_avg_jct < best_eval_jct:
    torch.save(checkpoint, model_dir / "best.pt")
```

#### **Metrics Logging**

**File**: `gpu_rl/train.py:78-84`

```python
csv_file = "results/gpu_rl/training_metrics.csv"
fieldnames = [
    "episode", "seed", "return", "jobs_finished", 
    "avg_jct", "makespan", "loss", "policy_loss", 
    "value_loss", "entropy", "eval_avg_jct"
]

# Each episode: one row with all metrics
```

**Output**:

```csv
episode,seed,return,jobs_finished,avg_jct,makespan,loss,policy_loss,value_loss,entropy,eval_avg_jct
1,1234567,-1523.45,30,50.78,500.2,0.34,0.22,0.18,1.23,
...
200,9876543,-980.23,30,32.15,320.1,0.02,0.01,0.01,0.45,32.15
```

#### **Model Loading**

```python
checkpoint = torch.load("models/best.pt")
policy = CandidateActorCritic(
    feature_dim=checkpoint["feature_dim"],
    hidden_dim=checkpoint["hidden_dim"]
)
policy.load_state_dict(checkpoint["model_state_dict"])
policy.eval()  # Evaluation mode
```

---

## 7. Training and Evaluation

### 7.1 Training Workflow Step-by-Step

#### **Initialization Phase**

```python
# 1. Create policy network
policy = CandidateActorCritic(feature_dim=24, hidden_dim=128)

# 2. Create optimizer
optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)

# 3. Setup device (CPU or GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
policy.to(device)

# 4. Create output directories
model_dir.mkdir(parents=True, exist_ok=True)
result_dir.mkdir(parents=True, exist_ok=True)
```

#### **Main Training Loop**

```python
best_eval_jct = float("inf")

for episode in range(1, num_episodes + 1):

    ### Step 1: Collect Rollout Data ###
    episode_seed = random.randint(0, 2**31 - 1)
    steps, summary, env = run_policy_episode(
        policy=policy,
        seed=episode_seed,
        num_jobs=30,
        num_servers=4,
        gpus_per_server=4,
        deterministic=False,  # Exploration (sampling)
        device=device,
        collect=True  # Store trajectory
    )

    # steps: List[RolloutStep] with trajectory data
    # summary: {"jobs_finished": 30, "avg_jct": 50.2, ...}

    ### Step 2: Update Policy via PPO ###
    update_metrics = ppo_update(
        policy=policy,
        optimizer=optimizer,
        steps=steps,
        train_epochs=4,
        gamma=0.99,
        gae_lambda=0.95,
        device=device
    )

    # update_metrics: {"loss": 0.12, "policy_loss": 0.08, ...}

    ### Step 3: Periodic Evaluation ###
    eval_avg_jct = ""
    if episode % eval_interval == 0 or episode == num_episodes:
        eval_avg_jct, eval_rows = evaluate_policy(
            policy=policy,
            args=args,
            device=device,
            seeds=[10_001, 10_002, 10_003]
        )

        # Save checkpoints
        checkpoint = {
            "model_state_dict": policy.state_dict(),
            "episode": episode,
            "eval_avg_jct": eval_avg_jct,
            ...
        }
        torch.save(checkpoint, model_dir / "latest.pt")

        if eval_avg_jct < best_eval_jct:
            best_eval_jct = eval_avg_jct
            torch.save(checkpoint, model_dir / "best.pt")

    ### Step 4: Log Results ###
    row = {
        "episode": episode,
        "seed": episode_seed,
        "return": sum(step.reward for step in steps),
        "jobs_finished": summary["jobs_finished"],
        "avg_jct": summary["avg_jct"],
        "makespan": summary["makespan"],
        "loss": update_metrics["loss"],
        "policy_loss": update_metrics["policy_loss"],
        "value_loss": update_metrics["value_loss"],
        "entropy": update_metrics["entropy"],
        "eval_avg_jct": eval_avg_jct,
    }

    writer.writerow(row)
    print(f"episode={episode} avg_jct={summary['avg_jct']:.2f} "
          f"loss={update_metrics['loss']:.4f} eval={eval_avg_jct}")
```

#### **Typical Timeline**

```
Episode 1:
  - Generate workload (30 jobs) with seed S1
  - Run policy episode (~50 steps, ~3 min wall-clock)
  - PPO update (4 epochs, ~30 sec)
  - Log metrics
  - Total: ~3.5 min

Episodes 1-200:
  - Training: 3.5 min/episode × 200 = 700 min ≈ 12 hours
  - But: Eval every 10 episodes
  - With eval: ~14 hours total on GPU
```

### 7.2 Model Checkpointing

#### **Checkpoint Strategy**

```python
# Save after every evaluation
if episode % eval_interval == 0:
    torch.save({
        "model_state_dict": policy.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),  # Could add this
        "episode": episode,
        "eval_avg_jct": eval_avg_jct,
        "args": vars(args),
        "feature_dim": FEATURE_DIM,
        "hidden_dim": args.hidden_dim,
    }, model_dir / f"checkpoint_ep{episode}.pt")
```

#### **Best Model Tracking**

```python
best_eval_jct = float("inf")

if eval_avg_jct < best_eval_jct:
    best_eval_jct = eval_avg_jct
    torch.save(checkpoint, model_dir / "best.pt")
    print(f"New best model! JCT: {eval_avg_jct:.2f}")
```

#### **Loading Checkpoints**

```python
# Resume training from checkpoint
checkpoint = torch.load("models/gpu_rl/latest.pt")
policy.load_state_dict(checkpoint["model_state_dict"])
start_episode = checkpoint["episode"] + 1

# Or load best model for evaluation
best_checkpoint = torch.load("models/gpu_rl/best.pt")
policy.load_state_dict(best_checkpoint["model_state_dict"])
```

### 7.3 Evaluation Metrics

#### **Performance Metrics**

Computed per evaluation run:

```python
def evaluate_policy(policy, seeds, deterministic=True):
    rows = []

    for seed in seeds:
        steps, metrics, env = run_policy_episode(
            policy=policy,
            seed=seed,
            deterministic=True,  # Greedy action selection
            ...
        )

        # Extract metrics from final environment
        jcts = [job.completion_time - job.arrival_time 
                for job in env.finished_jobs]

        metrics = {
            "jobs_finished": len(env.finished_jobs),
            "avg_jct": mean(jcts),
            "p50_jct": percentile(jcts, 50),
            "p99_jct": percentile(jcts, 99),
            "min_jct": min(jcts),
            "max_jct": max(jcts),
            "makespan": max(job.completion_time 
                          for job in env.finished_jobs),
            "cluster_goodput": total_samples / makespan,
        }

        rows.append(metrics)

    # Average across seeds
    avg_jct = mean([row["avg_jct"] for row in rows])
    return avg_jct, rows
```

#### **Training Metrics**

Logged during training:

| Metric          | Definition                | Typical Range | Interpretation                         |
| --------------- | ------------------------- | ------------- | -------------------------------------- |
| **return**      | Sum of episode rewards    | -2000 to -100 | More negative = worse (higher JCT)     |
| **avg_jct**     | Mean job completion time  | 30-200 sec    | Lower is better                        |
| **makespan**    | Time to finish all jobs   | 300-1000 sec  | Lower is better                        |
| **loss**        | Total PPO loss            | 0.01-1.0      | Lower is better                        |
| **policy_loss** | Policy gradient component | 0.001-0.5     | Lower indicates convergence            |
| **value_loss**  | Value prediction error    | 0.001-0.5     | Lower indicates better value estimates |
| **entropy**     | Policy stochasticity      | 0.5-2.0 nats  | Balanced: should stay ~0.5-1.0         |

### 7.4 Convergence Indicators

#### **Training Convergence Signals**

```
Episodes 1-50:   Policy explores, high variance
                 avg_jct: 150 → 80 (high variance)
                 entropy: 1.5 → 1.2
                 loss: 0.5 → 0.2

Episodes 51-100: Policy specializes, lower variance
                 avg_jct: 80 → 45 (low variance)
                 entropy: 1.2 → 0.7
                 loss: 0.2 → 0.05

Episodes 101+:   Policy converged
                 avg_jct: ~40-45 (stable)
                 entropy: ~0.5 (maintained)
                 loss: ~0.01-0.02 (near-zero)
```

#### **Convergence Criteria**

**Training converged when**:

1. `avg_jct` improvement < 1% over 20 episodes
2. `loss` < 0.01 for 10+ consecutive episodes
3. `entropy` stabilized (not decreasing further)
4. `eval_avg_jct` plateau for 30 episodes

**Example**:

```python
if (episode > 100 and 
    abs(current_avg_jct - prev_10_avg) / prev_10_avg < 0.01 and
    update_metrics["loss"] < 0.01):
    print("Converged!")
    break
```

### 7.5 Logging and Monitoring System

#### **CSV Logging**

**File**: `results/gpu_rl/training_metrics.csv`

```python
with open(metrics_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=[
        "episode", "seed", "return", "jobs_finished", "avg_jct", 
        "makespan", "loss", "policy_loss", "value_loss", "entropy", 
        "eval_avg_jct"
    ])
    writer.writeheader()

    for episode in range(1, num_episodes + 1):
        row = {
            "episode": episode,
            "seed": episode_seed,
            "return": sum(step.reward for step in steps),
            "jobs_finished": summary["jobs_finished"],
            "avg_jct": summary["avg_jct"],
            "makespan": summary["makespan"],
            "loss": update_metrics["loss"],
            "policy_loss": update_metrics["policy_loss"],
            "value_loss": update_metrics["value_loss"],
            "entropy": update_metrics["entropy"],
            "eval_avg_jct": eval_avg_jct if evaluated else "",
        }
        writer.writerow(row)
        f.flush()
```

#### **Console Output**

```
episode=1 jobs=30 avg_jct=150.23 loss=0.5234 eval_avg_jct=
episode=2 jobs=30 avg_jct=145.67 loss=0.4521 eval_avg_jct=
...
episode=10 jobs=30 avg_jct=125.45 loss=0.2134 eval_avg_jct=121.34
```

#### **Visualization Scripts**

Create plots from CSV:

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/gpu_rl/training_metrics.csv")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# Plot 1: Evaluation JCT over episodes
axes[0,0].plot(df["episode"], df["eval_avg_jct"], 'b-', label="Eval JCT")
axes[0,0].set_xlabel("Episode")
axes[0,0].set_ylabel("Avg JCT (sec)")
axes[0,0].set_title("Evaluation Performance")

# Plot 2: Training loss
axes[0,1].plot(df["episode"], df["loss"], 'r-', label="Total Loss")
axes[0,1].set_xlabel("Episode")
axes[0,1].set_ylabel("Loss")
axes[0,1].set_title("Training Loss")

# Plot 3: Entropy
axes[1,0].plot(df["episode"], df["entropy"], 'g-', label="Entropy")
axes[1,0].set_xlabel("Episode")
axes[1,0].set_ylabel("Entropy (nats)")
axes[1,0].set_title("Policy Entropy")

# Plot 4: Components
axes[1,1].plot(df["episode"], df["policy_loss"], label="Policy Loss")
axes[1,1].plot(df["episode"], df["value_loss"], label="Value Loss")
axes[1,1].set_xlabel("Episode")
axes[1,1].set_ylabel("Loss Component")
axes[1,1].set_title("Loss Breakdown")
axes[1,1].legend()

plt.tight_layout()
plt.savefig("training_progress.png")
```

---

## 8. Graphs and Metrics

### 8.1 Evaluation JCT Curve

#### **What It Shows**

```
Avg JCT (seconds)
120 |
    | ●
100 | ●  ●
    |  ●   ●
 80 |    ●   ●  ●
    |         ●   ●
 60 |           ●    ●
    |              ●  ●
 40 |                ●
    |                 ● ●
 20 |
    └────────────────────────── Episode
      0   25   50   75  100 125
```

**Interpretation**:

- **Y-axis**: Average Job Completion Time (lower is better)
- **X-axis**: Training episode number
- **Trajectory**: Descending curve indicates learning
- **Plateau**: Indicates convergence

**Example Readings**:

- Episode 1: 150s (untrained, random policy)
- Episode 50: 60s (learned reasonable scheduling)
- Episode 100: 42s (converged)
- Episode 200: 40s (stable, no improvement)

#### **What Each Phase Indicates**

| Phase           | Episodes | Pattern                    | Interpretation                     |
| --------------- | -------- | -------------------------- | ---------------------------------- |
| **Exploration** | 1-20     | High variance, downtrend   | Policy learning basic patterns     |
| **Refinement**  | 21-75    | Lower variance, steep drop | Policy converging to good strategy |
| **Convergence** | 76-150   | Plateau or minor changes   | Policy found local optimum         |
| **Stability**   | 151+     | Flat line                  | Converged; no further improvement  |

#### **Success Criteria**

✅ **Good training**:

- Final JCT < 50% of initial random
- Convergence by episode 100
- Smooth curve without sharp jumps

❌ **Problem signs**:

- No improvement (flat line throughout)
- Spiky/oscillating curve
- Divergence (increasing over time)

### 8.2 Training Loss Curves

#### **Total Loss**

```
Loss
1.0 |●
0.8 |●  ●
0.6 |  ●  ●
0.4 |     ●  ●
0.2 |        ●  ●
0.0 |          ●●●
    └─────────────── Episode
```

**Components**:

```
Total Loss = Policy Loss + 0.5 * Value Loss - 0.01 * Entropy
```

**Interpretation**:

- **Y-axis**: Loss value (lower is better)
- **X-axis**: Episode number
- **Trend**: Should decrease and stabilize
- **Plateau**: Indicates convergence

**Example**:

- Episode 1: Loss = 0.50
- Episode 50: Loss = 0.12
- Episode 100: Loss = 0.02
- Episode 200: Loss = 0.01-0.03 (stable)

#### **Policy Loss Breakdown**

```
Policy Loss = -min(ratio * advantage, clipped_ratio * advantage)
```

**Why decreases**:

- Early: Many bad actions (negative advantages) → high loss
- Late: Most actions have positive/balanced advantages → low loss
- Minimum at convergence: Loss ≈ 0 (policy stable)

#### **Value Loss Breakdown**

```
Value Loss = (V(s) - returns)^2
```

**Trajectory**:

- Early: Value function random → MSE high (~0.5)
- Mid: Value learning improves → MSE decreasing (~0.1)
- Late: Value accurate → MSE low (~0.01)

**Example**:

```
Episode  Policy Loss  Value Loss  Total Loss
1        0.30         0.50        0.30 + 0.5*0.50 - 0.01*1.5 = 0.54
50       0.05         0.10        0.05 + 0.5*0.10 - 0.01*0.8 = 0.09
100      0.01         0.02        0.01 + 0.5*0.02 - 0.01*0.5 = 0.01
```

### 8.3 Entropy and KL Divergence

#### **Policy Entropy**

```
Entropy (nats)
2.0 |●
1.5 | ● ●
1.0 |   ●  ●
0.5 |      ●●●
0.0 |
    └───────── Episode
```

**Definition**:

```
H(π) = -Σ π(a) log π(a)
```

For K candidate actions:

- Max entropy: H = ln(K) (uniform distribution)
- Min entropy: H = 0 (deterministic)

**Typical Range**:

- If 5 candidates: H_max = ln(5) = 1.61 nats
- Early training: H ≈ 1.4 (fairly uniform)
- Late training: H ≈ 0.5 (peaked on few actions)

**Interpretation**:

- **High entropy (1.0-1.6)**: Policy exploring all options
- **Medium entropy (0.5-1.0)**: Policy has preferences but still flexible
- **Low entropy (0.0-0.5)**: Policy deterministic, risk of suboptimality
- **Ideal**: 0.5-0.8 (explores enough without being random)

#### **Why Entropy Decreases**

```
Loss term: -0.01 * entropy

d(loss)/d(θ) = -0.01 * d(entropy)/d(θ)

If entropy increases, loss increases (since we're minimizing loss)
→ Gradient pushes towards lower entropy
```

BUT entropy coefficient is small (0.01), so:

- Primary goal: Maximize advantage (reduce loss)
- Secondary goal: Maintain entropy bonus

Result: Entropy decays gradually as policy specializes

### 8.4 Success Rate and Performance Metrics

#### **Job Completion Rate**

```
Jobs Completed
30 |●●●●●●●●●●
   |●●●●●●●●●●
   |
25 |
   |
20 |
   |
15 |
   └─────────── Episode
```

**Metric**: `len(env.finished_jobs)`

**Interpretation**:

- 30 jobs in workload
- All training episodes should complete all 30
- If less: Policy timeout or deadlock (debugging needed)

#### **JCT Distribution Metrics**

| Metric         | Definition           | Example | Interpretation              |
| -------------- | -------------------- | ------- | --------------------------- |
| **Min JCT**    | Fastest job          | 5 sec   | Small job completes quickly |
| **Avg JCT**    | Mean completion time | 42 sec  | Average response time       |
| **Median JCT** | 50th percentile      | 40 sec  | Typical job time            |
| **P99 JCT**    | 99th percentile      | 180 sec | Worst-case outlier          |
| **Max JCT**    | Slowest job          | 250 sec | Longest-running job         |

**Why these matter**:

- **Min**: Best case scenario
- **Avg**: Primary optimization target
- **Median**: Typical user experience
- **P99**: SLA compliance (service level agreements)
- **Max**: Worst-case latency

#### **Example Evaluation Results**

```
Policy: RL (trained 200 episodes)
Workload: 30 BERT/ImageNet/CIFAR jobs

Metric          Value    vs FIFO   vs SJF-BSBF
─────────────────────────────────────────────
Min JCT         5.2 sec  -10%      -8%
Avg JCT        42.1 sec  -32%     -18%
Median JCT     39.8 sec  -35%     -20%
P99 JCT       180.5 sec  -28%     -15%
Max JCT       245.3 sec  -20%     -12%
Makespan      320.0 sec  -22%     -10%
─────────────────────────────────────────────
```

**Interpretation**:

- RL outperforms FIFO baseline by 32% on avg JCT
- RL outperforms SJF-BSBF (heuristic) by 18% on avg JCT
- Strong improvement in tail metrics (P99)

### 8.5 Utilization and Efficiency Metrics

#### **GPU Utilization**

```
GPU Utilization (%)
100%|████████████
    |████████████
 75%|████████░░░░
    |████████░░░░
 50%|████░░░░░░░░
    |████░░░░░░░░
 25%|██░░░░░░░░░░
    |░░░░░░░░░░░░
  0%|
    └─────────────── Time
```

**Definition**:

```
GPU Util = (GPUs in use) / (Total GPUs) * 100%
```

**Typical pattern**:

- Early: Low utilization (jobs arriving, scheduling takes time)
- Mid: High utilization (30-80% typical)
- Late: Declining (last few jobs, GPUs freed)

#### **Cluster Goodput**

```
Goodput = Total Samples Processed / Makespan
```

**Example calculation**:

- Job 1: 1000 iters × 100 samples/iter = 100K samples
- Job 2: 500 iters × 150 samples/iter = 75K samples
- Job 3: 800 iters × 80 samples/iter = 64K samples
- Total samples: 239K
- Makespan: 400 seconds
- **Goodput = 239,000 / 400 = 597.5 samples/sec**

**Comparison**:

- FIFO goodput: 450 samples/sec
- SJF-BSBF goodput: 520 samples/sec
- RL goodput: 597.5 samples/sec (+32% vs FIFO)

#### **Fragmentation Metric**

**GPU Fragmentation** = 1 - (max contiguous free GPUs) / (total GPUs)

```
Scenario 1: [XXXX XXXX XXXX ____]  (contiguous free)
Fragmentation = 1 - 4/16 = 0.75

Scenario 2: [X_X_X_X_ X_X_X_X_]  (scattered free)
Fragmentation = 1 - 1/16 = 0.94
```

**Why it matters**:

- High fragmentation → hard to schedule large jobs
- Good policies minimize fragmentation
- RL learns to consolidate job placement

### 8.6 Learning Stability and Convergence Indicators

#### **Reward Curve Smoothness**

**Smooth curve** ✅:

```
Return (episode reward)
 -500|
     |  ●
     | ●  ●
-1000|   ●   ●
     |      ●  ●
-1500|         ●
     |          ●●●
     └────────────── Episode
```

**Oscillating curve** ❌:

```
Return
 -500|  ● ● ●
     | ●   ●  ●
-1000|●       ●
     |         ●●●●
-1500|●  ●  ●  ●
     └────────────── Episode
```

**Why smooth is better**:

- Indicates stable learning
- Gradient updates moderate
- Policy converging smoothly

**Why oscillations occur**:

- Learning rate too high
- High variance in trajectories
- Insufficient averaging

#### **Loss Convergence**

**Well-behaved** ✅:

```
Total Loss
  1.0|●
  0.5| ●●
  0.1|   ●●●
     └─────── Episode
(Smooth exponential decay, then plateau)
```

**Divergence** ❌:

```
Total Loss
  10|           ●
  5 |      ●        ●
  1 |●●           ●
     └─────── Episode
(Chaotic, no clear trend)
```

**Causes of divergence**:

- Learning rate too high (gradient explosion)
- Insufficient gradient clipping
- Bad reward scaling

#### **Entropy Decay Pattern**

**Healthy** ✅:

```
Entropy
  2.0|●
  1.5|●●
  1.0|  ●●●
  0.5|     ●●●●
  0.0|
     └──────── Episode
(Smooth decay to stable level)
```

**Too fast** ❌:

```
Entropy
  2.0|●
  1.5|
  1.0|
  0.5| ●
  0.0|●●●●●
     └──────── Episode
(Drops to zero, loses exploration)
```

**Too slow** ❌:

```
Entropy
  2.0|●●●●●
  1.5|●●●●●
  1.0|●●●●●
     └──────── Episode
(Stays high, policy doesn't specialize)
```

---

## 9. Inference and Deployment

### 9.1 Inference Pipeline

#### **Loading and Preparation**

```python
import torch
from gpu_rl.policy import CandidateActorCritic

# 1. Load checkpoint
checkpoint = torch.load("models/gpu_rl/best.pt")

# 2. Recreate policy
policy = CandidateActorCritic(
    feature_dim=24,
    hidden_dim=128
)

# 3. Load trained weights
policy.load_state_dict(checkpoint["model_state_dict"])

# 4. Eval mode (disables dropout, etc.)
policy.eval()

# 5. Move to device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
policy.to(device)
```

#### **Per-Decision Inference**

```python
def make_scheduling_decision(env, policy, device):
    """Given current environment, return scheduling action"""

    # 1. Observe state
    obs = env.observe()

    # 2. Build candidate actions
    candidates = build_candidates(obs, env.interference_model)

    if not candidates:
        return None  # No feasible actions

    # 3. Vectorize features
    features = candidate_feature_matrix(candidates)  # [num_cand, 24]
    features_t = torch.as_tensor(
        features,
        dtype=torch.float32,
        device=device
    )

    # 4. Forward pass
    with torch.no_grad():  # No gradients for inference
        action_idx, log_prob, value, entropy = policy.act(
            features_t,
            deterministic=True  # Greedy: argmax
        )

    # 5. Extract action
    action_idx = int(action_idx.item())
    selected_candidate = candidates[action_idx]

    # 6. Convert to environment action
    env_action = selected_candidate.to_env_action()

    return env_action
```

#### **Inference Timing**

```
For each scheduling opportunity:
  1. Observe state: 1-2 ms
  2. Build candidates: 5-10 ms
  3. Feature extraction: 0.5-1 ms
  4. Network forward pass: 1-2 ms (CPU), 0.1-0.5 ms (GPU)
  5. Total latency: ~8-15 ms

At scale (e.g., 100 pending decisions):
  - Sequential: 800-1500 ms
  - Batch inference: 20-50 ms (vectorize across 100 states)
```

### 9.2 Real-Time Decision-Making Flow

#### **Scheduling Decision Loop**

```
While cluster active:

  1. EVENT: Job arrives or job completes
     └─> env.step() returns new obs

  2. CHECK: Any pending jobs?
     └─> If no, done

  3. BUILD: Generate feasible candidates
     └─> Solo actions, share actions, or wait

  4. POLICY: Run inference to select action
     └─> Neural network predicts best action

  5. EXECUTE: Apply selected action
     └─> Allocate job to GPUs

  6. SIMULATE: Run environment
     └─> Time advances to next event

  7. REPEAT: Loop to step 1
```

#### **Decision Flow Diagram**

```
┌─────────────────┐
│ Pending Jobs?   │──No──> DONE
└────────┬────────┘
         │ Yes
         ▼
┌─────────────────────────────────┐
│ Build Candidates                │
│ (feasible actions)              │
└────────┬────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│ Extract Features (24-d vector)  │
└────────┬────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│ Policy Network Inference        │
│ π(a|s) → Select action          │
└────────┬────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│ Execute Action                  │
│ (allocate job to GPUs)          │
└────────┬────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│ Simulate Environment            │
│ (time advances)                 │
└────────┬────────────────────────┘
         │
         └──> Loop back
```

### 9.3 Deployment Architecture

#### **Option 1: Simulator-Based Deployment**

```
┌─────────────────────────────────────┐
│       Kubernetes Cluster            │
│  (with GPU nodes)                   │
└──────────────┬──────────────────────┘
               │
        ┌──────┴───────┐
        ▼              ▼
    ┌────────┐   ┌──────────┐
    │Scheduler│   │Job Queue │
    │Service  │   │(etcd)    │
    └────┬───┘   └──────────┘
         │
         ▼
    ┌──────────────────────────────┐
    │  GPU Environment Simulator   │
    │  (in scheduler)              │
    │                              │
    │  1. Observe cluster state    │
    │  2. Call policy.act()        │
    │  3. Get scheduling decision  │
    │  4. Apply to real cluster    │
    └──────────────────────────────┘
         │
         ▼
    ┌──────────────────────────────┐
    │    GPU Node Pool             │
    │  (nodes with GPUs)           │
    └──────────────────────────────┘
```

**Pros**:

- Accurate simulation of decisions
- Can pre-simulate and optimize
- Safe testing before deployment

**Cons**:

- Simulator state must track reality
- Handles only expected workloads
- Diverges if reality differs

#### **Option 2: Real Cluster Deployment**

```
┌──────────────────────────────────────┐
│  Real GPU Cluster (Kubernetes)       │
└───────────┬────────────────────────┐ │
            │                        │ │
    ┌───────┴────────┐     ┌────────┴┴┐
    │ Node Pool A    │     │ Node Pool B│
    │ (8× GPU)       │     │ (8× GPU)   │
    └────┬───────────┘     └────┬───────┘
         │                       │
         └───────────┬───────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │ Scheduler Pod         │
         │ (running policy)      │
         │                       │
         │ 1. Query Prometheus   │
         │    (real metrics)     │
         │ 2. Construct state    │
         │ 3. Call policy.act()  │
         │ 4. Issue scheduleCmd  │
         │ 5. Monitor outcome    │
         └───────────────────────┘
              │         ▲
              │         │
              └─────────┘
            (feedback loop)
```

**Pros**:

- Operates on real data
- Handles unexpected events
- Continuous improvement

**Cons**:

- High risk of errors
- Needs careful validation
- Real-time constraints strict

### 9.4 Scalability Considerations

#### **Computational Complexity**

```
Per decision:
  Feature extraction: O(num_candidates)
  Network forward pass: O(num_candidates × 24 × 128 × 128)

Total: O(num_candidates × 20,000) FLOPS

Typical: 5-10 candidates → 100K-200K FLOPS
Inference time: ~1-2 ms on modern GPU/CPU
```

#### **Scaling to Larger Clusters**

**Problem**: As cluster grows, decisions become more complex

**Scaling strategies**:

1. **Batch Inference**:
   
   ```python
   # Instead of: one policy call per job
   for job in pending_jobs:
    obs = env.observe()
    action = policy.act(job)
   ```

# Do: batch all decisions

all_obs = [env.observe() for _ in pending_jobs]
all_features = vectorize_all_obs(all_obs)  # [batch, num_cands, 24]
all_actions = policy.act_batch(all_features)  # [batch] actions

```
2. **Hierarchical Scheduling**:
```python
# Level 1: Cluster-level scheduling (all nodes)
# Level 2: Node-level scheduling (within node)
# Each level uses separate policy
```

3. **Candidate Pruning**:
   
   ```python
   # Instead of: consider all candidates
   candidates = build_candidates(obs, interference_model)  # 50-100 candidates
   ```

# Do: prune to top candidates

pruned_candidates = prune_candidates(candidates, top_k=10)
action = policy.act(pruned_candidates)

```
#### **Memory Requirements**
```

Model size:
  Network parameters: ~36,200
  Float32: 36,200 × 4 bytes = 144 KB

Per-decision buffer:
  Candidate features: [num_cands, 24] × 4 = ~10 KB per decision

Total runtime: <1 MB

```
**Scalable to**:
- Single GPU cluster: ✅ Easily
- Multi-GPU cluster (1000s of GPUs): ✅ With batching
- Geo-distributed (across data centers): ⚠️ Would need policy distribution

---

## 10. Code-Level Explanation

### 10.1 Important Classes and Functions

#### **CandidateActorCritic (gpu_rl/policy.py)**

```python
class CandidateActorCritic(nn.Module):
    """Actor-Critic network for GPU scheduling decisions."""

    def __init__(self, feature_dim=24, hidden_dim=128):
        """Initialize network architecture."""
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_dim, 1)  # Logit per candidate
        self.critic = nn.Sequential(...)  # Value network

    def forward(self, candidate_features):
        """
        Forward pass processing candidate actions.

        Args:
            candidate_features: [num_candidates, 24] tensor

        Returns:
            logits: [num_candidates] policy logits
            value: scalar state value
        """
        # Key design: Each candidate processed independently
        # Value is aggregated across all candidates (mean pooling)

    def act(self, candidate_features, deterministic=False):
        """
        Select action and return policy info.

        Args:
            candidate_features: [num_candidates, 24]
            deterministic: bool, if True use argmax else sample

        Returns:
            action: integer [0, num_candidates)
            log_prob: log π(action|state)
            value: estimated state value
            entropy: policy entropy
        """
```

**Key Method Patterns**:

- `forward()`: Always returns (logits, value)
- `act()`: Samples from policy distribution
- `evaluate_action()`: Computes probabilities for existing actions (for training)

#### **Environment (gpu_env/env.py)**

```python
class Environment:
    """Gym-style GPU cluster simulator."""

    def __init__(self, num_servers=4, gpus_per_server=4, ...):
        self.timeline = Timeline()  # Event queue
        self.cluster = GPUCluster()  # State
        self.jobs = []  # All jobs
        self.pending_jobs = []  # Unscheduled
        self.running_jobs = []  # Currently executing
        self.finished_jobs = []  # Complete

    def observe(self):
        """Return current state as dict."""
        return {
            "time": self.wall_time,
            "pending_jobs": list(self.pending_jobs),
            "running_jobs": list(self.running_jobs),
            "finished_jobs": list(self.finished_jobs),
            "cluster": self.cluster,
            "job_lookup": {job.job_id: job for job in self.jobs},
        }

    def step(self, action=None):
        """
        Execute scheduling action and simulate forward.

        Args:
            action: dict[job_id -> decision] or None for baseline

        Returns:
            obs: new observation
            reward: accumulated reward (negative JCT)
            done: episode termination flag
        """
        # 1. Apply action
        # 2. Simulate forward (timeline processing)
        # 3. Calculate reward on job completions
        # 4. Check termination
```

**Key Properties**:

- Event-driven: Only advances to next event
- Deterministic: Same action → same outcome
- Markovian: Next state depends only on current state + action

#### **PPO Update (gpu_rl/ppo.py)**

```python
def ppo_update(
    policy, optimizer, steps,
    clip_ratio=0.2,
    value_coef=0.5,
    entropy_coef=0.01,
    train_epochs=4,
    ...
):
    """
    Perform one PPO update step.

    Implements clipped policy gradient objective with value regularization.
    """
    targets = compute_returns_advantages(steps, ...)

    for epoch in range(train_epochs):
        # Re-evaluate all steps with current policy
        for step in steps:
            log_prob_new, value_new, entropy = policy.evaluate_action(...)

        # PPO clipped loss
        ratio = exp(log_prob_new - log_prob_old)
        clipped_ratio = clamp(ratio, 1-clip, 1+clip)
        policy_loss = -min(ratio * adv, clipped_ratio * adv).mean()

        # Value loss
        value_loss = MSE(value_new, returns)

        # Entropy bonus
        entropy_bonus = -entropy_coef * entropy

        # Combined loss
        total_loss = policy_loss + value_coef * value_loss + entropy_bonus

        # Backprop and update
        optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
        optimizer.step()
```

**Key Algorithm Properties**:

- **Multiple epochs**: Reuses same trajectory 4 times
- **Clipping**: Prevents ratio from exceeding [1-ε, 1+ε]
- **Advantage scaling**: Normalizes advantages per trajectory

### 10.2 Key Algorithms and Computations

#### **Candidate Building Algorithm**

```python
def build_candidates(obs, interference_model):
    """
    Generate all feasible scheduling actions.

    Algorithm:
    1. For each pending job:
       a. If free GPUs available: generate SOLO action
       b. For each running job: if co-scheduling beneficial: generate SHARE action
    2. If no actions: generate WAIT action
    3. Return list of CandidateActions with features

    Time complexity: O(P × R) where P=pending jobs, R=running jobs
    Typical: 30 pending × 10 running = 300 candidates
    """
    candidates = []

    for pending_job in obs["pending_jobs"]:
        # Check solo feasibility
        free_gpus = obs["cluster"].free_gpus
        if len(free_gpus) >= pending_job.num_gpus:
            # Create SOLO action
            candidates.append(
                CandidateAction(
                    kind="solo",
                    job_id=pending_job.job_id,
                    decision=SoloDecision(...),
                    features=_features(obs, pending_job, None, [1,0,0], ...)
                )
            )

        # Check share feasibility
        for running_job in obs["running_jobs"]:
            # Algorithm 2: Determine if co-scheduling is beneficial
            should_share, batch1, batch2, jct = algorithm2(...)
            if should_share and _fits_shared_memory(...):
                candidates.append(
                    CandidateAction(
                        kind="share",
                        job_id=pending_job.job_id,
                        decision=ShareDecision(...),
                        features=_features(obs, pending_job, running_job, [0,1,0], jct)
                    )
                )

    # Fallback: if no candidates, wait
    if not candidates:
        candidates.append(
            CandidateAction(
                kind="wait",
                job_id=None,
                decision=None,
                features=_features(obs, None, None, [0,0,1], 0)
            )
        )

    return candidates
```

**Key Insight**: All candidates generated upfront, then policy ranks them

#### **Generalized Advantage Estimation (GAE)**

```python
def compute_returns_advantages(steps, gamma=0.99, gae_lambda=0.95):
    """
    Compute advantages using GAE formulation.

    Algorithm:
    1. Backward pass: compute λ-returns
    2. Advantage = λ-return - baseline (value function)
    3. Normalize advantages: zero-center, unit-scale

    Mathematical:
    Â_t = δ_t + (γλ) δ_{t+1} + (γλ)^2 δ_{t+2} + ...
    where δ_t = r_t + γV(s_{t+1}) - V(s_t)
    """
    returns = np.zeros(len(steps))
    advantages = np.zeros(len(steps))
    next_value = 0.0
    next_advantage = 0.0

    for t in reversed(range(len(steps))):
        # TD error
        delta = (steps[t].reward + 
                 gamma * next_value * (1 - steps[t].done) - 
                 steps[t].value)

        # GAE recursion
        advantages[t] = delta + gamma * gae_lambda * (1 - steps[t].done) * next_advantage
        returns[t] = advantages[t] + steps[t].value

        next_value = steps[t].value
        next_advantage = advantages[t]

    # Advantage normalization
    if len(advantages) > 1:
        mean_adv = advantages.mean()
        std_adv = advantages.std() + 1e-8
        advantages = (advantages - mean_adv) / std_adv

    return {"returns": returns, "advantages": advantages}
```

**Key Properties**:

- Works backwards through trajectory
- λ = 0.95: trades off variance (λ=1) and bias (λ=0)
- Normalization: ensures advantages are zero-mean, unit-scale

### 10.3 Important Design Decisions

#### **Design Decision 1: Categorical Action Space**

**Choice**: Discrete action space (index of candidate) vs Continuous

**Rationale**:

- Actions are inherently discrete (which candidate to select)
- Candidates already pre-built (feasible set)
- Categorical distribution more natural than continuous
- Simplifies policy gradient computation

**Alternative considered**: Continuous [0, 1] probability for each candidate

- **Rejected because**: Violates feasibility (might select infeasible action)

#### **Design Decision 2: Shared Encoder vs Separate Networks**

**Choice**: Single encoder shared between actor/critic

```python
# Chosen architecture:
encoder = shared layers [24->128->128]
actor_head = Linear(128, 1)  # One logit per candidate
critic_head = Linear(128, 1)  # Single value

# Alternative: Separate encoders
actor_encoder = ...
critic_encoder = ...
```

**Rationale**:

- ✅ Parameter efficiency (fewer parameters)
- ✅ Faster training (less computation)
- ✅ Better generalization (shared representations)
- ✅ Standard practice in actor-critic methods

#### **Design Decision 3: Mean Pooling for Value**

**Choice**: `value = critic(encoded.mean(dim=0))`

**Rationale**:

- Value should represent state quality, independent of action choice
- Mean pooling: aggregates information across all candidates
- Single scalar output: matches single state value concept
- Alternative max/min pooling rejected (too selective)

#### **Design Decision 4: Tanh Activation**

**Choice**: Tanh in encoder, no activation in output

```python
encoder = Sequential(
    Linear(24, 128),
    Tanh(),
    Linear(128, 128),
    Tanh()
)
actor = Linear(128, 1)  # No activation: raw logits
```

**Rationale**:

- Tanh: smooth gradients, output in [-1, 1]
- No output activation: logits passed to Categorical distribution
- ReLU considered: prone to dying ReLU problem
- Linear output: Categorical handles normalization

#### **Design Decision 5: Reward Scaling**

**Choice**: Divide reward by 1000.0 before training

```python
scaled_reward = raw_reward / 1000.0
```

**Rationale**:

- Raw rewards: -250 to -5000 (large magnitude)
- Scaled rewards: -0.25 to -5 (manageable magnitude)
- Value network learns to predict [-2, 0] targets
- Prevents gradient overflow in backprop

**Hyperparameter tuning**:

- Too large (divide by 10000): rewards → 0, no learning signal
- Too small (divide by 100): gradients too large, instability

### 10.4 Potential Bottlenecks and Optimizations

#### **Bottleneck 1: Candidate Building**

**Current Implementation** (gpu_rl/candidate_builder.py:102-172):

```python
for job in pending_jobs:  # O(P)
    for running_job in running_jobs:  # O(R)
        # Check feasibility: O(1)
        # Compute features: O(1)
```

**Complexity**: O(P × R)

- P=10 pending, R=20 running → 200 candidates
- Feature computation: ~1 ms

**Optimization 1: Candidate Pruning**

```python
# Filter jobs by feasibility first
viable_jobs = [j for j in pending if can_schedule(j)]

# Only pair with viable partners
for job in viable_jobs[:5]:  # Top 5 by wait time
    for partner in running_jobs[:5]:  # Top 5 by progress
```

**Speedup**: 4-10x reduction in candidates (minimal quality loss)

#### **Bottleneck 2: Feature Extraction**

**Current Implementation**:

```python
for candidate in candidates:  # O(num_candidates)
    features = _features(obs, job, partner, ...)  # O(1) but many math ops
```

**Optimization**: Vectorize with NumPy

```python
# Current: separate _features() call for each candidate
features_list = [_features(obs, c.job, c.partner, ...) for c in candidates]
features = np.stack(features_list)

# Optimized: batch computation
jobs = np.array([c.job for c in candidates])
partners = np.array([c.partner for c in candidates])

# Vectorized operations
wait_times = (obs["time"] - jobs.arrival_times) / 10000
exec_times = jobs.remaining_solo_times() / 10000
# ... etc

features = np.column_stack([wait_times, exec_times, ...])
```

**Speedup**: 2-3x for large candidate sets

#### **Bottleneck 3: Network Forward Pass**

**Current**:

```python
features_t = torch.as_tensor(features, device=device)  # CPU-GPU transfer
logits, value = policy.forward(features_t)
```

**Optimization 1: Batch Processing**

```python
# Current: one call per decision (50 pending jobs = 50 forward passes)
for job in pending_jobs:
    features = vectorize(job)
    logits = policy(features)

# Optimized: batch all decisions
all_features = []
for job in pending_jobs:
    all_features.append(vectorize(job))
all_features_t = torch.stack(all_features)  # [batch, num_cands, 24]
all_logits = policy.forward_batch(all_features_t)  # [batch, num_cands]
```

**Speedup**: 5-10x via GPU parallelization

**Optimization 2: Candidate Pruning in Network**

```python
# Current: process all 100 candidates through network
# Network bottleneck: 100 candidates × matrix multiplies

# Optimized: rank candidates, keep top K
top_k = 10  # Only process top 10
sorted_candidates = sort_by_heuristic(candidates)
features = vectorize(sorted_candidates[:top_k])
logits = policy(features)
action = argmax(logits)
```

**Speedup**: 10x (fewer candidates through network)

**Quality impact**: 1-2% degradation (candidate pruning can miss optimal actions)

#### **Bottleneck 4: Environment Simulation**

**Current** (gpu_env/env.py:step):

```python
while len(self.timeline) > 0:
    next_time, event = self.timeline.pop()  # O(log T) heap operation
    # Process event
```

**Bottleneck**: Heap operations with large timeline (1000s of events)

**Optimization**: Batch event processing

```python
# Current: process one event at a time, return control to policy
# Problem: many context switches

# Optimized: process multiple events before scheduling decision
def step_batch(self, action, batch_size=10):
    """Process up to batch_size events before returning."""
    events_processed = 0
    while len(self.timeline) > 0 and events_processed < batch_size:
        if event_is_scheduling_point(event):
            return obs, reward, done
        events_processed += 1
```

**Speedup**: 2-5x (fewer policy calls, more simulator work per call)

#### **Summary: Optimization Priority**

| Bottleneck            | Current Time | Optimized | Speedup | Difficulty |
| --------------------- | ------------ | --------- | ------- | ---------- |
| Candidate pruning     | 10%          | 5%        | 2x      | Easy       |
| Feature vectorization | 15%          | 5%        | 3x      | Medium     |
| Network forward pass  | 30%          | 5%        | 6x      | Medium     |
| Event simulation      | 40%          | 35%       | 1.1x    | Hard       |
| **Total**             | **100%**     | **~15%**  | **~7x** | -          |

**Recommended priority**: Network forward pass (biggest bottleneck, easy fix with batching)

---

## Conclusion

This comprehensive guide has detailed every aspect of the GPU Cluster Scheduling RL system:

### Summary of Key Insights

1. **System Architecture**: Event-driven simulator with modular design enabling clear separation between environment, policy, and training

2. **RL Pipeline**: Well-structured MDP with 24-dimensional state space, discrete action space, and negative JCT reward signal

3. **Reward Design**: Minimizing sum of job completion times naturally incentivizes both efficiency and fairness

4. **PPO Selection**: Chosen for stability, simplicity, and strong performance on discrete scheduling problems

5. **Training Stability**: Careful hyperparameter tuning (γ=0.99, λ=0.95, clip=0.2) ensures smooth convergence

6. **Deployment Ready**: Policy can be deployed in real clusters with 1-2ms inference latency per decision

7. **Optimization Opportunities**: 5-10x speedup possible through candidate pruning and network batching

### Next Steps for Production

1. **Evaluation on Real Data**: Test against actual production workloads and cluster configurations
2. **Online Learning**: Implement feedback loop to continuously improve policy from production data
3. **Robustness Testing**: Evaluate against adversarial workloads, hardware failures, etc.
4. **Explainability**: Analyze which features drive policy decisions for validation/debugging
5. **Ensemble Methods**: Combine RL policy with heuristic baselines for safer deployment

The system demonstrates that reinforcement learning can effectively solve complex resource scheduling problems, achieving significant improvements over hand-crafted heuristics while remaining interpretable and deployable.
