# RL-BSBF Architecture & Training — Deep Dive

> Model: `models/gpu_rl/contended_best.pt`  
> Script: `train_contended.py` → `evaluate_load_scaling.py` → `load_sweep.png`

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Simulation Environment](#2-simulation-environment)
3. [Action Space — Candidate Actions](#3-action-space--candidate-actions)
4. [Feature Vector (57-dim)](#4-feature-vector-57-dim)
5. [Policy Network — CandidateActorCritic](#5-policy-network--candidateactorcritic)
6. [Reward Signal](#6-reward-signal)
7. [Rollout Loop](#7-rollout-loop)
8. [PPO Update](#8-ppo-update)
9. [Training Pipeline (BC → PPO)](#9-training-pipeline-bc--ppo)
10. [End-to-End Data Flow Diagram](#10-end-to-end-data-flow-diagram)

---

## 1. Problem Statement

**Goal**: Schedule deep learning training jobs on a shared GPU cluster to minimise average Job Completion Time (JCT = completion_time − arrival_time).

**Cluster**: 4 servers × 4 GPUs = 16 GPUs total.  
**Baseline**: SJF-BSBF — picks the shortest remaining job first; if spatial GPU sharing is provably beneficial (Theorem 1 / Algorithm 2), it co-locates two jobs on the same GPUs using an optimal batch-size pair.

**RL agent** must beat SJF-BSBF. The key discovery was that RL can only win under genuine contention — when a queue builds up and SRPT-style preemption (evicting a long-running job for a short arriving one) is possible. Under low load, SJF-BSBF is near-optimal and there is no headroom.

---

## 2. Simulation Environment

**File**: `gpu_env/env.py` — `class Environment`

The environment is a **discrete-event simulator**. Time does not tick uniformly; it jumps between events.

### Event types

| Event                              | Meaning                                                                           |
| ---------------------------------- | --------------------------------------------------------------------------------- |
| `("arrival", job_id)`              | A job enters the pending queue                                                    |
| `CompletionEvent(job_id, version)` | A job finishes (versioned to discard stale events after preemption/resharing)     |
| `TickEvent`                        | Periodic wakeup (every 180 s in contended training) to let the policy re-evaluate |

### Job execution model

Each `DDLJob` has:

- `num_gpus` — number of GPUs it needs
- `remaining_iters()` — training iterations left
- `t_iter_solo()` — time per iteration when running alone
- `xi_self`, `xi_partner` — slowdown factors when GPU-sharing with another job (from `PaperMeasuredInterference`)

When two jobs share GPUs (`ShareDecision`), both slow down by their respective `xi` factors. The completion time is recomputed immediately.

### Placement decisions

```
SoloDecision   → assign job to N free GPUs
ShareDecision  → co-locate job with a running job on the same GPUs
PreemptDecision → evict a running job back to pending queue
```

### `env.step({})` vs direct placement

- The RL agent applies placements **without calling `env.step()`** — it directly calls `env._start_job()` or `env._preempt_job()`, so wall time does not advance.
- Only when the agent is idle (no action or wait) does it call `env.step({})`, which processes the next event and advances the clock.

---

## 3. Action Space — Candidate Actions

**File**: `gpu_rl/candidate_builder.py` — `build_candidates()`

Rather than a fixed discrete action space, the agent picks from a **dynamically generated candidate list** at each step. This keeps the action space tractable and always feasible.

### Candidate types

```
solo    → launch a pending job on free GPUs
share   → co-locate a pending job with a running job (if Algorithm 2 approves)
preempt → evict a running job to make room for a shorter pending job
wait    → do nothing (fallback; only added if no other candidates exist)
```

### Four ordering views

For `solo` and `share` candidates, the pending queue is sorted four different ways, producing the **same job as up to 4 distinct candidates** (each carrying a different `view_flag`):

| View            | Sort key                                             |
| --------------- | ---------------------------------------------------- |
| `sjf`           | remaining solo time (shortest first) — mirrors SJF   |
| `arrival`       | arrival time (FIFO)                                  |
| `age`           | time-in-queue (oldest first)                         |
| `estimated_jct` | age + remaining time (lowest estimated finish first) |

This gives the policy the option of the same job framed four different ways. The Transformer can learn which framing to act on.

### Preemption gate

A preemption candidate for running job R is only offered when **all three** conditions hold:

```python
r.preempt_count < _MAX_PREEMPTS      # R has not been evicted 2 times already
free + r.num_gpus >= shortest.num_gpus  # evicting R frees enough GPUs
shortest.remaining_time < 0.5 * r.remaining_time  # clear SRPT win
```

The 0.5× threshold means the policy is only ever offered unambiguous SRPT opportunities — it is not asked to learn a difficult preemption threshold from scratch.

### Deduplication

After building all candidates across views, exact duplicates (same job, same decision, same view) are removed.

---

## 4. Feature Vector (57-dim)

**File**: `gpu_rl/candidate_builder.py` — `_features()`  
**Constant**: `gpu_rl/__init__.py` → `FEATURE_DIM = 57`

Every candidate action is encoded as a **57-dimensional float vector**. The layout:

```
[global(6)] [queue(12)] [cluster_shape(6)] [job(11)] [partner(11)]
[action_flags(4)] [view_flags(4)] [theorem_jct(1)] [placement(2)]
= 57
```

### Block breakdown

#### `global` — 6 features

Current cluster-wide state:

| #   | Feature                              | Scale        |
| --- | ------------------------------------ | ------------ |
| 0   | wall_time                            | / 10000      |
| 1   | free GPU fraction                    | / total_gpus |
| 2   | GPUs occupied by exactly 1 job       | / total_gpus |
| 3   | GPUs occupied by 2 jobs (full-share) | / total_gpus |
| 4   | pending jobs fraction                | / total_jobs |
| 5   | running jobs fraction                | / total_jobs |

#### `queue` — 12 features

Statistics over the pending queue:

| #   | Feature                                                                        |
| --- | ------------------------------------------------------------------------------ |
| 0–3 | min/mean/max/std of remaining solo times (scaled /10000)                       |
| 4–7 | min/mean/max/std of queue ages (scaled /10000)                                 |
| 8   | pending fraction of total jobs                                                 |
| 9   | fraction of pending jobs that are immediately runnable (have enough free GPUs) |
| 10  | fraction of pending that are "small" (≤ total_gpus/4)                          |
| 11  | fraction of pending that are "large" (≥ total_gpus/2)                          |

#### `cluster_shape` — 6 features

Per-node GPU utilization:

| #   | Feature                                   |
| --- | ----------------------------------------- |
| 0   | mean per-node utilization                 |
| 1   | max per-node utilization                  |
| 2   | std per-node utilization                  |
| 3   | fraction of nodes that are fully free     |
| 4   | fraction of nodes that are partially free |
| 5   | free GPU count / gpus_per_server          |

#### `job` — 11 features

About the job this candidate would schedule/preempt:

| #   | Feature                                | Scale              |
| --- | -------------------------------------- | ------------------ |
| 0   | time in queue (age)                    | / 10000            |
| 1   | remaining solo time                    | / 10000            |
| 2   | GPU demand                             | / total_gpus       |
| 3   | batch size                             | / 128              |
| 4   | remaining iterations                   | / 5000             |
| 5   | estimated GPU memory                   | / 40 GB            |
| 6   | model category (1=vision, 0=NLP/other) | binary             |
| 7   | iteration time solo                    | / 100              |
| 8   | is currently running                   | binary             |
| 9   | is currently sharing GPUs              | binary             |
| 10  | preempt count                          | / MAX_PREEMPTS (2) |

#### `partner` — 11 features

Same 11 fields for the co-run partner job. All zeros for solo and preempt candidates.

#### `action_flags` — 4 features

One-hot encoding of the candidate type:

```
[solo=1, share=0, wait=0, preempt=0]   for solo
[solo=0, share=1, wait=0, preempt=0]   for share
[solo=0, share=0, wait=1, preempt=0]   for wait
[solo=0, share=0, wait=0, preempt=1]   for preempt
```

#### `view_flags` — 4 features

One-hot encoding of which ordering view generated this candidate:

```
[sjf=1, arrival=0, age=0, estimated_jct=0]   etc.
```

#### `theorem_jct` — 1 feature

- For `share` candidates: the estimated JCT from Algorithm 2 (Theorem 1 optimal batch-size search), scaled /10000.
- For `preempt` candidates: the evicted job's remaining time (encodes how much work gets disrupted).
- For `solo`/`wait`: the job's remaining solo time / 0.

#### `placement` — 2 features

| #   | Feature                                                          |
| --- | ---------------------------------------------------------------- |
| 0   | (free_gpus − job.num_gpus) / total_gpus — slack after placement  |
| 1   | partner.remaining_solo_time / 10000 — how pressed the partner is |

---

## 5. Policy Network — CandidateActorCritic

**File**: `gpu_rl/policy.py`

### Architecture (`architecture="residual"`, the default)

```
Input: [N_cands × 57]
          │
          ▼
   ┌──────────────────┐
   │  LayerNorm(57)   │
   │  Linear(57→128)  │
   │  GELU            │   ← embedding layer
   └──────────────────┘
          │
          ▼
   PositionalEncoding(128)   ← sinusoidal, over candidate index
          │
          ▼
   ┌──────────────────────────────────────────┐
   │  TransformerEncoder                      │
   │    4 layers                              │
   │    4 attention heads                     │
   │    dim_feedforward = 512 (128×4)         │
   │    activation = GELU                     │
   └──────────────────────────────────────────┘
          │
          ▼ encoded: [N_cands × 128]
         / \
        /   \
       ▼     ▼
  ACTOR    CRITIC
```

### Actor head — per-candidate logit

```
encoded[i]  →  LayerNorm(128)  →  Linear(128→64)  →  GELU  →  Linear(64→1)  →  scalar
```

Produces one logit per candidate. A `Categorical` distribution is formed over all candidates and either sampled (training) or argmax'd (evaluation).

### Critic head — global state value

```
mean-pool(encoded)  ──┐
                       ├──→ concat [256]  →  LayerNorm(256)  →  Linear(256→128)
max-pool(encoded)  ───┘                      →  GELU  →  Linear(128→128)  →  GELU
                                              →  Linear(128→1)  →  scalar V(s)
```

Mean + max pooling over the candidate dimension gives the critic a global summary of the entire action set before estimating state value. This matters because the value of "being in this state" depends on what options are available.

### Why a Transformer?

Each candidate's logit is computed after attending to all other candidates. This means the model can learn:

- "If I can preempt a long job AND there's a short job waiting, the preempt logit should be high"
- "If most candidates are waits, the solo candidate for the shortest job should dominate"

A simple MLP operating on each candidate independently cannot capture these comparisons.

### Forward modes

| Method                           | Input                           | Use case                                            |
| -------------------------------- | ------------------------------- | --------------------------------------------------- |
| `forward(feats)`                 | `[N, 57]`                       | Single-step inference (rollout)                     |
| `forward_batch(feats, mask)`     | `[B, L, 57]` padded + bool mask | Batched BC training / PPO update                    |
| `act(feats, deterministic)`      | `[N, 57]`                       | Rollout: returns (action, log_prob, value, entropy) |
| `evaluate_action(feats, action)` | `[N, 57]`, int                  | PPO update: recompute log_prob for old action       |

---

## 6. Reward Signal

**File**: `gpu_rl/rollout.py` — `run_episode()`

### Design principle

The reward is the **exact flow-time cost**: every second a job spends in the system (pending or running) counts against the agent.

```
reward per time advance = -N(t) × Δt / reward_scale
```

Where `N(t)` = number of jobs in system (pending + running) at time `t`, `Δt` = clock advance, `reward_scale = 1000.0`.

**Summing over the whole episode**:

```
total_return = -Σ N(t)·Δt / 1000 = -(total flow time) / 1000
             ≡ -(mean JCT × n_jobs) / 1000
```

So maximising return is exactly the same as minimising mean JCT.

### Reward attribution

Placements (`solo`, `share`, `preempt`) do **not** advance the clock — they are applied directly without calling `env.step()`. So a placement step gets `reward = 0.0` initially.

The flow-time cost is charged to the **most recent wait step** (when the clock actually advances). This means:

- Placement decisions get zero immediate reward but change the system state.
- The value function must learn to predict downstream JCT savings.

```
step 1: solo(job_A)       reward=0     ← placed without advancing clock
step 2: share(job_B)      reward=0     ← placed without advancing clock
step 3: wait (no more)    reward=-N·Δt ← clock advances to next event; cost charged here
step 4: solo(job_C)       reward=0
...
```

### Terminal makespan penalty

At the end of the episode, if the RL agent's makespan exceeds SJF-BSBF's makespan:

```
penalty = 0.5 × max(0, RL_makespan − SJF_makespan) / 1000
```

This prevents the policy from winning JCT by starving long jobs (which reduces mean JCT but inflates makespan). The coefficient `makespan_lam=0.5` was chosen empirically.

---

## 7. Rollout Loop

**File**: `gpu_rl/rollout.py` — `run_episode()`

```
obs = env.observe()
steps = []

while not done:
    cands = build_candidates(obs, env.interference_model)
    feats = candidate_feature_matrix(cands)           # [N_cands × 57]
    feats_t = torch.tensor(feats)

    action, log_prob, value = policy.act(feats_t)
    cand = cands[action]

    ┌─ if cand.kind == "preempt":
    │     env._preempt_job(running_job)
    │     obs = env.observe()
    │     steps.append(reward=0)
    │     continue  ← NO clock advance; try more placements immediately
    │
    ├─ if cand.kind in ("solo", "share"):
    │     env.pending_jobs.remove(job)
    │     env._start_job(job, cand.decision)
    │     obs = env.observe()
    │     steps.append(reward=0)
    │     continue  ← NO clock advance; try more placements immediately
    │
    └─ else (wait / failed):
          n_in = len(pending) + len(running)
          t0 = env.wall_time
          obs, _, done = env.step({})      ← clock advances to next event
          dt = env.wall_time - t0
          steps.append(reward = -(n_in × dt) / 1000)
```

The `continue` path is critical: after placing a job, the agent immediately loops back and tries to place more at the **same wall-clock time**. This is how it can batch-schedule multiple jobs in the same "decision window" (e.g., at a burst arrival or when many GPUs free simultaneously).

---

## 8. PPO Update

**File**: `train_contended.py` — `ppo_update_batched()`  
**Supporting**: `gpu_rl/ppo.py` — `compute_returns_advantages()`

### Advantage estimation — GAE-λ

```python
for t in reversed(range(T)):
    mask = 0 if done[t] else 1
    δ_t = r_t + γ · V(s_{t+1}) · mask − V(s_t)       # TD error
    A_t = δ_t + γ · λ · mask · A_{t+1}                # GAE
    R_t = A_t + V(s_t)                                 # return
```

Parameters: `γ=0.99`, `λ=0.95`.  
Advantages are normalized: `A ← (A − mean(A)) / (std(A) + 1e-8)`.

### PPO loss

```
ratio_t = exp(log_π(a_t|s_t) − log_π_old(a_t|s_t))

L_policy = -mean[ min(ratio_t · A_t,  clip(ratio_t, 1-ε, 1+ε) · A_t) ]
L_value  = MSE(V(s_t), R_t)
L_entropy = -mean[ H(π(·|s_t)) ]

L_total = L_policy + 0.25 · L_value − 0.01 · L_entropy
```

Hyperparameters:

- `clip_ratio ε = 0.2`
- `value_coef = 0.25`
- `entropy_coef = 0.01` (lower than default 0.05 — policy is already warm-started from BC)
- `train_epochs = 4` per batch
- `minibatch = 128` steps
- `max_grad_norm = 0.5` (gradient clipping)

### Batched forward pass

The PPO update uses `forward_batch(feats, mask)` which pads a minibatch of variable-length candidate sets to the same length and runs a **single Transformer forward pass** over all of them simultaneously. This is ~10× faster than the per-step loop in the original `ppo.py`.

---

## 9. Training Pipeline (BC → PPO)

**File**: `train_contended.py`

### Workload

- **Source**: Philly trace (`philly_trace.csv`) — real Microsoft cluster jobs
- **Jobs**: 80 jobs sampled per episode
- **Contention**: arrival times multiplied by a `compression` factor
  - `compression=0.15` → arrivals 6.7× denser than real → heavy contention
  - `compression=0.3` → 3.3× denser
  - `compression=0.4` → 2.5× denser

### Phase 1 — Behavior Cloning (warm start)

**Why**: The candidate set is large and the Transformer starts random. Without warm-starting, PPO explores blindly and the entropy bonus destabilises early training.

**Oracle — `srpt_choice()`**: A deterministic rule that mimics SRPT with preemption:

```
Priority order:
  1. solo   (shortest remaining time among all solo candidates)
  2. preempt (any SRPT-gated preemption — always beneficial by gate definition)
  3. share
  4. wait
```

**Dataset collection**: Run the oracle on 8 train seeds × 4 compressions → record `(feature_matrix, chosen_index)` at every decision point. Typically ~60,000–100,000 samples.

**BC training**:

```
for epoch in 8:
    for minibatch in dataset:
        logits, _ = policy.forward_batch(feats_padded, mask)
        loss = CrossEntropy(logits, oracle_action)
        loss.backward()
```

After BC the policy accuracy on the oracle is ~85–90% and already beats SJF-BSBF.

### Phase 2 — PPO Refinement

**Why**: BC clones the oracle but cannot exceed it. The oracle uses a hand-coded heuristic; PPO can discover that sometimes sharing is better than the oracle's preemption choice, or that waiting is better than a marginal share.

**15 iterations, 8 episodes each**:

```
for iter in 1..15:
    batch_steps = []
    for _ in 8 episodes:
        k   = random.choice(compressions)     # curriculum over contention levels
        env = make_env(contended_jobs(80, seed, k))
        steps, _, _ = run_episode(policy, env, deterministic=False, ...)
        batch_steps += steps

    m = ppo_update_batched(policy, optimizer, batch_steps, ...)

    res = evaluate(policy, eval_seeds, [0.15, 0.3], ...)
    if res["mean_djct"] > best:
        save("contended_best.pt")
```

**Best checkpoint**: PPO iteration 8.  
`mean_djct = +20.1%` over SJF-BSBF, `worst_djct = +7.7%`, `mean_dms = +1.2%`.

---

## 10. End-to-End Data Flow Diagram

```
 philly_trace.csv
       │
       │ load_philly_trace(num_jobs=80, seed=s)
       │ × compression factor (0.15–0.4)
       ▼
 contended workload (List[DDLJob])
       │
       │ make_env()
       ▼
 Environment (discrete-event sim)
 ┌─────────────────────────────────────────────────────────┐
 │  timeline: arrival / CompletionEvent / TickEvent        │
 │  cluster:  4 servers × 4 GPUs                          │
 │  pending_jobs / running_jobs / finished_jobs            │
 └─────────────────────────────────────────────────────────┘
       │  obs = env.observe()
       ▼
 build_candidates(obs)
 ┌───────────────────────────────────────────────┐
 │  for each view in [sjf, arrival, age, est_jct]│
 │    for each pending job:                       │
 │      → SoloDecision (if free GPUs)            │
 │      → ShareDecision (if Algorithm2 approves) │
 │  + PreemptDecision (SRPT-gated, view-free)    │
 └───────────────────────────────────────────────┘
       │  List[CandidateAction] (each with 57-dim features)
       ▼
 candidate_feature_matrix()  →  [N_cands × 57]
       │
       ▼
 CandidateActorCritic.act(feats)
 ┌───────────────────────────────────────────────────────┐
 │  LayerNorm + Linear(57→128) + GELU                    │
 │  PositionalEncoding                                   │
 │  TransformerEncoder (4 layers, 4 heads, ff=512)       │
 │       │                                               │
 │   encoded [N_cands × 128]                             │
 │      / \                                              │
 │  actor   critic                                       │
 │  [N,1]   mean+max → [256] → [1]                      │
 │  logits  V(s)                                         │
 │      │                                                │
 │  Categorical(logits) → sample action idx              │
 └───────────────────────────────────────────────────────┘
       │  (action_idx, log_prob, value)
       ▼
 cand = candidates[action_idx]
       │
       ├─ solo/share/preempt → apply directly, NO clock advance
       │    env._start_job() / env._preempt_job()
       │    reward = 0
       │    loop back immediately (more placements possible)
       │
       └─ wait → env.step({}) → clock advances to next event
            reward = -N(t) × Δt / 1000
            (terminal: - 0.5 × max(0, RL_ms - SJF_ms) / 1000)
       │
       ▼
 RolloutStep(features, action, log_prob, value, reward, done)
       │  (accumulated over episode)
       ▼
 compute_returns_advantages(steps, γ=0.99, λ=0.95)
 → GAE advantages + discounted returns
       │
       ▼
 ppo_update_batched(policy, optimizer, steps)
 ┌──────────────────────────────────────────────────────┐
 │  for 4 epochs:                                       │
 │    for minibatch of 128:                             │
 │      forward_batch(feats_padded, mask)               │
 │      ratio = exp(new_logp - old_logp)                │
 │      L = clipped_policy + 0.25·value - 0.01·entropy │
 │      backward + clip_grad(0.5) + Adam step          │
 └──────────────────────────────────────────────────────┘
       │
       ▼
 evaluate(policy, eval_seeds, compressions=[0.15, 0.3])
 → mean_djct vs SJF-BSBF  (save if best)
       │
       ▼
 contended_best.pt  (PPO iter 8: mean_djct=+20.1%, worst=+7.7%)
       │
       ▼
 evaluate_load_scaling.py
   load_multipliers = [1.5, 1.2, 1.0, 0.8, 0.6, 0.4, 0.3]
   for k: run Tiresias / SJF-BSBF / RL-BSBF
       │
       ▼
 load_sweep.png
```

---

## Key Design Decisions

| Decision                                           | Rationale                                                                                           |
| -------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Candidate-based action space                       | Keeps all actions feasible by construction; no need to learn constraint satisfaction                |
| 4 ordering views                                   | Lets the policy choose its own "sorting criterion" rather than hard-coding SJF                      |
| Transformer over candidates                        | Models cross-candidate comparisons (is this candidate better *relative to the others*?)             |
| Mean + max critic pooling                          | Value depends on the best and average options available — both matter                               |
| Preemption gate (0.5×)                             | Reduces the oracle-imitation task; policy only decides *whether* to preempt, not *when*             |
| BC warm-start                                      | Puts the policy near the SRPT heuristic before PPO; entropy stays meaningful                        |
| Flow-time reward                                   | Aligns exactly with mean JCT; no proxy or shaping needed                                            |
| Makespan terminal penalty                          | Prevents the degenerate "win JCT by starving large jobs" strategy                                   |
| Contended workload (80 jobs, 0.15–0.4 compression) | The *only* regime where RL has headroom; low-load workloads are already near-optimal under SJF-BSBF |
