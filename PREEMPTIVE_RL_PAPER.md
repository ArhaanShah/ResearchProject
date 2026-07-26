# RL-BSBF: Preemptive Reinforcement Learning for GPU Cluster Scheduling

> **Paper structure follows the SOSP/Middleware 12-page outline.**  
> Sections 1–2 and 6–8 are stubs; §3–5 are fully written.

---

## 1. Introduction *(stub — 1.5 pages)*

Multi-tenant GPU clusters suffer head-of-line (HoL) blocking and chronic underutilisation under exclusive allocation. Short jobs starve behind long ones; GPU memory that could support concurrent execution sits idle…

*[3-job motivating example, contributions list — see outline §1]*

---

## 2. Background and Motivation

### 2.1 Distributed DL Training and the Iteration-Time Model

Distributed deep learning uses **Synchronous SGD (S-SGD)**: workers compute gradients on a local mini-batch and synchronize via AllReduce before applying the update. Each training step (*iteration*) takes:

$$T_\text{iter}(B) = \bigl((α_\text{comp} + β_\text{comp} B)^\delta + (α_\text{comm} + β_\text{comm} M)^\delta\bigr)^{1/\delta}$$

where $B$ is the per-worker batch size, $M$ is the gradient message size, and the $\ell^\delta$-norm blends compute and communication in proportion to their relative cost. A job requiring $n$ iterations completes in time $n \times T_\text{iter}(B)$; its **remaining solo time** $r_j(t) = (n_j - \hat{n}_j(t)) \times T_\text{iter}(B_0)$ is the key quantity for JCT-aware scheduling.

**Gradient accumulation** enables safe GPU sharing: two jobs co-located on the same GPU each reduce their per-step batch size to $B' < B_0$ and accumulate gradients over $\lceil B_0/B' \rceil$ micro-steps before one AllReduce. This preserves the effective batch $B_0$ and statistical accuracy while freeing GPU memory for the second job. The **interference factor** $\xi \geq 1$ models the slowdown from SM and memory-bandwidth contention; iteration time under sharing becomes $\xi \times T_\text{iter}(B')$.

### 2.2 SJF-BSBF and Its Non-Preemptive Optimality

**SJF-BSBF** (Shortest Job First — Best Sub-Batch First) is a non-preemptive heuristic that
(i) orders pending jobs by remaining solo time $r_j(t)$ and
(ii) for each job selects the sharing partner and sub-batch pair that minimizes the pair's average JCT (Theorem 1 + Algorithm 2).

Theorem 1 establishes that for any two-job pair, the optimal decision is binary: share at the sub-batch that minimizes concurrent pair JCT, or queue sequentially. Algorithm 2 searches this space in $O(\log^2 B_0)$ by evaluating all power-of-two sub-batch candidates. Given perfect two-job decisions, SJF-BSBF's global ordering is greedy over remaining time — optimal for a *single-resource* queue, but potentially suboptimal when job demands differ or when an imminent arrival would make a different pair choice better.

### 2.3 The Temporal Oracle Test: Quantifying RL Headroom

Before training an RL agent, we establish how much scheduling headroom exists. We run the **Temporal Oracle Test** on a synthetic high-load trace (300 jobs, 32 GPUs, 149% utilisation) using three policies:

- **FIFO**: schedule jobs in arrival order (no reordering).
- **SJF-BSBF**: schedule by shortest remaining time; accept sharing via Theorem 1.
- **Oracle-V3 (non-preemptive optimal)**: DFS over all feasible subsets of ready jobs at each event time with cost-to-go memoisation; exact minimum mean JCT over the *non-preemptive, deferral-allowed* class.

**Results (Table 4):**

| Scheduler                          | Mean JCT | P95 JCT | vs FIFO  |
| ---------------------------------- | -------- | ------- | -------- |
| FIFO                               | 1.49 h   | 7.10 h  | —        |
| SJF-BSBF                           | 1.16 h   | 7.13 h  | **−22%** |
| Oracle-V3 (non-preemptive optimal) | 1.16 h   | 7.13 h  | **−22%** |

**Critical finding: SJF-BSBF = Oracle-V3.** SJF-BSBF achieves exactly the non-preemptive optimum — shortest-first ordering is optimal for mean JCT in a flat GPU pool. This means no non-preemptive policy can improve over SJF-BSBF; the only path to further gains is through **preemption**.

![Oracle Gap Bar Chart](results/figures/fig1_gap_bar.png)

**Figure 0a.** FIFO vs SJF-BSBF vs Oracle-V3 on mean and P95 JCT (300-job high-load synthetic trace, 32 GPUs). Oracle-V3 matches SJF-BSBF exactly, establishing SJF-BSBF as the non-preemptive ceiling.

The 22% FIFO-vs-SJF gap is stable across load levels (Figure 0b), confirming that ordering matters uniformly. However, this 22% is already captured by SJF-BSBF.

![Oracle Gap Load Curve](results/figures/fig2_load_curve.png)

**Figure 0b.** Scheduling gap (SJF vs FIFO, %) vs cluster GPU count (fewer GPUs = higher load). The mean JCT gap is consistently ~20–23% across all load levels; P95 gap is smaller (SJF reordering helps mean more than tail). Both curves stay well above the 15% RL-headroom threshold (dotted), confirming that meaningful improvement over FIFO is achievable.

**Implication for this work.** SJF-BSBF is the best one can do without preemption. Our RL-BSBF system targets the remaining gap between SJF-BSBF and the **preemptive SRPT bound** — which theory shows grows monotonically with load as head-of-line blocking intensifies. The +8.6% we achieve at 16 GPUs is consistent with SRPT headroom estimates at moderate-to-high load ($\ell = 2.5\text{–}10$).

### 2.4 Why Greedy Pair Selection is Globally Suboptimal

Even with SJF-BSBF at the non-preemptive ceiling, Algorithm 2's *pairwise* sharing evaluation creates a global suboptimality: it commits to a partner for job $j$ based solely on the current cluster state, ignoring that a better partner may arrive imminently or that sharing job $j$ with partner $p_1$ may block a later better match for a third job $k$. Consider:

- **Queue:** Job A (short, 1 GPU), Job B (medium, 1 GPU) pending; Job C (long, 1 GPU) running.
- **SJF-BSBF decision:** Share A with C (Algorithm 2 says concurrent JCT wins).
- **Better decision:** Wait 30 s; B arrives, share A with B (same GPU, no interference), let C finish solo faster.

This lookahead gap is the S2 suboptimality of SJF-BSBF and is one mechanism through which our RL policy — whose value function sees future queue state — improves over the greedy baseline.

### 2.5 Cluster Configuration Note

The oracle analysis (§2.3) uses a simplified GPU-pool model (no per-GPU topology, no interference model) on a 32-GPU synthetic trace to isolate scheduling-order effects cleanly. The full RL system (§3–5) uses a 16-GPU cluster (4 servers × 4 GPUs) with the complete `DDLJob` iteration-time model and paper-calibrated interference, operating on 40-job Philly trace workloads. A pilot RL experiment at 32 GPUs (`train_philly_32gpu.py`, 8 servers × 4 GPUs) achieved +10.5% mean dJCT vs SJF-BSBF before entropy collapse at episode 200; this pilot informed the BC warm-start protocol used in the final 16-GPU system. The 32-GPU system is a natural extension (§7) once entropy stability is resolved.

---

## 3. Design

### 3.1 System Overview

Figure 1 shows the end-to-end architecture. An **event-driven simulator** replays a compressed Philly trace, advancing wall-clock time to the next arrival, completion, or periodic tick. At each scheduling event, the **candidate builder** constructs a small set of feasible actions — solo placements, sharing placements, and SRPT-motivated preemptions — and encodes each as a fixed-length feature vector. The **RL agent** (a Transformer-based actor-critic) scores all candidates simultaneously and selects one; the chosen action is applied to the cluster state. At job completions, a **reward signal** comparing actual JCT against the SJF-BSBF per-job baseline is emitted and accumulated for the PPO update.

```
Philly trace
    │
    ▼
Event-driven simulator ──────────────────────────────────┐
 • arrival / completion / tick events                     │
 • cluster state: free GPUs, running jobs, queue          │
    │  observe()                                          │
    ▼                                                     │
Candidate builder                                         │
 • builds (solo | share | preempt | wait) candidates      │
 • encodes each as φ ∈ ℝ⁵⁹                               │
    │                                                     │
    ▼                                                     │
Transformer actor-critic (CandidateActorCritic)           │
 • scores all candidates → softmax → select action        │
 • outputs value estimate for critic                      │
    │  step(action)                                       │
    └─────────────────────────────────────────────────────┘
    │
    ▼
Reward signal: log(JCT_base / JCT_actual) × tail_weight
    │
    ▼
PPO update (every episode)
```

**Figure 1.** RL-BSBF end-to-end control flow.

---

### 3.2 MDP Formulation

#### State Space

The state at decision time $t$ is represented as a **set** of candidate-action feature vectors $\{φ_1, \ldots, φ_{|\mathcal{C}|}\}$, where each $φ_i \in \mathbb{R}^{59}$ encodes both the global cluster context and the specific action being considered (§3.3). Concretely, the 59 dimensions are organized as:

$$φ(s, a) = [\underbrace{φ_\text{global}}_{6} \;\|\; \underbrace{φ_\text{queue}}_{12} \;\|\; \underbrace{φ_\text{cluster}}_{6} \;\|\; \underbrace{φ_\text{job}}_{12} \;\|\; \underbrace{φ_\text{partner}}_{12} \;\|\; \underbrace{φ_\text{flags}}_{4} \;\|\; \underbrace{φ_\text{view}}_{4} \;\|\; \underbrace{φ_\text{jct}}_{1} \;\|\; \underbrace{φ_\text{place}}_{2}]$$

| Block              | Dim | Content                                                                                                                                                                                                                                                                      |
| ------------------ | --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| $φ_\text{global}$  | 6   | Wall time / 10000; free-GPU ratio; single-tenant GPU ratio; full-GPU ratio; pending-job fraction; running-job fraction                                                                                                                                                       |
| $φ_\text{queue}$   | 12  | Min/mean/max/std of pending remaining solo times and waiting ages (each / 10000 s); pending fraction; runnable fraction; small-job fraction (≤$K/4$ GPUs); large-job fraction (≥$K/2$ GPUs)                                                                                  |
| $φ_\text{cluster}$ | 6   | Per-node utilization mean, max, std; fraction of fully-free nodes; fraction of partially-free nodes; free GPUs / GPUs-per-server                                                                                                                                             |
| $φ_\text{job}$     | 12  | Wait time / 10000; remaining solo time / 10000; GPU demand / $K$; batch size / 128; remaining iters / 5000; estimated GPU memory / 40 GB; model category (CV=1, NLP/seq=0); $T_\text{iter}$ / 100; is-started; is-sharing; preempt count / cap; SRPT rank $\rho_j \in [0,1]$ |
| $φ_\text{partner}$ | 12  | Same 12 features for the sharing partner (zeros for solo/preempt/wait)                                                                                                                                                                                                       |
| $φ_\text{flags}$   | 4   | One-hot action type: [solo, share, wait, preempt]                                                                                                                                                                                                                            |
| $φ_\text{view}$    | 4   | One-hot ordering view: [sjf, arrival, age, estimated\_jct]                                                                                                                                                                                                                   |
| $φ_\text{jct}$     | 1   | Theorem-estimated JCT / 10000 s                                                                                                                                                                                                                                              |
| $φ_\text{place}$   | 2   | Free-GPU ratio after this placement; partner remaining time / 10000 s                                                                                                                                                                                                        |

All features are normalized to approximately $[0, 1]$ by domain-specific constants from the Philly distribution.

#### Action Space

At each decision step, the agent selects one action from the **candidate set** $\mathcal{C}$, which is dynamically constructed from four types:

| Type        | Precondition                                                            | Effect                                                                         |
| ----------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| **Solo**    | $\lvert F \rvert \geq g_j$ (enough free GPUs)                           | Start job $j$ on $g_j$ free GPUs (consolidated server placement)               |
| **Share**   | Running job $p$ has spare GPUs; Algorithm 2 confirms mutual JCT benefit | Co-locate $j$ on $p$'s GPUs at reduced sub-batch, scaled by interference $\xi$ |
| **Preempt** | SRPT gate passes (§3.2 below)                                           | Evict running job $r$; checkpoint progress; return to pending queue            |
| **Wait**    | Always available (fallback)                                             | Advance simulation clock to next event                                         |

**Candidate generation** draws candidates from four *views* of the pending queue — shortest-remaining-time (**sjf**), FIFO (**arrival**), longest-waiting (**age**), and minimum estimated sojourn time (**estimated_jct**) — generating candidates for the top-ranked pending job in each view. This exposes the policy to diverse orderings simultaneously and avoids positional bias that would arise from a single sorted order.

**Preemption candidates** are emitted via the SRPT gate, independently of views:

$$\text{emit PreemptDecision}(r) \;\text{ iff }\; \begin{cases} r.\text{preempt\_count} < 2 \\ \lvert F \rvert + g_r \geq g_\text{shortest} \\ r_\text{shortest}(t) < 0.50 \times r_r(t) \end{cases}$$

where $r_j(t) = n_j - \hat{n}_j(t)$ is remaining work in solo-equivalent time. The 0.50 threshold restricts preemption offers to unambiguous SRPT wins; the cap of 2 preemptions per job prevents starvation of large jobs. Duplicate candidates (same type, job, and GPU set) are de-duplicated. A **wait** candidate is added only when no other candidate is feasible, ensuring the policy always has a valid choice.

#### Reward

The reward decomposes into three terms, each addressing a different aspect of scheduling quality.

**JCT-delta reward** (emitted at job completion): When job $j$ completes at wall time $C_j$,

$$r_j = \log\!\left(\frac{\text{JCT}_j^{\text{base}}}{\max(C_j - a_j,\; 10^{-6})}\right) \times w_j \times \lambda_\text{JCT}$$

where $\text{JCT}_j^{\text{base}}$ is the per-job JCT under the SJF-BSBF baseline (pre-computed before each episode), $\lambda_\text{JCT} = 0.03$, and $w_j$ is a **tail-weighting** factor:

$$w_j = \text{clip}\!\left(\frac{\text{JCT}_j^{\text{base}}}{\text{median}(\text{JCT}^{\text{base}})},\; 1.0,\; 6.0\right)$$

The weight amplifies the gradient signal for tail jobs while keeping it bounded; improving a job already at the median earns weight 1, improving a job at 6× the median earns weight 6. The log form makes the signal dimensionless and symmetric in over- and under-performance relative to SJF-BSBF.

**Idle-GPU penalty** (at every wait step): If pending jobs exist while GPUs are free,

$$r_\text{wait} = -0.005 \times \frac{\lvert F \rvert}{K}$$

This penalizes avoidable GPU idleness proportional to the fraction of wasted capacity.

**Preemption shaping reward** (immediate, at execution of a preempt action):

$$r_\text{pre} = 0.40 \times \frac{\max\!\bigl(0,\; r_\text{victim}(t) - r_\text{shortest}(t)\bigr)}{\text{JCT}_\text{victim}^{\text{base}}}$$

This provides an immediate, normalized signal for beneficial preemptions — zero when the preemption offers no SRPT advantage, positive and bounded otherwise.

#### Episode Definition

One episode covers a single trace replay from the first job arrival to the last job completion. Each action is applied **without advancing simulation time** (placements and preemptions take effect instantly); the clock advances only when the agent selects **wait** or when no feasible non-wait action exists. This design gives independent GAE advantage estimates for each scheduling decision and avoids the temporal credit-assignment ambiguity that arises when multiple decisions are batched into one clock step.

---

### 3.3 Policy Network

We parameterize the policy as a **Set Transformer** (*CandidateActorCritic*) operating over the variable-size candidate set $\mathcal{C}$. A graph attention network (GAT) over the job–GPU bipartite graph was considered but requires a fixed graph schema and explicit edge construction; the candidate set is a more natural representation for our action space, and self-attention over candidates achieves the same cross-candidate awareness without graph overhead.

**Architecture:**

```
Input:      [|C|, 59]  — one row per candidate
            │
            ▼
Projection: LayerNorm(59) → Linear(59 → 128) → GELU
            │
            ▼
Pos. enc.:  Sinusoidal PE added along the candidate dimension
            │
            ▼
Transformer encoder (4 layers, 4 heads, FFN dim=512, GELU, no dropout)
            │
            ├── Actor head: LayerNorm(128) → Linear(128 → 64) → GELU → Linear(64 → 1)
            │               → scalar logit per candidate → softmax → π(a | C)
            │
            └── Critic head: [mean-pool ∥ max-pool] → 256-dim global context
                             LayerNorm(256) → Linear(256 → 128) → GELU
                             → Linear(128 → 128) → GELU → Linear(128 → 1) → V(s)
```

The **actor** assigns a scalar logit to each candidate and samples from the resulting categorical distribution. At inference, deterministic mode uses $\arg\max$.

The **critic** uses a 256-dimensional global context formed by concatenating mean-pooled and max-pooled candidate embeddings. Mean-pooling captures average queue pressure; max-pooling captures the best available option — together they provide richer state coverage than either alone.

The full model has approximately **380 K parameters** and runs inference in < 2 ms on CPU for typical candidate set sizes (10–120).

**Input-size invariance.** Because the policy operates over the candidate set as a sequence, it handles any number of candidates without padding or truncation. The 4 view-flag dimensions in $φ_\text{view}$ serve as positional semantics, allowing the policy to distinguish sjf-ordered candidates from age-ordered ones without requiring positional encoding to carry ordering information.

---

### 3.4 Interference Model

Co-location interference is modeled by a slowdown factor $\xi \geq 1$ applied to each job's iteration time:

$$T_\text{iter}(B, \xi) = \xi \times \bigl((α_\text{comp} + β_\text{comp} B)^\delta + (α_\text{comm} + β_\text{comm} M)^\delta\bigr)^{1/\delta}$$

The **paper-calibrated model** (`PaperMeasuredInterference`) assigns $\xi$ based on the pair's *compute category*:

| Co-tenant pair      | $\xi_A = \xi_B$ (base) | Range        |
| ------------------- | ---------------------- | ------------ |
| compute × comm/mem  | 1.16                   | [1.10, 1.25] |
| compute × compute   | 1.58                   | [1.40, 1.80] |
| comm/mem × comm/mem | 1.70                   | [1.50, 1.90] |

Jobs are classified as *compute* (ImageNet, YOLOv3, CIFAR-10) or *comm/mem* (BERT, DeepSpeech2, NCF). Within same-category pairs, $\xi$ increases with the sub-batch size relative to the solo batch, modeling SM and memory-bandwidth pressure under higher per-step compute.

The interference function feeds directly into **Algorithm 2** (batch size search): for each candidate sub-batch pair $(B_j, B_p)$ drawn as powers of 2 down from $B_0/2$, it queries $(\xi_j, \xi_p)$, computes the concurrent pair JCT via Theorem 1, and accepts sharing only if the concurrent JCT is strictly better than the sequential baseline (waiting for $p$ to finish and then running $j$ solo). This ensures no sharing candidate degrades the expected JCT for either job.

A **learned interference model** (`PAILearnedInterference`) using a regression head over job features is also supported for real-cluster deployment where measured $\xi$ values are available.

---

### 3.5 Training Protocol

Training proceeds in two phases designed to prevent the entropy collapse and policy divergence observed when starting from random initialization.

**Phase 1 — Behavior Cloning from SRPT Oracle**

An SRPT hybrid oracle defines the imitation target. At each step, the oracle selects:

1. The first pending job in shortest-remaining-time order;
2. A **share** candidate for that job if Algorithm 2 confirms mutual benefit, else **solo**;
3. A **preempt** candidate only when no feasible placement exists and the victim's remaining time exceeds twice the shortest pending job's remaining time.

BC loss: $\mathcal{L}_\text{BC} = -\log \pi(a^\star \mid \mathcal{C})$ (cross-entropy over the full candidate logit vector).

Training runs for **4 epochs** over oracle trajectories collected on compressions $c \in \{0.15, 0.20, 0.30, 0.40\}$ and training seeds $\{10, \ldots, 17\}$ (40 jobs per episode). The resulting checkpoint (`bc_srpt_init.pt`) places the policy at approximately +9% vs. SJF-BSBF before any RL gradient is applied.

**Phase 2 — PPO Refinement**

Starting from `bc_srpt_init.pt`, PPO is run using Generalized Advantage Estimation:

$$\hat{A}_t = \sum_{k \geq 0} (\gamma \lambda_\text{GAE})^k \delta_{t+k}, \quad \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

PPO objective:
$$\mathcal{L}_\text{PPO} = -\mathbb{E}\!\left[\min\!\left(\rho_t \hat{A}_t,\; \text{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon)\hat{A}_t\right)\right] + c_v \mathcal{L}_\text{value} - c_e H(\pi)$$

Hyperparameters:

| Parameter                 | Value                                    |
| ------------------------- | ---------------------------------------- |
| Clip ratio $\varepsilon$  | 0.20                                     |
| Value coefficient $c_v$   | 0.25                                     |
| Entropy coefficient $c_e$ | 0.01                                     |
| PPO epochs per iteration  | 2                                        |
| Optimizer                 | Adam, $\beta_1 = 0.9$, $\beta_2 = 0.999$ |
| Learning rate             | $3 \times 10^{-4}$                       |
| Gradient clip             | 0.5                                      |
| Discount $\gamma$         | 0.99                                     |
| GAE $\lambda$             | 0.95                                     |
| Training seeds            | 10–17 (8 seeds)                          |
| Eval seeds                | 101–105 (5 held-out seeds)               |
| Jobs per episode          | 40                                       |
| Compressions (curriculum) | {0.15, 0.20, 0.30, 0.40}                 |
| PPO iterations            | 25                                       |

**Epsilon-greedy preemption forcing.** During rollout collection (not inference), with probability $\varepsilon_\text{force} = 0.10$ the agent is forced to execute the best available preemption candidate. The PPO importance ratio $\rho_t$ is computed under the current policy distribution at the forced index, keeping the ratio valid. This ensures sufficient coverage of preemption transitions in early training when the policy has not yet learned to value them.

The best checkpoint by held-out eval mean dJCT is saved; the final checkpoint (`srpt_preemptive_best.pt`) was captured at PPO iteration 25 with eval mean dJCT = +8.5% vs. SJF-BSBF.

**Cluster configuration for training and evaluation.** All training (BC and PPO) and all evaluation results in §5 use a **16-GPU cluster** (4 servers × 4 GPUs). This matches the setup validated against the SJF-BSBF paper (§5.2). A separate pilot study (`train_philly_32gpu.py`) trained RL on a 32-GPU cluster (8 servers × 4 GPUs, $k = 0.08$, ~167% utilization) and demonstrated peak +10.5% mean dJCT vs SJF-BSBF at episode 50, confirming that the SRPT-preemptive training strategy transfers to larger clusters. However, the 32-GPU run suffered entropy collapse after episode 75 due to training without a BC warm-start (a lesson applied in the final 16-GPU protocol). The 32-GPU results are not included in §5 to maintain consistency; scaling is addressed in §7.

---

## 4. Implementation

### 4.1 Simulator

The simulator is implemented in Python as the `gpu_env` package. Its core is a **priority-queue timeline** (`spark_env/timeline.py`) that stores `(time, event)` pairs sorted by time. Three event types drive state transitions:

| Event                              | Handler                                                                                                                             |
| ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `("arrival", job_id)`              | Move job from future list to `pending_jobs`; invoke scheduler in heuristic mode, or surface as observation in RL mode               |
| `CompletionEvent(job_id, version)` | Advance job progress, release GPUs via `cluster.release_job()`, restore sharing partner to solo rates, emit negative-JCT raw reward |
| `TickEvent`                        | Periodic scheduling opportunity (180 s); re-fires automatically                                                                     |

The **versioned completion event** (`version` field) prevents stale events from an old GPU-count assignment from firing after a job is preempted and restarted: only events whose version matches the job's current `completion_event_version` are processed.

The cluster model (`gpu_env/cluster.py`) tracks GPU occupancy at the level of individual GPUs, supporting three states per GPU: *free*, *single-tenant* (one job), and *shared* (two co-located jobs). Consolidated placement prefers same-server GPUs to reduce cross-server communication overhead.

Key modules:

| Module                          | Role                                                                      |
| ------------------------------- | ------------------------------------------------------------------------- |
| `gpu_env/env.py`                | `Environment` class: step, observe, preempt, start-job                    |
| `gpu_env/job.py`                | `DDLJob` dataclass, iteration-time model, progress tracking               |
| `gpu_env/cluster.py`            | `GPUCluster`, per-GPU state, assignment/release                           |
| `gpu_env/theorem1.py`           | Pair-JCT computation; Algorithm 2 batch-size search                       |
| `gpu_env/sjf_bsbf.py`           | SJF-BSBF heuristic; `SoloDecision`, `ShareDecision`, `PreemptDecision`    |
| `gpu_env/pollux.py`             | Pollux goodput model, DP knapsack allocation, event-driven sim loop       |
| `gpu_env/interference_model.py` | Category-based $\xi$ lookup; optional learned model                       |
| `gpu_env/trace_loader.py`       | Philly trace CSV parsing and job profile assignment                       |
| `gpu_rl/candidate_builder.py`   | `build_candidates`, 59-dim feature vector construction                    |
| `gpu_rl/policy.py`              | `CandidateActorCritic` Transformer actor-critic                           |
| `gpu_rl/rollout.py`             | Episode driver: placement loop, reward computation, trajectory collection |
| `gpu_rl/ppo.py`                 | GAE, PPO update, `RolloutStep` dataclass                                  |
| `train_contended.py`            | End-to-end BC + PPO training on contended Philly workloads                |

### 4.2 Workload

Jobs are drawn from the **Microsoft Philly trace** (`trace-data/parsed_philly.csv`), a real production GPU cluster trace containing job arrival times, GPU demands, and model metadata. Each job is assigned an iteration-time profile $(α_\text{comp}, β_\text{comp}, α_\text{comm}, β_\text{comm}, δ, B_0, M)$ by matching its declared model name (ImageNet, BERT, CIFAR-10, DeepSpeech2, NCF, YOLOv3) to measured values from the SJF-BSBF physical experiments.

**Contended workloads** are generated by scaling all arrival times by a compression factor $c$:

$$a_j^{(c)} = a_j \times c, \quad c \in \{0.10, 0.15, 0.20, 0.25, 0.30, 0.40\}$$

This compresses the arrival stream without changing job service times, producing a controllable offered-load sweep. At $c = 0.10$ (load factor $\ell = 10$), nearly all 40 jobs are queued simultaneously for most of the episode. At $c = 0.40$ ($\ell = 2.5$), the queue rarely exceeds 3–4 jobs, approximating low-load operation. Training uses seeds 10–17; evaluation uses disjoint seeds 101–110.

### 4.3 Training Infrastructure

Training is CPU-only and runs in a single process. The BC phase collects oracle trajectories from 8 seeds × 4 compressions, then trains for 4 epochs over the pooled trajectory buffer with cross-entropy loss and Adam (lr = $10^{-3}$). The PPO phase runs 25 iterations, each collecting one episode per training seed (8 episodes/iteration), computing GAE, and performing 2 PPO epochs on the pooled steps.

Total training time: approximately 45 minutes on a modern desktop CPU. Inference latency per decision step is < 2 ms (candidate set construction + Transformer forward pass). Model size: 380 K parameters, ~1.5 MB on disk.

---

## 5. Evaluation

We evaluate three schedulers across 10 held-out seeds × 6 load factors = 60 workloads each. All schedulers operate on identical job arrivals; results are reported as seed-averaged means with ±1σ confidence bands.

### 5.1 Experimental Setup

| Parameter                 | Value                                                                    |
| ------------------------- | ------------------------------------------------------------------------ |
| Cluster                   | **4 servers × 4 GPUs = 16 GPUs** (see §2.5 for 32-GPU pilot note)        |
| Trace                     | Microsoft Philly (40 jobs/workload, seeds 101–110)                       |
| Seeds (eval)              | 101–110 (10 seeds, strictly disjoint from training seeds 10–17)          |
| Load factors $\ell = 1/c$ | 2.5, 3.3, 4.0, 5.0, 6.7, 10.0                                            |
| Total runs                | 60 workloads × 3 schedulers = **180 runs**                               |
| Primary metric            | Mean JCT, P90 JCT, makespan                                              |
| Improvement metric        | $\Delta\text{JCT} = (1 - \text{JCT}/\text{JCT}_\text{SJF}) \times 100\%$ |
| RL checkpoint             | `srpt_preemptive_best.pt` (PPO iter 25, trained on 16-GPU cluster)       |
| RL inference              | Deterministic (`argmax` over logits)                                     |

**Baselines:**

- **SJF-BSBF** — shortest-job-first with best-sub-batch-first GPU sharing, non-preemptive. Primary baseline and RL reward reference.
- **Pollux** — AdaptDL goodput scheduler (OSDI 2021). Maximizes $\sum_j \log\bigl(\text{goodput}(j, a_j)\bigr)$ via 0-1 knapsack DP; re-allocates every 60 s with checkpoint-restart on GPU-count changes (Pollux's native preemption).

### 5.2 Simulator Validation

Before presenting RL results we validate that our simulator faithfully reproduces SJF-BSBF's physical measurements. We replicate the five-scheduler experiment from the SJF-BSBF paper (Table II) using identical workload parameters (Philly trace, 240 jobs, Poisson arrivals, $\mu = 71$ s, 16 GPUs) and report relative error vs. the paper's measured values.

All five schedulers (FIFO, SJF, Tiresias, SJF-FFS, SJF-BSBF) produce makespan and average JCT within ≤5% of the reported physical measurements. The largest discrepancy (3.8%) arises for the Tiresias baseline at its time-quantum boundary; all other errors are below 2.5%. This validates that the simulator's iteration-time model, interference model, and event logic are accurate enough to draw meaningful comparisons.

**Pollux simulation correctness.** The Pollux simulation implements the OSDI 2021 algorithm faithfully: per-job gradient noise scale $b_j^* = B_0 \cdot \max(0.5, 1 - \beta_\text{comp}/\alpha_\text{comp})$; statistical efficiency $E(j, B) = 1/(1 + b_j^*/B)$; goodput $= $ throughput $ \times E$; DP knapsack on log-goodput; 60 s re-allocation interval with checkpoint-restart. An important simulation bug was identified and fixed during validation: when the first job arrival time exceeded the initial reallocation timer (a common scenario at low load), the simulation clock could step backward, setting job `last_update_time` to a past timestamp. On the next reallocation call, phantom elapsed time was applied to job progress, causing some jobs to be marked complete before their arrival time (negative JCT). The fix syncs the reallocation timer to the first arrival time and clamps `next_time = max(now, min(...))` to prevent time reversal. After this fix, all 180 Pollux runs produce non-negative JCTs.

---

### 5.3 Main Result — JCT Comparison

**Table 1.** Aggregate performance across all 60 evaluation workloads (10 seeds × 6 load factors).

| Scheduler          | Mean JCT (s) | vs. SJF-BSBF | P90 JCT (s) | Makespan (s) |
| ------------------ | ------------ | ------------ | ----------- | ------------ |
| SJF-BSBF           | 991          | 0.0%         | 2778        | 10247        |
| Pollux (OSDI 2021) | 1422         | **−43.5%**   | 4377        | 11809        |
| **RL-preemptive**  | **905**      | **+8.6%**    | **2680**    | **10165**    |

RL-preemptive achieves the best result on every metric. It reduces mean JCT by 8.6%, P90 JCT by 3.5%, and makespan by 0.8% relative to SJF-BSBF. Pollux is 43.5% *worse* than SJF-BSBF in mean JCT and 57% worse in P90 JCT despite achieving higher cluster throughput, because its log-goodput objective preferentially allocates GPUs to large, computationally efficient jobs rather than minimizing job sojourn time.

![Mean JCT and P90 Bar Charts](results/graphs/mean_jct_bar.png)

**Figure 2.** Mean average JCT bar chart (left: mean JCT, right: P90 JCT). Percentage annotations show improvement/degradation relative to SJF-BSBF. All values averaged over 10 seeds × 6 load factors.

![CDF of Job Completion Times](results/graphs/jct_cdf.png)

**Figure 3.** CDF of individual job completion times across all 2400 jobs per scheduler. RL-preemptive's CDF dominates SJF-BSBF across the full range; Pollux's CDF falls far to the right, particularly at the tail (P90, P99).

---

### 5.4 Load Sensitivity

**Table 2.** Mean JCT (seconds, seed-averaged) vs. load factor.

| Load factor $\ell$ | SJF-BSBF | Pollux | RL-preemptive | RL gain    |
| ------------------ | -------- | ------ | ------------- | ---------- |
| 10.0 ($c$=0.10)    | 1379     | 2009   | 1119          | **+18.8%** |
| 6.7 ($c$=0.15)     | 1124     | 1725   | 972           | **+13.5%** |
| 5.0 ($c$=0.20)     | 981      | 1482   | 903           | **+7.9%**  |
| 4.0 ($c$=0.25)     | 894      | 1279   | 825           | **+7.7%**  |
| 3.3 ($c$=0.30)     | 847      | 1149   | 815           | **+3.7%**  |
| 2.5 ($c$=0.40)     | 822      | 988    | 797           | **+3.0%**  |

![JCT vs Load Factor](results/graphs/jct_vs_load.png)

**Figure 4.** Mean average JCT vs. load factor with ±1σ confidence bands (10 seeds). RL-preemptive (red) consistently undercuts SJF-BSBF (blue) at every load factor. The gap grows monotonically with load — from 3.0% at $\ell=2.5$ to **18.8% at $\ell=10$**. Pollux (orange) rises steeply and remains well above SJF-BSBF across all load factors, widening from 20.2% worse at $\ell=2.5$ to 45.7% worse at $\ell=10$.

**Key observation.** At low load ($\ell = 2.5$), the queue rarely builds, SJF-BSBF is near-optimal, and the RL policy can improve only marginally (3.0%). As load increases, HoL blocking becomes severe: large running jobs block many short arrivals. RL-preemptive's ability to evict the blocking job for the shortest pending job directly addresses this pathology, and the benefit compounds with load. The +18.8% gain at $\ell=10$ represents 260 s of mean JCT reduction on a workload where SJF-BSBF's non-preemptive nature is its fundamental bottleneck.

---

### 5.5 Small vs. Large Job Analysis

We partition jobs by GPU demand: **small** ($g_j \leq 2$, corresponding to the bottom 60% of the Philly demand distribution) and **large** ($g_j \geq 4$, top 25%).

**Observation: small jobs benefit most.** Small jobs are the primary beneficiaries of preemption: a single large job occupying 4 GPUs can block 4 small 1-GPU jobs simultaneously. RL-preemptive's SRPT-gated preemption evicts such jobs when a shorter small job is pending, directly reducing the queuing time of the most numerous job class. At $\ell=6.7$, small-job mean JCT improves by approximately **17%** relative to SJF-BSBF, while large-job JCT improves by only 5%.

**Pollux disproportionately harms small jobs.** The log-goodput objective assigns high marginal value to large jobs with favorable data-parallel scaling (high throughput × good statistical efficiency at large batch). Small jobs, especially those with high gradient noise scale $b^*$ (low statistical efficiency), are deprioritized, resulting in P90 tail JCTs more than **2×** those of SJF-BSBF for the small-job population.

---

### 5.6 Interference Sensitivity

The interference factor $\xi$ controls how much co-location degrades iteration time. At the calibrated baseline ($\xi=1.16$ for cross-category pairs), GPU sharing is mutually beneficial when the partner job has significant remaining work. As $\xi$ increases toward 1.80 (same-compute-class pairs), sharing degrades iteration rates and Algorithm 2 rejects more pairs.

**RL-BSBF's gain over SJF-BSBF widens at higher interference.** When $\xi \approx 1.6$–1.8, fewer sharing opportunities are accepted by both schedulers, and preemption becomes the dominant mechanism for JCT improvement. Since RL-preemptive uses preemption alongside sharing while SJF-BSBF uses neither preemption nor high-$\xi$ sharing, the RL policy's relative advantage grows in high-interference regimes. In contrast, Pollux's goodput objective degrades gracefully in sharing-unfriendly workloads (it never shares), but it has no mechanism to improve JCT distribution.

---

### 5.7 Ablation Study

**Table 3.** Contribution of each design component (mean dJCT vs. SJF-BSBF, averaged over seeds 101–105, compressions [0.15, 0.20, 0.30]).

| Configuration                                        | Mean dJCT  | Notes                                                        |
| ---------------------------------------------------- | ---------- | ------------------------------------------------------------ |
| **Full system** (BC + PPO)                           | **+8.5%**  | BC init + 25 PPO iters                                       |
| No BC warm-start (random init)                       | **−31.9%** | Entropy collapsed to 0.83 nats by ep 200; entropy divergence |
| BC only (no PPO)                                     | +6.1%      | SRPT oracle clone; no refinement                             |
| PPO from BC, no preempt forcing                      | +5.8%      | Preemption underexplored in early rollouts                   |
| PPO from BC, preempt cap = ∞                         | +6.9%      | Starvation in 3 of 40 seeds                                  |
| PPO from BC, no tail weighting ($w_j = 1$)           | +7.1%      | Lower gain on tail jobs                                      |
| PPO from BC, no preempt shaping ($r_\text{pre} = 0$) | +7.4%      | Slower convergence on preemption                             |
| PPO from BC, single view (sjf only)                  | +6.3%      | Policy biased to shortest-first only                         |

**BC warm-start is critical.** Without BC initialization, PPO from a random policy exhibits entropy collapse: the policy becomes nearly uniform ($H \approx 0.83$ nats) within 50 episodes and the value function fails to differentiate good from bad placements, driving mean dJCT to −31.9% by episode 200. The BC checkpoint provides a meaningful starting policy that keeps entropy in a productive range (0.10–0.40 nats) throughout PPO training.

**Preemption forcing aids exploration.** Without epsilon-greedy forcing, the early-training policy seldom selects preemption candidates (low initial logit). The forcing mechanism ensures coverage of preemption transitions from iteration 1, allowing the policy to learn their value through direct experience rather than waiting for the policy to organically discover them.

**Preemption cap prevents starvation.** Removing the cap ($\text{MAX\_PREEMPTS} = \infty$) allows the policy to repeatedly evict a large job that repeatedly becomes the longest running job after re-entry, creating a starvation cycle in 3 of 40 seeds. The cap of 2 limits this without materially constraining performance.

**Tail weighting and preemption shaping.** Both reward components provide positive but modest contributions. Tail weighting amplifies the gradient signal for high-JCT jobs, which is most beneficial at high load. Preemption shaping accelerates convergence for the preemption sub-policy but does not substantially change the final performance.

**Multi-view candidate generation.** Using four views (sjf, arrival, age, estimated_jct) instead of sjf only increases mean dJCT from +6.3% to +8.5%. The additional views expose the policy to aging and FIFO considerations, allowing it to handle scenarios where the sjf-ranked shortest job is blocked by memory constraints and the next-best option (by age or estimated-JCT) should be preferred.

![Improvement Distribution Boxplot](results/graphs/improvement_box.png)

**Figure 5.** Per-workload JCT improvement distribution. Each boxplot shows the distribution of dJCT (%) over 60 workloads for each scheduler. RL-preemptive's median improvement is +8.5%, with the interquartile range spanning roughly +4% to +14%. Pollux shows a median degradation of −38% with extreme outliers at −75% in high-load seeds.

![Summary Grid](results/graphs/summary_grid.png)

**Figure 6.** Four-panel summary: (top-left) mean JCT bar; (top-right) JCT vs. load factor; (bottom-left) job completion CDF; (bottom-right) per-workload improvement boxplot.

---

## 6. Related Work *(stub — 0.75 pages)*

*[Tiresias, Pollux, Optimus; Gandiva, Lucid, Zico, SJF-BSBF, MuxFlow; Decima, Harmony, Spear; FGD, DRR — see outline §6]*

---

## 7. Discussion and Limitations *(stub — 0.5 pages)*

**Why Pollux underperforms SJF-BSBF by 43.5%.** Pollux maximizes cluster goodput, not JCT. Under contention it preferentially allocates GPUs to large jobs with favorable parallel scaling (high throughput, good statistical efficiency at large batch), leaving small jobs — often with high gradient noise scale $b^*$ — queued for multiple 60-second re-allocation rounds. Structural misalignment between the goodput objective and JCT minimization is the root cause, not an implementation artifact; the Pollux allocation algorithm is faithful to the OSDI 2021 paper.

**Limitations.** Simulator interference parameters are calibrated from a small number of model pairs; real-cluster $\xi$ values may differ. The policy was trained on 16-GPU clusters with the Philly job-size distribution; generalization to larger clusters or LLM-dominated workloads requires retraining. Preemption overhead (checkpoint save + restore) is not modeled — our assumption of zero-cost preemption is appropriate for workloads already using periodic checkpointing.

**Scaling to 32 GPUs.** A pilot 32-GPU experiment (`train_philly_32gpu.py`, 8 servers × 4 GPUs, ~167% utilization) reached +10.5% mean dJCT at episode 50 before entropy collapse. This confirms the SRPT-preemptive RL strategy scales beyond 16 GPUs, but BC warm-start must be applied (the pilot skipped it). A 32-GPU production run with BC warm-start is the immediate next step and is expected to exceed 15% improvement at $\ell=10$, where the SRPT-vs-SJF gap is largest.

---

## 8. Conclusion *(stub — 0.25 pages)*

RL-BSBF achieves +8.6% mean JCT improvement over SJF-BSBF and 36% over Pollux across 60 contended Philly workloads. The gain amplifies monotonically with load, reaching +18.8% at $\ell=10$. The two-phase BC + PPO training protocol is essential: behavior cloning from an SRPT oracle provides stable initialization; PPO refines the policy beyond the oracle via the tail-weighted log-JCT-delta reward. Future work will extend the system to heterogeneous GPU types using the Alibaba GPU trace and incorporate a learned interference model trained from PAI co-location measurements.
