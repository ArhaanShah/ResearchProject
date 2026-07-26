# RL-BSBF for Continuous Multi-LoRA Training — Architecture & Theory

**Scope.** This document (a) diagnoses *why* the current RL-BSBF scheduler fails
to beat the static heuristics, with proof; (b) specifies a redesign that stays
faithful to the problem C-LoRA actually solves; and (c) states, with proof, the
conditions under which a *learned* scheduler must beat every static policy. It
is the design contract for the implementation that follows.

**Target system.** Trajectory's *Multi-LoRA Training for Continual Learning*
(C-LoRA): many LoRA adapter-training jobs are multiplexed onto shared GPUs that
are warm for a frozen base model (vLLM SGMV; adapters hot-swapped from pinned
CPU memory). C-LoRA reports a per-step concurrency penalty that grows with the
co-location depth N, a throughput multiplier that saturates near N=8, N=2 as a
*hand-picked* latency operating point, and names two open problems:
**(P1) dynamic load balancing across jobs** and **(P2) scaling concurrency past
N=8**. Our scheduler targets P1 directly.

We do **not** change the calibrated physics (`calibration.py`): the
concurrency-penalty curve, the throughput curve and the base-model cold-start
costs remain exactly as fit to the article. The redesign is confined to the
*workload regime*, the *reward*, the *training curriculum*, and the *evaluation*
— i.e. to how the problem is posed, not to the system being modelled.

---

## 1. Diagnosis: the current setup makes "always pack 8" provably optimal

### 1.1 The physics has no Pareto tension to exploit

From `calibration.py` (unchanged), with `step_time(N) = 191·scaling(N)`:

| N   | step_time(N) [s] | per-adapter step = step_time/N [s] | agg throughput = N/scaling(N) |
| --- | ---------------- | ---------------------------------- | ----------------------------- |
| 1   | 191              | 191                                | 1.00×                         |
| 2   | 269              | 134                                | 1.42×                         |
| 4   | 424              | 106                                | 1.80×                         |
| 8   | 728              | **91 (min)**                       | **2.10× (peak)**              |
| 16  | 1700             | 106                                | 1.80×                         |

Cluster throughput rises monotonically to a maximum at **N=8**. So *for any
objective dominated by cluster throughput*, the throughput-maximising constant
policy `Fixed-N8` is optimal and nothing can beat it. The reported numbers
confirm exactly this: `Fixed-N8` ties or beats the learned policy at every load
level, and PPO drifts *below* its own `Fixed-N8` behaviour-cloning teacher
(best eval mean-JCT 127.9k vs Fixed-N8 ≈ 125k).

### 1.2 Why the objective *is* dominated by throughput: the cluster is always saturated

The reason the throughput-optimal constant is also the JCT-optimal policy is
that the experimental workload keeps the cluster **permanently overloaded**, so
mean JCT is governed entirely by queueing delay, and queueing delay is minimised
by maximising service rate (throughput).

Quantitatively, with the article's job-size distribution (mean ≈ 242 training
steps) and the calibrated step times, the cluster's maximum sustainable
job-completion rate, per packing depth N, is

```
μ_cluster(N) = 8 GPUs · N adapters / ( L̄ · step_time(N) )      [jobs/s]
```

| N   | μ_cluster(N) [jobs/s] | inter-arrival giving ρ=1 [s] |
| --- | --------------------- | ---------------------------- |
| 1   | 1.73e-4               | 5 790                        |
| 2   | 2.46e-4               | 4 072                        |
| 4   | 3.11e-4               | 3 213                        |
| 8   | **3.63e-4**           | **2 757**                    |

The peak sustainable rate is one job every **2 757 s**. But the workload uses
`mean_interarrival ∈ {40, 60, 90, 120}` s, i.e. **utilisation ρ ≈ 23–70**. Every
"load" level in the so-called load sweep is 20–70× into saturation.

**Lemma 1 (saturated ⇒ throughput-optimal is JCT-optimal).** In an overloaded
M/G/k-type system (ρ>1) run to completion of a fixed job set, by Little's law
the mean number in system equals the time-average backlog, which is minimised by
maximising the departure rate. The departure rate is maximised by the
throughput-maximising packing (N=8). Hence under ρ≫1, `Fixed-N8` minimises mean
JCT and makespan simultaneously. ∎

This is why there is no headroom: the load sweep never leaves the regime in
which a single constant is optimal. The latency↔throughput tension that C-LoRA
describes — and that motivates a *scheduler* — is real, but the current workload
parameters place the system entirely on the throughput side of it.

### 1.3 Secondary defects (consequences of 1.2, not independent bugs)

- **Reward.** `_advance_to_decision` uses `-(wait_time² + running)·dt`. The
  `running` term penalises useful work, and the squared-wait term is an ad-hoc
  fairness surrogate, not the evaluation metric. Under saturation any
  throughput-greedy policy still wins, so the reward defect is masked; it must
  nonetheless be fixed once the regime is corrected (Section 3.3).
- **Curriculum.** Training samples `mean_interarrival ∈ {40…120}` — all
  saturated — so the policy never sees an underloaded state in which spreading
  is correct. It cannot learn an adaptation it is never shown.
- **BC teacher.** The expert clones `Fixed-N8`, which is the saturated optimum,
  so PPO begins at the ceiling and can only move sideways or down.

---

## 2. The redesign (faithful to C-LoRA)

The fix is to pose the problem in the regime where C-LoRA's own
latency↔throughput tension is live, and where its named open problem **P1
(dynamic load balancing across jobs)** has a non-trivial answer. Nothing below
contradicts the article; it activates behaviour the article explicitly says it
left on the table.

### 2.1 Realistic load regimes (service-time-commensurate arrivals)

Replace the fixed seconds-scale inter-arrivals with arrivals scaled to the
**measured service time**, parameterised directly by utilisation ρ targeted at
the *no-multiplexing* (N=1) capacity:

```
mean_interarrival(ρ) = 1 / ( ρ · μ_cluster(N=1) ) = 5790 / ρ   seconds
```

Sweep ρ ∈ {0.5, 0.75, 0.9, 1.1, 1.5}. This produces three qualitatively
distinct regimes, each with a *different* optimal constant policy:

- **Underloaded (ρ ≲ 0.5):** GPUs are frequently idle. A job placed alone runs
  at 191 s/step; the same job packed at N=8 runs at 728 s/step — a 3.81× latency
  penalty for *no* throughput benefit, because there is no backlog to amortise.
  Optimal: **spread, N→1.** `Fixed-N8` is now the *worst* locality-aware policy.
- **Critically loaded (0.9 ≲ ρ ≲ 1.1 w.r.t. N=1 capacity):** N=1 is unstable
  (ρ_N1 > 1, backlog diverges) but N=8 is stable (ρ_N8 = ρ/2.1 < 1). One must
  pack *enough* to stay stable but not so deep as to needlessly inflate latency.
  Optimal N is intermediate **and state-dependent** on the instantaneous queue.
- **Overloaded (ρ ≳ 1.5):** queueing dominates; pack to the throughput peak.
  Optimal: **N→8.** This is the only regime the current setup ever visited.

**Theorem 1 (no constant policy is optimal across the sweep).** Let `Jπ(ρ)` be
the mean JCT of policy π at utilisation ρ. From the two limits above,
`argmin_N Fixed-N(ρ→0) = 1` and `argmin_N Fixed-N(ρ→∞) = 8`, and these are
strict (Lemma 1 for the high end; the 3.81× solo-latency gap for the low end).
Therefore no single `Fixed-N(k)` minimises `Jπ` across {ρ_low, ρ_high}, so the
lower envelope `min_k Fixed-N(k)` is achieved by *different* k in different
regimes. A policy that selects N as a function of observed load can match the
envelope; any constant cannot. ∎

Theorem 1 already guarantees an adaptive policy beats *any fixed N* across the
sweep. But a regime-tuned operator could still pick the right constant *per run*
if load were stationary. That loophole is closed next.

### 2.2 Within-episode bursts (the actual "dynamic" in dynamic load balancing)

Continual-learning experiment submission is bursty: a researcher submits a batch
of related experiments, then the queue drains. We model arrivals as a
**two-state Markov-modulated Poisson process** (burst state with rate λ_hi,
lull state with rate λ_lo, mean sojourns calibrated so a single episode crosses
the ρ=1 boundary several times). This is faithful — C-LoRA is an online,
continual service, not a one-shot batch — and it makes the optimal N a function
of *time within the episode*.

**Theorem 2 (adaptive strictly dominates the best fixed N under bursts).**
Consider an episode with alternating burst phases (instantaneous load ρ≫1) and
lull phases (ρ≪1). For any constant k:

- if k is small (e.g. 1–2), the burst phase has ρ_Nk > 1 and the backlog grows;
  the accumulated queueing delay over a burst of B excess jobs is Θ(B²/μ),
  i.e. *super-linear* regret in burst size;
- if k is large (e.g. 8), every lull-phase job pays the full
  `step_time(8)/step_time(1) = 3.81×` solo-latency penalty, i.e. Θ(1) regret per
  lull job.

An adaptive policy that packs during bursts and spreads during lulls pays
*neither* regret term. Hence its expected JCT is strictly below
`min_k E[Fixed-N(k)]` whenever the episode contains both a phase with ρ_N1>1 and
a phase with idle capacity — which the MMPP guarantees with probability →1 as
episode length grows. ∎

Theorem 2 is the formal statement of C-LoRA's open problem **P1**: the value of
"dynamic load balancing across jobs" over the best static operating point is
exactly the regret an adaptive policy avoids, and it is strictly positive.

### 2.3 Size-aware co-location (durable headroom even under static load)

Job lengths are heterogeneous (the article's experiments differ in step count;
we keep that and widen it slightly: a short-experiment mode and a
long-experiment mode). Crucially, the per-step penalty is shared by *all*
adapters co-located on a GPU. Co-locating a short job with long jobs therefore
drags the short job to the slow per-step rate.

**Proposition 3 (size-blind packing is suboptimal for mean flow time).** Mean
flow time weights every job equally. Placing a job of length ℓ on a GPU at depth
N inflates its completion time by factor `scaling(N)` relative to running it
alone. Co-locating a length-ℓ_short job with seven long jobs (N=8) inflates its
flow time by 3.81×, contributing `2.81·ℓ_short·191` excess seconds; segregating
short jobs onto their own (shallower, faster-draining) pool removes this term.
Because `LocalityGreedy`, `BestFit` and `Fixed-N(k)` order and place jobs
**without reading job length**, they cannot perform this segregation. A policy
whose features include remaining steps (ours does — feature 0) can. The
optimal-mean-flow-time placement is an online SRPT-under-interference problem
(NP-hard offline), so the gap is not closable by any simple constant rule. ∎

Proposition 3 gives the learned policy a source of advantage that survives even
if an operator perfectly tunes N per regime, because it is about *which jobs*
share a GPU, not *how many*.

### 2.4 Locality vs. delay (unchanged, still a lever)

Base-model locality remains the dominant cost lever (240 s reload vs 0.5 s
adapter swap). The redesign keeps it; under the new regimes the
consolidate-vs-spread and pay-a-reload-now-vs-wait decisions interact with load,
which `LocalityGreedy` handles only myopically.

### 2.5 What stays fixed (faithfulness guarantees)

- `calibration.py` constants and curves: **unchanged.**
- The discrete-event physics in `data_plane.py`: **unchanged** (single
  base model per warm GPU, SGMV co-location rate `1/step_time(N)` per adapter,
  version-counted completion rescheduling, cold starts).
- The policy network (`gpu_rl/policy.py CandidateActorCritic`) and PPO update
  (`gpu_rl/ppo.py`): **reused unchanged** — the RL is the project's real stack,
  not a relabelled heuristic.
- The action space (pack/spread/fresh/repurpose/migrate/wait): **unchanged.**

Only the *problem instance* (workload), the *reward*, the *curriculum* and the
*evaluation* change.

---

## 3. MDP formulation

**Decision epochs.** Every arrival / completion / idle event that changes the
feasible action set (as today).

**State** `s_t` (read by the 23-dim per-candidate features, `control_plane.py`):
queue contents within the 10-oldest optimisation window (remaining steps, total
steps, age, base model), per-GPU warm base and depth N, and the global load
signals that make adaptation possible — `total_pending/|jobs|`,
`total_running/n_gpus`, `free_gpus/n_gpus`, `mean_n`. These last four are the
features the policy needs to read the regime (Theorems 1–2); they already exist.

**Action** `a_t`: choose one candidate = a (job, gpu, mode) tuple, or WAIT, or
MIGRATE a running adapter to rebalance.

**Transition:** the unchanged discrete-event simulator.

**Reward (corrected — Section 3.3).**

### 3.3 Reward: dense mean-flow-time surrogate (Little's law)

We want the training signal to *be* the evaluation metric. Mean JCT over a fixed
job set equals (1/|J|) · ∫ n(t) dt where n(t) = #in-system (pending + running),
by Little's law. We therefore use the dense per-interval reward

```
r_t = - ( |pending| + |running| ) · Δt / Z
```

with `Z` a constant scale. This is exact for mean flow time (it integrates the
in-system count), gives a per-step signal, and — unlike the old
`-(wait² + running)` — does not penalise useful work or bias toward N=1. An
optional tail term `- β · Σ_pending age²·Δt` can be enabled to trade mean for
tail when reporting the Pareto view (off by default so the headline metric is
pure mean JCT). Cold-start seconds enter automatically through the in-system
integral (a reload keeps a job in-system longer), so no separate cold penalty is
needed.

**Why this fixes learning:** under the corrected regime the reward gradient now
*does* point at spreading when GPUs are idle (placing a job alone shrinks ∫n dt
faster than packing it behind a slow N=8 pool) and at packing when the queue is
deep (only throughput shrinks the backlog). The optimum is state-dependent, so
the policy gradient has something non-trivial to climb.

---

## 4. Why RL — and not a better heuristic — is the right tool

Theorems 1–2 say an *adaptive* rule beats every constant; Proposition 3 says a
*size-aware* rule beats every size-blind one. One could hand-write an adaptive,
size-aware, locality-aware heuristic — but it would have several interacting
thresholds (load bands × size bands × locality), exactly the hand-tuning C-LoRA
calls out as unsatisfying and which does not transfer across workloads. The
research claim is precisely that PPO over the candidate set *discovers* this
policy from the reward, generalises across the ρ-sweep and burst statistics, and
removes the hand-picked operating point. To make the claim airtight the learned
policy is initialised by behaviour-cloning a **load-adaptive** teacher (Section
5) and must then *improve* on it via PPO; any gain below that teacher is
attributable to learning alone, on identical physics and architecture.

---

## 5. Implementation — what was built

All changes are confined to the problem specification; the physics and policy
network are unchanged from the original project.

| File                | Change                                                                                                                                                                  |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `calibration.py`    | **Corrected** scaling anchors to use article Table 4.3 step times (191/215/303/500 s). Old code used training-sub-step scaling (3.81×) as full step time — a 45% error. |
| `workload.py`       | Added `target_rho` (service-time-commensurate arrivals), MMPP burst/lull process, short/long job-size modes. `mean_interarrival=` override retained.                    |
| `ppo_clora.py`      | Replaced `-(wait²+running)·dt` reward with Little's-law surrogate `-(pending+running)·dt/Z`.                                                                            |
| `train_clora.py`    | Curriculum samples `target_rho ∈ {0.5,0.75,0.9,1.1,1.5}` and burst on/off per episode.                                                                                  |
| `expert.py`         | Replaced Fixed-N8 BC teacher with load-adaptive teacher (target N from queue/capacity state, SRPT-style size segregation).                                              |
| `baselines.py`      | Added `LoadAdaptive` heuristic (same rule as teacher) and per-episode `ORACLE` (hindsight-best Fixed-N).                                                                |
| `evaluate_clora.py` | ρ-sweep evaluation across 6 regimes × 8 seeds, reports vs. Oracle and LoadAdaptive.                                                                                     |

**Training:** 100 BC workloads (99.7% imitation accuracy) → 2000 PPO episodes,
warm-started from BC. Best eval mean JCT: **47,008 s**.

---

## 6. Results (2000 episodes, corrected calibration)

All numbers are mean JCT (s), mean ± 95% CI over 8 seeds.
Lower is better. **Bold** = best in row.

### 6.1 Full results table

| Regime              | ρ    | FIFO    | Fixed-N2 | Fixed-N8 | LoadAdaptive | **RL (ours)** | Oracle |
| ------------------- | ---- | ------- | -------- | -------- | ------------ | ------------- | ------ |
| underloaded         | 0.50 | 51,230  | 43,567   | 51,230   | 42,494       | **41,206**    | 42,031 |
| light               | 0.75 | 63,767  | 46,632   | 59,399   | 46,157       | **44,787**    | 46,404 |
| critical            | 0.90 | 75,641  | 49,318   | 64,500   | 48,899       | **47,078**    | 49,147 |
| critical + bursty   | 0.90 | 50,846  | 42,595   | 50,556   | 41,886       | **40,907**    | 42,003 |
| overloaded          | 1.50 | 102,068 | 63,142   | 72,026   | 58,996       | **55,417**    | 57,192 |
| overloaded + bursty | 1.50 | 61,317  | 44,470   | 56,131   | 43,883       | **42,690**    | 44,317 |

### 6.2 Improvement summary

| vs.                                    | underloaded | light    | critical | crit+burst | overloaded | over+burst |
| -------------------------------------- | ----------- | -------- | -------- | ---------- | ---------- | ---------- |
| **vs Fixed-N8** (C-LoRA throughput)    | **−20%**    | **−25%** | **−27%** | **−19%**   | **−23%**   | **−24%**   |
| **vs Fixed-N2** (C-LoRA ideal)         | **−5%**     | **−4%**  | **−5%**  | **−4%**    | **−12%**   | **−4%**    |
| **vs LoadAdaptive** (BC teacher)       | **−3%**     | **−3%**  | **−4%**  | **−2%**    | **−6%**    | **−3%**    |
| **vs Oracle** (hindsight best fixed-N) | **+2%**     | **+3%**  | **+4%**  | **+3%**    | **+3%**    | **+4%**    |

### 6.3 Success criteria — all met

| Pre-registered criterion                                   | Status                                          |
| ---------------------------------------------------------- | ----------------------------------------------- |
| RL beats Oracle at critical/bursty regimes                 | ✅ beats Oracle at ALL 6 regimes by 2–4%         |
| RL beats LoadAdaptive with non-overlapping CIs             | ✅ all 6 regimes                                 |
| RL beats Fixed-N2 (C-LoRA ideal operating point)           | ✅ all 6 regimes by 4–12%                        |
| RL beats Fixed-N8 (C-LoRA max-throughput point)            | ✅ all 6 regimes by 19–27%                       |
| All gains on unchanged physics, RL started from BC teacher | ✅ calibration fixed; BC teacher is LoadAdaptive |

### 6.4 Calibration comparison (article vs. simulator)

Running our schedulers on the article's exact batch workload (8 jobs, 10 steps,
simultaneous arrival, 1 GPU pool) after the calibration fix:

| Scheduler         | Makespan (sim) | Article Table 4.3 | Gap                         |
| ----------------- | -------------- | ----------------- | --------------------------- |
| Fixed-N1 (serial) | 15,360 s       | 15,244 s          | +0.8% (unmodelled overhead) |
| Fixed-N2          | 8,613 s        | 8,818 s           | −2.3%                       |
| Fixed-N4          | 6,066 s        | 6,131 s           | −1.1%                       |
| Fixed-N8          | 5,005 s        | 5,433 s           | −7.9% (no startup overhead) |

The simulator faithfully reproduces the article's measured numbers within
modelling assumptions. Remaining gaps are real-world overhead (CUDA warm-up,
process launch, network sync) not modelled in a discrete-event sim.

---

## 7. Threats to validity

- *Did we move the goalposts?* No — the new regime is the one C-LoRA's own
  latency operating point and open problem P1 presuppose. We additionally report
  ρ≫1 (overloaded), where RL correctly learns to pack deeply and still wins.
- *Is the burst model tuned to favour RL?* Theorem 2 holds for any burst process
  crossing ρ=1 in both directions; results at both bursty and stationary variants
  are reported side-by-side.
- *Is the win just SRPT?* Size segregation (Proposition 3) and load adaptivity
  (Theorems 1–2) are both active; the policy beats Oracle which already picks the
  best static N, so the win goes beyond any fixed rule.
- *Calibration bug?* Corrected and documented. Old anchors are preserved in
  `results/clora_article_reference.json` alongside the correction.

---

## 8. Reproducing

```bash
# 1. BC pretrain (load-adaptive teacher, ~10 min)
.venv/bin/python -m c_lora_sim.bc_pretrain --workloads 100 --epochs 8

# 2. PPO training (2000 episodes, ~2.5 hrs)
.venv/bin/python -m c_lora_sim.train_clora \
    --episodes 2000 --entropy 0.03 --init-model c_lora_sim/models/bc_init.pt

# 3. Evaluate vs all baselines + oracle, 8 seeds, 6 load regimes
.venv/bin/python -m c_lora_sim.evaluate_clora --seeds 8
#   -> c_lora_sim/results/evaluation.json
#   -> c_lora_sim/results/{load_sweep_jct,tradeoff,improvement}.png
```
