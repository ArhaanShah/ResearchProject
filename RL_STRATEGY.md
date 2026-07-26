# Strategy & Theory Base: An RL Scheduler that Beats SJF-BSBF by ≥10% on the Microsoft Philly Trace

**Status:** design document. Defines the theory, the architecture, and a falsifiable experimental plan.
**Target:** ≥10% mean-JCT reduction over SJF-BSBF on the *real* Microsoft Philly trace, at matched load, with statistical significance, **without regressing makespan**.

---

## 0. Preconditions (must hold before any claim is valid)

These come directly from the current repo state and gate everything below.

1. **Use the real Philly trace.** `philly_trace.csv` does not exist; `load_philly_trace()` falls back to `_synthetic_trace()` (`gpu_env/trace_loader.py:98`). Today every "Philly" result is synthetic. Download the public trace (Microsoft `philly-traces`, Jeon et al., ATC '19, *"Analysis of Large-Scale Multi-Tenant GPU Clusters for DNN Training Workloads"*), extract `(submission_time, num_gpus, duration, model/job-name)` per job, and write a real `philly_trace.csv`. Until this exists, the headline claim cannot be made.
2. **Report makespan alongside mean JCT.** The current RL policy lowers mean JCT but raises makespan on *every* holdout seed. A win that silently trades makespan for JCT is not a real win. Makespan must be a reported, constrained quantity (see §4.3).
3. **Fix the load regime you are claiming.** Define the operating point precisely (jobs, cluster size, arrival scaling `k`) and claim 10% *at that point*, not vaguely.

---

## 1. Where we are (quantified)

From `results/gpu_rl/holdout_comparison.csv`, RL vs SJF-BSBF on mean JCT:

| Regime | Mean RL improvement | Reliability | Makespan |
|---|---|---|---|
| Poisson arrivals (moderate load) | ~18% (12–27%) | wins all seeds | **worse than SJF-BSBF** |
| Immediate/burst (high load) | ~6% (−3% to +14%) | loses some seeds | **worse than SJF-BSBF** |

**Conclusion:** the ≥10% target is *already met under moderate load* but *fails under high load*, which is the regime the project is actually trying to claim (the `train_highload.py` / load-sweep narrative). All remaining effort should target the high-load regime, and must close the makespan gap.

---

## 2. Theory base — why beating SJF-BSBF by 10% is *possible*, and *where* the headroom is

### 2.1 The problem class
Online scheduling of gang-allocated, GPU-sharing DL jobs to minimize mean job completion time (flow time) on a multi-server cluster with interference. This is:
- **Multi-resource + gang scheduling** (a job needs `num_gpus` simultaneously),
- **with co-location/interference** (`ξ > 1` when sharing),
- **online** (arrivals revealed over time),
- objective = mean flow time (sum of `completion − arrival`).

Even the offline, single-resource version of minimizing mean flow time with release times and no preemption is **NP-hard**. The multi-resource gang variant here is strictly harder. Therefore *no polynomial heuristic — SJF-BSBF included — is optimal*, and an optimality gap exists. **That gap is the RL's entire opportunity.** The strategy is to (a) measure the gap, (b) find the regime where it is ≥10%, and (c) give the RL the action primitives needed to capture it.

### 2.2 Why SJF-BSBF specifically leaves ≥10% on the table at high load
SJF-BSBF (`gpu_env/sjf_bsbf.py`) is a greedy, non-preemptive, myopic heuristic with five exploitable suboptimalities:

| # | Suboptimality of SJF-BSBF | Theoretical reason it hurts | RL lever to exploit it |
|---|---|---|---|
| S1 | **Non-preemptive.** Once a long job starts solo, it holds GPUs to completion. | For mean flow time, the optimal preemptive rule is **SRPT** (shortest *remaining* processing time). Non-preemptive SJF can be a factor worse under bursts: a long job admitted just before a burst blocks all short jobs (head-of-line blocking). | Add **preempt/checkpoint** actions (the env already has `_preempt_job`). Let the policy evict a long job when short jobs pile up — approximating SRPT. **This is the single largest lever at high load.** |
| S2 | **Myopic, pairwise sharing.** `algorithm2` evaluates only the *current* pending↔running pair at the decision instant, ignoring imminent arrivals. | Greedy sharing locks a partner that a soon-to-arrive, better-matched job could have used; co-location decisions are not anticipatory. | Lookahead/value-based sharing: the critic learns the *future* cost of a share, not just its instantaneous `algorithm2` JCT. |
| S3 | **Fragmentation-blind placement.** `_pick_consolidated` just sorts by `(node_id, gpu_id)`. | Poor placement scatters free GPUs so a later large (8-GPU) job can't be gang-placed even when ≥8 GPUs are free cluster-wide → forced idling. | Fragmentation-aware placement: choose GPU sets that preserve contiguous free blocks for large jobs. |
| S4 | **No backfill discipline.** Large jobs at the queue head with insufficient free GPUs stall the line; SJF only reorders by remaining time. | Classic HPC result: **conservative/EASY backfilling** improves utilization and mean flow time when a head job is blocked. | Policy can backfill small runnable jobs ahead of a blocked large job *without* delaying it (reservation-aware). |
| S5 | **Single-objective greed.** Minimizes instantaneous mean remaining time; ignores makespan/tail and future load. | Pure SJF starves large jobs → tail and makespan blow up, and under heavy load mean-JCT gains from reordering saturate (everyone waits). | Multi-objective value function (mean JCT + makespan penalty + starvation guard). |

**Key implication:** S3/S4 and reordering are *already inside* the current candidate space, which is why moderate load already wins. **S1 (preemption) and S2 (anticipatory sharing) are NOT in the candidate space** — and they are precisely the levers that matter when the cluster is saturated. Closing the high-load gap requires expanding the action space, not just more training.

### 2.3 The optimality-gap principle (don't chase an impossible 10%)
> You cannot beat a baseline by 10% in a regime where the baseline is already within 10% of optimal.

So **before** training to a target, compute bounds at each load point:
- **Lower bound on mean JCT:** offline **SRPT-preemptive, interference-free, fully divisible** relaxation (ignore gang/placement constraints) — a fast, loose lower bound.
- **Tighter bound:** offline **MILP / clairvoyant** scheduler on small instances, or a strong offline heuristic (e.g. simulated-annealing over the full known job set) as an empirical "oracle".
- Define **gap(k) = (SJF-BSBF mean JCT − bound) / SJF-BSBF mean JCT** as a function of load `k`.
- **Only target the regime where gap(k) ≥ ~15%** (leaving margin to clear 10% after real-world losses). The load sweep already hints this is the high-load tail; this step makes it rigorous and tells you the *best achievable* number so the goal is honest.

---

## 3. Architecture strategy

The current design (transformer over a candidate set, PPO, candidate-ranking) is sound and worth keeping. The changes are about **what the policy is allowed to do** and **what it is rewarded for**, not the core net.

### 3.1 Expand the action space (the decisive change)
Extend `build_candidates()` to also emit:
- **Preempt candidates** (`PreemptDecision`): for each running job whose *remaining* time ≫ the best pending job's total time, emit "preempt R to admit short job J". Gate with a guard so a job can't be preempted more than `N` times (anti-thrashing) and only when the SRPT-style swap reduces expected mean flow time. This wires S1 into the policy. Add a checkpoint/restart cost term so preemption isn't free (Philly jobs checkpoint; model it).
- **Fragmentation-aware placement variants** (S3): for a solo placement, emit 2–3 placement options (consolidate-on-fullest-node vs spread) so the policy *learns* placement instead of inheriting `_pick_consolidated`.
- **Backfill-reservation candidates** (S4): when the SJF head can't fit, emit "reserve for head job + backfill job X" so backfilling is explicit and reservation-aware.
- Keep wait + the four existing ranking views.

This makes the RL action space a **strict superset** of SJF-BSBF's. That is the structural precondition for a >10% high-load win — the agent can now do things the baseline cannot.

### 3.2 State / encoder
- Keep the set-transformer over candidates (`policy.py`), but ensure features expose what the new actions need: per-candidate **remaining-time-ratio vs queue**, **preemption count**, **checkpoint cost**, **post-action contiguous-free-block sizes per node**, and **near-future arrival pressure** (count/size of jobs arriving within a short horizon — available offline from the trace; for online realism, use a learned/observed arrival-rate estimate, not the future itself).
- Add an explicit **`is_preempt` / `is_backfill` action flag** to the feature vector (extend `FEATURE_DIM`, currently 54).
- Consider a second attention block over **nodes** (cluster topology), so placement decisions see fragmentation directly.

### 3.3 Reward (align with the metric; stop the makespan shell game)
Current shaping (`train_highload.py`) mixes heuristic bonuses (`placement_bonus` rewards *any* placement, which can reward starting long jobs — counterproductive). Replace with a **potential-based shaped reward** that is provably policy-invariant w.r.t. the true objective:
- Define potential `Φ(s) = −(expected total remaining flow time in system)`. Per-step reward `r = γΦ(s') − Φ(s)`. Potential-based shaping (Ng et al., 1999) leaves the optimal policy unchanged while giving dense signal — this directly targets mean JCT without ad-hoc bonuses.
- **Terminal term:** `−mean_JCT` (already partly present via `terminal_baseline_coef`), plus a **makespan penalty** `−λ·max(0, makespan_RL − makespan_SJFBSBF)` so the agent cannot win JCT by stretching makespan. Tune `λ` so the Pareto point dominates SJF-BSBF on *both* axes (or at least does not regress makespan).
- **Starvation guard:** small penalty proportional to max queue wait, to bound the tail.

### 3.4 Training pipeline
1. **Behavior-cloning warm-start** from an offline near-oracle (you have `sft_golden_trajectory.py` and `c_lora_sim/bc_pretrain.py` — reuse the pattern). Generate "golden" trajectories from the offline SRPT/MILP solver on training instances, BC the policy to imitate them. This gives the policy preemption/backfill behavior to fine-tune rather than discover from scratch.
2. **PPO fine-tune** on the real Philly trace with curriculum over load `k` (the `sample_k` curriculum in `train_highload.py` is a good template) — but the curriculum should *start* at the high-load target and use moderate load only for warm-up regularization.
3. **Hold out by trace segment, not just seed.** Train on one temporal slice of Philly, evaluate on a disjoint slice, to prove generalization rather than memorization of one 100-job sample.

---

## 4. Experimental plan to *credibly* demonstrate ≥10%

### 4.1 Bench harness
- Real Philly trace, `N` independent job-window samples (e.g. 30 windows of 100–200 jobs each), **paired**: every scheduler runs the identical job set per window.
- Schedulers compared: FIFO, SJF, **SJF-BSBF (the baseline)**, Tiresias, RL, and the offline bound.
- Metrics per window: mean JCT, p50/p90/p99 JCT, **makespan**, cluster utilization, #preemptions.

### 4.2 Statistics (this is what makes "10%" defensible)
- Report **paired** improvement `Δ = (JCT_SJFBSBF − JCT_RL)/JCT_SJFBSBF` per window.
- Report **mean Δ with 95% CI** (paired bootstrap or paired t-test). The claim is credible only if the **lower CI bound ≥ 10%**, not just the point estimate.
- Report the makespan delta distribution; require it to be ≤ 0 (non-regressing) at the chosen `λ`.

### 4.3 Acceptance criteria
The goal is met iff, at the declared operating point on the real trace:
1. mean-JCT improvement over SJF-BSBF has **95% CI lower bound ≥ 10%**, and
2. makespan does **not** regress (median makespan delta ≤ 0), and
3. p99 JCT does not regress by more than a small declared tolerance (no starvation), and
4. the gain is shown on a **held-out trace segment** (generalization).

---

## 5. Prioritized execution order

1. **Get the real Philly trace** → write `philly_trace.csv`. (Unblocks every claim.)
2. **Build the offline SRPT/MILP bound** → compute `gap(k)`, pick the operating point where gap ≥ ~15%. (Tells you if/where 10% is even reachable.)
3. **Add makespan to the reward + report** → kill the JCT/makespan shell game on the *existing* policy first; see where honest numbers land.
4. **Expand the action space** (preempt → backfill → placement). Re-train. This is the step expected to move high load from ~6% to ≥10%.
5. **BC warm-start from the offline oracle, then PPO curriculum** on the real trace.
6. **Run the paired, CI-based evaluation** against the acceptance criteria.

If after step 4 the high-load CI lower bound is still <10% while the offline gap says ≥15% is available, the bottleneck is policy/representation (revisit §3.2 topology attention and lookahead features), not the premise.

---

## 6. Risks / honesty notes
- **Synthetic-vs-real time model.** The Philly trace gives durations, not the `(alpha, beta, delta, msg_size)` of the analytical job model. `trace_loader._build_job` *invents* these to back out `num_iters` from duration. The interference model `ξ` is also synthetic (`PaperMeasuredInterference`). So even with the real trace, results are "real Philly *arrivals/sizes* under a modeled execution+interference layer." State this explicitly; do not over-claim hardware fidelity.
- **Preemption realism.** Real Philly jobs preempt with checkpoint cost and some are not preemptible. Model a non-zero checkpoint cost and a "preemptible" flag, or the preemption gains will be optimistic.
- **Determinism in eval.** `evaluate_load_scaling.py` uses `argmax`; keep eval deterministic and seeds fixed so the CI reflects trace variation, not sampling noise.
