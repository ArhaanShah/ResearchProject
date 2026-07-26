# Deep Diagnosis & Step-by-Step Fix Guide: RL Scheduler vs SJF-BSBF

Companion to `RL_STRATEGY.md`. This document is **code-level**: every problem is traced to specific
files/lines, and every fix is given as concrete, implementable steps. Part C is the detailed RL fix.

---

## PART A — Deep diagnosis (root causes, traced to code)

### A1. The "Philly" results are synthetic (trace masquerade)
- `gpu_env/trace_loader.py:98` — `if not csv_path or not os.path.exists(csv_path): return _synthetic_trace(...)`.
- `philly_trace.csv` does not exist in the repo (verified). So `train_highload.py:292`, `evaluate_load_scaling.py:109`, and `sft_golden_trajectory.py:80` all silently train/eval on `_synthetic_trace()`.
- Even the synthetic generator's job *execution* parameters (`alpha/beta/delta/msg_size`) are invented in `_build_job`, and interference `ξ` is a fixed table (`interference_model.py:18-33`). **Impact:** no result currently supports a claim about the real Philly dataset.

### A2. The makespan inversion (the win is partly an illusion)
- Mechanism: the sim is event-driven on completion events (`env.py:242-258`). Mean JCT = `mean(completion − arrival)`. The RL policy lowers mean JCT by **front-loading short jobs** (it is rewarded toward SJF-like behavior), which pushes a few **large/long jobs to the back**, where they start late and *extend the makespan*.
- Evidence: in `results/gpu_rl/holdout_comparison.csv`, RL makespan > SJF-BSBF makespan on **every** seed (e.g. poisson seed 50000: RL 16562 vs SJF-BSBF 15106).
- Why it matters mathematically: mean JCT is dominated by the *many* short jobs, so starving a *few* long jobs barely moves the mean but inflates makespan and p99. A reviewer comparing makespan will reject the "win". **Any fix must constrain makespan (C6).**

### A3. The action-space is a strict *subset* of SJF-BSBF (the real ceiling)
Walk through `gpu_rl/candidate_builder.py:build_candidates`:
- It emits only **solo** placements (`:238-261`) and **share** placements gated by the *same* `algorithm2()` SJF-BSBF uses (`:276-305`).
- Placement is fixed: `_pick_consolidated` sorts `(node_id, gpu_id)` (`:189-190`) — no fragmentation choice.
- **No `PreemptDecision` is ever generated.** Yet the env fully supports preemption (`env.py:156 _preempt_job`) and Tiresias uses it (`tiresias.py:40`).
- Therefore at high/burst load, where the bottleneck is a long job holding GPUs while short jobs queue (head-of-line blocking), **the policy has no move SJF-BSBF lacks.** It can only reorder, and reordering gains saturate under saturation.
- Confirmation from your own work: `sft_golden_trajectory.py` reached only **+9.9% at k=0.6** and only via a hand-found stochastic seed (190058, temp 0.5) — i.e. the reordering-only ceiling is ~10%, brittle, non-generalizing.

### A4. Reward misalignment (`train_highload.py:169-252`)
- `placement_bonus = n_pending_before/total_jobs` (`:174`) rewards starting **any** job, including long ones — directly fights the mean-JCT objective.
- `job_size_bonus` (`:181`) is a hand-tuned SJF nudge, redundant with what the candidate views already encode.
- `sharing_bonus = 0.15` (`:189`) is an arbitrary constant that biases toward sharing regardless of benefit.
- The only term aligned with the true objective is the **terminal** `terminal_baseline_coef * (sjf_jct − avg_jct)` (`:248-250`) — but it is **sparse** (one scalar at episode end) and **high-variance** across different `k` samples, so PPO gets almost no usable gradient toward the actual metric.
- **Consequence:** the policy optimizes a proxy that is only loosely correlated with mean JCT. (Fix: replace with the exact flow-time reward, C1.)

### A5. BC golden trajectory is overfit
- `sft_golden_trajectory.py` clones a *single* trajectory until 100% memorization (`:133`) on a *single* 50-job sample at *one* `k`. This memorizes one path; it will not transfer to held-out job sets or other loads. Useful as a sanity check, not as a method.

### A6. Train/eval control-flow mismatch (latent bug)
There are **three different rollout loops** that are supposed to represent the same policy behavior but do not:
- `gpu_rl/ppo.py:run_policy_episode` (training): one action per `env.step(selected.to_env_action())`.
- `train_highload.py:run_policy_episode_philly` (training, Philly): **greedy inner while-loop** that repeatedly builds candidates and calls `env._start_job` directly, then `env.step({})`.
- `evaluate_load_scaling.py:run_rl_bsbf` and `diagnose_highload_deep.py` (eval): another greedy inner while-loop variant.
- These differ in *how many* placements happen per simulated event and in whether `env.step` advances time between placements. **The policy is trained under one control flow and evaluated under another** → systematic train/eval gap. (Fix: one shared rollout function, C5.)

---

## PART B — Fix plan (ordered, with done-criteria)

| Step | Action | File(s) | Done when |
|---|---|---|---|
| B1 | Acquire real Philly trace → `philly_trace.csv` | new `scripts/build_philly_csv.py` | `load_philly_trace` no longer hits the synthetic fallback; row count matches trace |
| B2 | Offline SRPT/MILP bound + `gap(k)` curve | new `bounds/offline_bound.py` | a plot of SJF-BSBF gap vs load; pick operating `k*` where gap ≥ 15% |
| B3 | Exact flow-time reward (replace shaping) | `gpu_rl/ppo.py`, `env.py` | training reward == −∫N(t)dt/scale; remove ad-hoc bonuses |
| B4 | Unify rollout loop (train == eval) | new `gpu_rl/rollout.py` | train and eval import the same function |
| B5 | Add preemption candidates + env dispatch | `candidate_builder.py`, `env.py` | policy can preempt; anti-thrash guard works |
| B6 | Add backfill + fragmentation-aware placement candidates | `candidate_builder.py` | candidate set is a strict superset of SJF-BSBF |
| B7 | Feature additions + `FEATURE_DIM` bump | `gpu_rl/__init__.py`, `candidate_builder.py` | new action flags + queue/topology features present |
| B8 | Makespan-constrained terminal reward | `gpu_rl/rollout.py` | makespan delta ≤ 0 on holdout |
| B9 | BC warm-start from SRPT oracle, then PPO curriculum | new `gpu_rl/bc_oracle.py`, `train_highload.py` | deterministic policy ≥ oracle-ish behavior pre-PPO |
| B10 | Paired, CI-based evaluation harness | new `eval/paired_eval.py` | 95% CI lower bound on improvement ≥ 10%, makespan not regressed |

---

## PART C — The RL fix, in full detail

This is the heart of the change. Do C1–C5 first (they fix correctness and the objective); C6–C8 push the
margin and make it robust.

### C1. Replace reward shaping with the EXACT flow-time reward

**Theory.** Minimizing mean JCT is *exactly equivalent* to minimizing total flow time, and total flow time
equals the time-integral of the number of jobs in the system:

```
Σ_i (C_i − A_i)  =  ∫ N(t) dt ,   where N(t) = #(arrived, not yet finished) = |pending| + |running|.
```

So the **dense, unbiased** per-step reward is: for a step that advances simulated time from `t` to `t'`,

```
r = −(t' − t) · N(t) / reward_scale
```

No bonuses, no hand-tuning. Summed over an episode it equals `−(total flow time)/scale`, i.e. the policy
is optimizing the real objective directly. This removes A4 entirely.

**Implementation.**
1. Make `env.step` return the time it advanced. In `gpu_env/env.py`, capture `t0 = self.wall_time` at the
   top of `step`, and at the end compute `dt = self.wall_time − t0`; return it (e.g. add to the obs dict as
   `obs["dt"]`, or return a 4-tuple). Keep backward-compat by stashing on the obs dict to avoid touching all
   callers.
2. In the rollout (C5), the per-decision reward is the flow-time cost accrued **during the `env.step` that
   follows that decision**:
   ```python
   n_in_system = len(obs["pending_jobs"]) + len(obs["running_jobs"])
   next_obs, _, done = env.step(action)
   dt = next_obs["dt"]
   reward = -(dt * n_in_system) / reward_scale
   ```
3. Delete `placement_bonus`, `job_size_bonus`, `sharing_bonus`, `wait_penalty` from
   `train_highload.py:run_policy_episode_philly`. Keep an optional **small** makespan terminal term (C6).

**Why this also fixes value learning:** the critic now regresses a return that is a clean monotone function
of queue occupancy, far lower variance than the old sparse terminal signal, so GAE advantages become
informative.

### C2. Add PREEMPTION candidates (the decisive capability)

This is what lets the policy approximate **SRPT** (optimal for mean flow time) and break head-of-line
blocking at high load.

In `gpu_rl/candidate_builder.py`, after the solo/share loops, add preempt candidates. Import
`PreemptDecision` from `gpu_env.sjf_bsbf`. Add a helper and emit candidates:

```python
from gpu_env.sjf_bsbf import PreemptDecision  # add to imports

# ... inside build_candidates, after the share loop, still inside `for view in views:` is NOT needed —
# build preempt candidates once (view-independent). Place after the per-view loops:

def _preempt_candidates(obs, feature_mode):
    cands = []
    pending = list(obs["pending_jobs"])
    running = list(obs["running_jobs"])
    cluster = obs["cluster"]
    if not pending or not running:
        return cands
    # shortest pending job (the one SRPT would want to admit)
    shortest = min(pending, key=lambda j: j.remaining_solo_time())
    free = len(cluster.free_gpus)
    for r in running:
        # Anti-thrash guard: cap how many times a job may be preempted.
        if getattr(r, "preempt_count", 0) >= 2:
            continue
        # SRPT swap gate: only worth preempting if evicting r frees enough GPUs to
        # admit `shortest`, AND shortest is meaningfully shorter than r's remaining time.
        if free + r.num_gpus < shortest.num_gpus:
            continue
        if shortest.remaining_solo_time() >= 0.5 * r.remaining_solo_time():
            continue  # not a clear SRPT win; let solo/wait handle it
        feats = _features(
            obs, r, None,
            action_flags=[0.0, 0.0, 0.0, 1.0],   # NOTE: 4-wide now (solo, share, wait, preempt) — see C4
            theorem_jct=r.remaining_solo_time(),
            view="sjf", feature_mode=feature_mode,
        )
        cands.append(CandidateAction(kind="preempt", job_id=r.job_id,
                                     decision=PreemptDecision(job_id=r.job_id),
                                     features=feats, view="sjf"))
    return cands

# then, before the wait/dedupe block:
candidates.extend(_preempt_candidates(obs, feature_mode))
```

**Anti-thrashing:** add `preempt_count: int = 0` to `DDLJob` (`gpu_env/job.py`) and increment it in
`env._preempt_job` (`gpu_env/env.py:156`), e.g. `job.preempt_count = getattr(job, "preempt_count", 0) + 1`.
Without this guard the policy can oscillate (preempt→admit→preempt) and stall.

**Checkpoint cost (realism):** real preemption costs a checkpoint/restart. In `env._preempt_job`, when the
job restarts later it currently resumes from `iters_completed` for free. Add a small penalty by rolling back
a few iterations or adding a fixed delay before it can be rescheduled. Without a cost, preemption gains are
optimistic and reviewers will object.

### C3. Make the rollout/`env.step` dispatch preemption

The RL path bypasses `_apply_scheduler`, and `env.step`'s dict branch (`env.py:204-211`) only knows how to
*start pending jobs* — it ignores `PreemptDecision`. Fix `env.step` so a dict action can preempt:

```python
if isinstance(action, dict):
    for job_id, decision in action.items():
        if isinstance(decision, PreemptDecision):
            running = next((j for j in self.running_jobs if j.job_id == job_id), None)
            if running is not None:
                self._preempt_job(running)
            continue
        job = next((c for c in self.pending_jobs if c.job_id == job_id), None)
        if job is None:
            continue
        self.pending_jobs.remove(job)
        self._start_job(job, decision)
```
(Import `PreemptDecision` at top of `env.py` — it already imports it on line 10.)

In the rollout, a `preempt` candidate's `to_env_action()` returns `{running_job_id: PreemptDecision}`. After a
preempt, **do not** immediately treat it as a placement; loop again to build fresh candidates so the freed
GPUs are now offered as solo placements for the short job.

### C4. Feature vector changes (and checkpoint compatibility)

- Action flags go from 3-wide `[solo, share, wait]` to **4-wide** `[solo, share, wait, preempt]`. Update
  every `_features(...)` call site in `candidate_builder.py` (the `[1.0,0.0,0.0]` → `[1.0,0.0,0.0,0.0]`, etc.).
- Add per-candidate features that the new actions need (in `_features` or `_job_features`):
  - `remaining_time_ratio` = job remaining / mean pending remaining (SRPT signal),
  - `preempt_count` (normalized),
  - **post-action contiguous free block** per node (for fragmentation-aware placement, C/B6),
  - **near-future arrival pressure**: count/sum-GPUs of jobs arriving within a short horizon. Offline this is
    knowable; for an online-honest version, feed a *running estimate* of arrival rate, not the actual future.
- Bump `FEATURE_DIM` in `gpu_rl/__init__.py` (currently 54) by the number added. **Important:** old
  checkpoints (`best_deep.pt`, etc.) were trained at dim 54 and will **not** load into the new net — start
  fresh or write a small state-dict surgery to pad the input layer. Document the new dim in the checkpoint.

### C5. Unify the rollout loop (kill the train/eval mismatch, A6)

Create `gpu_rl/rollout.py` with one function used by **both** training and evaluation:

```python
def run_episode(policy, env, *, deterministic, collect, reward_scale=1000.0, device=None,
                candidate_mode="expanded", feature_mode="expanded", max_steps=20000):
    obs = env.observe(); done = False; steps = []
    while not done and len(steps) < max_steps:
        cands = build_candidates(obs, env.interference_model, candidate_mode, feature_mode)
        if not cands:
            obs, _, done = env.step({}); continue
        feats = torch.as_tensor(candidate_feature_matrix(cands), dtype=torch.float32, device=device)
        with torch.no_grad():
            a, logp, v, _ = policy.act(feats, deterministic=deterministic)
        cand = cands[int(a.item())]
        n_in_system = len(obs["pending_jobs"]) + len(obs["running_jobs"])
        next_obs, _, done = env.step(cand.to_env_action())   # one action per step — SAME for train & eval
        dt = next_obs.get("dt", 0.0)
        reward = -(dt * n_in_system) / max(1.0, reward_scale)
        if collect:
            steps.append(RolloutStep(feats.cpu().numpy(), int(a.item()), float(logp), float(v), reward, done))
        obs = next_obs
    return steps, summarize_env(env), env
```

Replace `ppo.py:run_policy_episode`, `train_highload.py:run_policy_episode_philly`,
`evaluate_load_scaling.py:run_rl_bsbf`, and the diagnose script to all call `run_episode`. One control flow,
trained == evaluated.

> Note: switching to "one action per `env.step`" means each placement is followed by a (possibly zero-`dt`)
> step. That is correct and keeps the flow-time reward exact; the prior greedy inner-loop conflated multiple
> placements into one reward attribution.

### C6. Makespan-constrained terminal reward

Add to the terminal step in `run_episode` (only when `collect` and a baseline makespan is supplied):
```python
makespan_pen = lam * max(0.0, env_makespan - sjf_bsbf_makespan) / reward_scale
steps[-1].reward -= makespan_pen
```
Start `lam` small (e.g. 0.5) and increase until the **median makespan delta on holdout ≤ 0**. This converts
the win from "lower mean JCT, worse makespan" into a Pareto improvement.

### C7. BC warm-start from an SRPT *oracle* (not a lucky seed)

Replace `sft_golden_trajectory.py`'s single-seed memorization with imitation of a principled offline policy:
1. Implement an offline **SRPT-preemptive** scheduler (clairvoyant: it knows true remaining times — it is an
   oracle, used only to generate demonstrations). It will naturally use preempt/backfill candidates.
2. For each of many training job-windows and loads, roll the oracle out *through the same candidate
   interface* (it picks, among the generated candidates, the one matching its SRPT decision), recording
   `(feature_matrix, chosen_index)` pairs.
3. BC the policy on this multi-window dataset with cross-entropy (like `sft_golden_trajectory.py:118` but over
   the diverse dataset, no memorization-to-100%). This gives the policy sensible preempt/backfill behavior to
   *start* from.
4. Then PPO-fine-tune with C1's reward + C6's makespan term, curriculum over load (`train_highload.sample_k`
   is a good template, but bias the curriculum toward the high-load `k*` chosen in B2).

### C8. PPO stability fixes

- **Value baseline per variable-sized candidate set:** the critic pools over candidates
  (`policy.py:116`). With preempt candidates the set size varies more; keep the mean+max pooling but consider
  masking/normalizing by set size so the value scale is stable.
- **Advantage normalization across mixed-`k` batches:** `compute_returns_advantages` normalizes per call
  (`ppo.py:146`). When a batch mixes episodes from very different loads, normalize **per episode** before
  concatenating, or returns from high-load (large negative) episodes will dominate and bias updates.
- **Entropy:** with a larger action set, keep `entropy_coef ≥ 0.01` early to ensure the preempt action is
  explored, then anneal.
- **LR:** `train_highload.py:335` uses `1e-5` (good for fine-tuning a pretrained net). After the action-space
  change you are effectively re-training the head — use `1e-4` initially, then drop.

---

## PART D — How to know it worked (acceptance)

Run `eval/paired_eval.py` (B10) on a **held-out** Philly segment, `N ≥ 30` paired windows at `k*`:
1. mean-JCT improvement vs SJF-BSBF, **95% CI lower bound ≥ 10%** (paired bootstrap), AND
2. **median makespan delta ≤ 0**, AND
3. p99 JCT not worse by more than a small declared tolerance, AND
4. all of the above hold on a trace segment disjoint from training.

If the offline `gap(k*)` from B2 is ≥ 15% but the policy still can't clear 10% after C1–C7, the bottleneck is
representation (revisit C4 topology/lookahead features), not the premise.
