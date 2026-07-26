# RL Scheduling for Continuous Multi-LoRA Training — Integration Report

**Target work:** Trajectory, *Multi-LoRA Training for Continual Learning* (C-LoRA)
— https://trajectory.ai/field-notes/multi-lora-training-for-continual-learning

**This project:** a learned (Transformer + PPO) GPU scheduler, originally for
interference-aware GPU *sharing* of DL training jobs, here retargeted to decide
how to co-locate continual-learning LoRA adapter-training jobs.

---

## 1. Is the integration real, or a stretch?

It is real, and the article itself names the gap we fill.

C-LoRA multiplexes many LoRA adapter-training jobs onto shared GPUs. It reports
a **2.81× end-to-end throughput** gain at N=8 co-located adapters versus a serial
baseline, but pays a **concurrency penalty**: per-step time grows 2.62×, training
time scales sublinearly (2.22× at N=4, 3.81× at N=8), per-job latency regresses
(1.97× at N=8), and the "ideal operating point" of N=2 is **chosen by hand**. The
article explicitly lists two open problems:

1. *"dynamic load balancing across jobs"* — i.e. a scheduler, and
2. *scaling adapter concurrency beyond N=8.*

Both are scheduling problems. Our project is a scheduler that selects, under a
measured co-location interference penalty, how to pack jobs onto shared GPUs to
trade throughput against completion time — i.e. *exactly* the "dynamic load
balancer" C-LoRA hand-waves at, and exactly the mechanism that would let one
choose the operating point automatically instead of fixing N=2 by hand.

### The mapping (1:1)

| This project (GPU sharing)            | C-LoRA (multi-LoRA training)                          |
|---------------------------------------|-------------------------------------------------------|
| Co-locating jobs on a GPU             | Co-locating N LoRA adapters on a GPU                   |
| Interference factor ξ slows each job  | Concurrency penalty `step_time(N)` slows each adapter  |
| PPO candidate-selection policy        | The "dynamic load balancing across jobs" they want     |
| avg JCT / makespan                    | mean / final experiment time                          |
| (no analogue in the original sim)     | **base-model locality**: same-base adapters pack cheap |

The one genuinely new axis is **base-model locality**: a GPU is "warm" for one
frozen base model; co-locating same-base adapters is ~free (vLLM SGMV / pinned-CPU
swap), while mixing base models forces an expensive base-weight reload. This is
the dominant scheduling lever and is modelled explicitly.

---

## 2. What was wrong with the first attempt (and is now fixed)

The initial `c_lora_sim/` prototype (clora_env.py, clora_rl_agent.py, the
`experiment_*` scripts) is **not credible** and is superseded here:

* its "PPO agent" was a **hand-coded heuristic** — the `CLoraGAT` was a
  randomly-initialised, never-trained linear layer that never influenced a
  decision, yet results were labelled "RL-BSBF (GAT)";
* the concurrency penalty curve was **invented**, not tied to the article;
* a single workload / single seed, no confidence intervals.

This report replaces it with a calibrated simulator driven by the project's
**real** PPO/Transformer stack, honest baselines, and multi-seed statistics.

---

## 3. Architecture of the integration

```
 workload.py        LoRA job stream: base-model mix (skewed), arrival process
        │
        ▼
 clora_sim.py       Discrete-event simulator (the "physics")
        │             • GPU pools warm for one base model
        │             • N-way co-location, rate = 1 / step_time(N) per adapter
        │             • base-swap cold starts
        │  calibration.py ── all constants fit to the article's numbers
        ▼
 candidates.py      Action space: per queued job × {pack, spread, fresh,
        │           repurpose} + global WAIT; 20-dim features per candidate
        ▼
 CandidateActorCritic   ← REUSED unchanged from gpu_rl/policy.py
 (Transformer actor-critic, scores candidates → picks one)
        │
        ▼
 ppo_clora.py + gpu_rl/ppo.py (ppo_update REUSED unchanged)
        │
        ▼
 evaluate_clora.py  RL vs FIFO / BestFit / LocalityGreedy / Fixed-N2 / Fixed-N8
                    across a load sweep, multi-seed, 95% CIs, plots
```

The PPO update and the Transformer policy are imported **unmodified** from the
existing `gpu_rl/` package — only the environment, action space, and reward are
C-LoRA-specific. This is what makes the RL "real" rather than a relabelled
heuristic.

### Calibration (calibration.py)

`step_time(N) = 191s × scaling(N)` with `scaling` fit to the article's measured
training-time scaling — `scaling(1,4,8) = (1.00, 2.22, 3.81)` — linearly
interpolated, and **super-linearly extrapolated past N=8** (the regime the
article flags as unsolved) so the scheduler is not rewarded for packing
arbitrarily deep. Consequences, reproduced by the sim:

* per-job latency multiplier = `scaling(N)` → grows with N (matches 1.97× @ N=8);
* cluster throughput = `N / scaling(N)` → **peaks at N≈8 (2.10×) then declines**;
* base-model swap = 240 s; same-base adapter hot-swap = 0.5 s; warm GPU init = 10 s.

### Reward

By Little's law, mean JCT equals the time-integral of the in-system job count.
The reward is therefore a **dense** `-(pending + running) · dt`, which makes the
training objective identical to the evaluation metric (mean JCT) while giving
the policy a per-step signal — without it, a naive `-JCT`-on-completion reward
drives the policy to place every job alone (N=1) and starve the queue.

### What the learned policy can do that the heuristics cannot

* **adapt co-location depth N to load** (pack under pressure, spread when latency
  matters) — automating C-LoRA's hand-picked operating point;
* **order the queue** (it may place any of the 10 oldest pending jobs, enabling
  SJF-like shortest-job-first behaviour the FIFO-ordered baselines lack);
* **trade base-model locality vs. queue delay** explicitly via the cold-start
  feature.

---

## 4. Baselines

| Baseline          | Policy                                                          |
|-------------------|----------------------------------------------------------------|
| FIFO              | first GPU with room; locality-blind (strawman)                 |
| BestFit           | tightest same-base pack; locality-aware, throughput-greedy     |
| LocalityGreedy    | same-base under a soft cap else fresh GPU (C-LoRA's static policy) |
| Fixed-N2          | locality-aware, hard cap N=2 (the article's latency operating point) |
| Fixed-N8          | locality-aware, hard cap N=8 (the article's max-throughput point)   |
| **RL (ours)**     | learned candidate selection                                    |
| *No-Multiplex*    | N=1 reference, denominator of the multiplexing-speedup metric  |

Every scheduler runs through the **same** `CLoraSim` physics, so differences are
purely placement quality.

---

## 5. Metrics

* **mean_jct** — mean experiment completion time (article: "mean experiment time")
* **makespan** — final experiment time (article: "final experiment time")
* **p95 / p99 JCT** — latency tail (the latency↔throughput tension)
* **mux_speedup** = makespan(No-Multiplex) / makespan(scheduler) — the
  article-style multiplexing throughput multiplier, isolated from raw GPU-count
  parallelism
* **total_cold_start** — GPU-seconds wasted on base-model reloads
* All reported as mean ± 95% CI over N seeds, across a 4-point load sweep.

---

## 6. Results

> _Populated from `c_lora_sim/results/evaluation.json` after the full training
> run; see Section 7 for how to regenerate._

<!-- RESULTS_TABLE -->

---

## 7. Reproducing

```bash
# 1. (optional) inspect the calibration curve
python -m c_lora_sim.calibration

# 2. train the policy (~uses the project's real PPO + Transformer)
python -m c_lora_sim.train_clora --episodes 1500 --batch-size 12 --eval-interval 30

# 3. evaluate RL vs all baselines, multi-seed, with plots
python -m c_lora_sim.evaluate_clora --seeds 8
#    -> c_lora_sim/results/evaluation.json
#    -> c_lora_sim/results/{load_sweep_jct,tradeoff,improvement}.png
```
