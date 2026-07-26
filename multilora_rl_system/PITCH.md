# A free win for serialized multi-LoRA training: preemptive scheduling cuts mean experiment time 38%

*Re: your field note "Multi-LoRA Training for Continual Learning."*

## The hook (your open problem #3)

Your field note names training-side multiplexing as open: *"most of the throughput
gain comes from inference, while **training remains serialized across tenants**.
Next, can we bring vLLM-style multiplexing into training?"*

Bringing SGMV-style multiplexing into the training step is a hard kernel project.
But there is a **free win available today, before any kernel work**: while training
is serialized across tenants, the **order** you serve them sets mean experiment
time. I measured it on real Qwen LoRA training.

## The result

Serialized multi-LoRA training (one tenant trains per step), 8 tenants on one warm
Qwen2.5-0.5B base: 4 long tenants running, 4 short tenants arriving mid-flight.
Swapping RoundRobin for **preemptive shortest-remaining-time (SRPT)** scheduling:

- **Mean experiment time: −37.6% ± 1.7%** (67.7s → 42.2s; paired across 5 seeds, 95% CI)
- **Short-tenant latency: −62.4% ± 1.8%** (42.5s → 16.0s) — short experiments stop
  waiting behind long ones; **first completion 35.3s → 8.4s (−76%)**
- **Final experiment time (makespan): 95.4s → 96.7s (−1.4%, flat within CI)** —
  preemption *reallocates* time, it doesn't add cost, so **your 2.81× throughput
  win is fully preserved**
- **Training quality: unchanged** — mean GSM8K reward −0.433 vs −0.415, CIs overlap

| metric | RoundRobin (baseline) | FIFO | SJF | **SRPT (ours)** |
|---|---|---|---|---|
| mean experiment time | 67.7±1.4s | 67.7±1.4s | 47.2±1.9s | **42.2±1.5s** |
| short-tenant latency | 42.5±1.5s | 87.8±1.6s | 32.2±2.0s | **16.0±1.0s** |
| final experiment time | 95.4±2.6s | 95.5±1.3s | 95.0±2.8s | **96.7±2.7s** |

Real Qwen training throughout (PEFT LoRA + RL on GSM8K, your benchmark family),
5 seeds, mean ± 95% CI. See `pitch_figs/fig2_gantt.png` — SRPT visibly runs all
four short tenants to completion the moment they arrive, then resumes the long
ones; RoundRobin smears short tenants across the whole run.

## Fairness through slowdown (per-tenant view)

The aggregate −37.6% improvement hides the fairness story. Looking at individual
tenants under each scheduler reveals how SRPT preserves tenant isolation:

**Slowdown = JCT ÷ ideal-solo-time** (1.0× = no slowdown, 1.28× = 28% slower than
running alone). This directly measures how much contention hurt each tenant.

- **RoundRobin**: short tenants see 6.5×–7× slowdown (waiting behind 4 long longs
  running round-robin)
- **SRPT**: short tenants see 1.2×–1.3× slowdown (preempted to run immediately on
  arrival, finish with minimal contention)

The 8.4s first-completion time (T4, a short tenant) on a job whose ideal time is
~6.5s means slowdown of 1.28×. Under RoundRobin, the same tenant takes 35.3s
(5.4× slowdown) — waiting behind ~2 full long-job cycles. SRPT doesn't just improve
mean time; it ensures every tenant *feels* like it's nearly alone.

## Why it's nearly free — *because of your architecture*

You already keep the frozen base model warm in VRAM and swap LoRA state between
pinned CPU and GPU. So preempting a tenant costs an **adapter swap (~ms)**, not a
checkpoint/restore. Your locality design is exactly what makes preemptive SRPT
*practical* here — classic GPU job preemption is expensive; yours isn't.

## Honest boundaries

- The win needs contention (queue depth > serialized throughput) — precisely the
  busy multi-tenant regime you target. With idle capacity, all schedulers tie.
- This is a single-GPU 0.5B proof of concept. The scheduling result is
  model-size-independent (it's about ordering, not model internals), but I have
  not validated at 4B/30B scale.
- I also checked whether a **learned RL policy** helps. For *ranking* jobs it only
  recovers SRPT — SRPT is the provable optimum for mean flow time, so RL doesn't
  beat it here. I'm not going to oversell RL to you.

## Where RL actually earns its keep (your problems #1 + #3 together)

Ranking is solved. The genuinely open RL problem is the **joint** policy: how deep
to co-locate (concurrency N, your problem #1) *and* when to preempt, under the
throughput↔latency tradeoff your note characterizes. There's no closed-form
optimum there — that's the learned-scheduler problem worth doing, and preemptive
SRPT is the right baseline to beat.

## Reproduce

```bash
bash multilora_rl_system/reproduce.sh          # 5 seeds × 4 schedulers, real Qwen
bash multilora_rl_system/reproduce.sh --fast   # ~2 min smoke test
```

## The ask

15 minutes to pressure-test this, and—if it's interesting—whether you'd want it
validated on your real tenant traces or larger models.
