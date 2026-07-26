# Pitch benchmark — 5 seeds, real Qwen2.5-0.5B

Serialized multi-LoRA training (one tenant/step). 4 long tenants +
4 short tenants arriving mid-flight. Mean ± 95% CI across seeds.

| metric | RoundRobin (their baseline) | FIFO | SJF (non-preempt) | SRPT (preemptive, ours) |
|---|---|---|---|---|
| mean experiment time | 67.7±1.4s | 67.7±1.4s | 47.2±1.9s | 42.2±1.5s |
| short-tenant latency | 42.5±1.5s | 87.8±1.6s | 32.2±2.0s | 16.0±1.0s |
| long-tenant latency | 92.9±2.3s | 47.6±1.3s | 62.2±2.1s | 68.5±2.4s |
| first completion | 35.3±1.5s | 20.0±1.3s | 19.6±1.6s | 8.4±0.5s |
| final experiment time | 95.4±2.6s | 95.5±1.3s | 95.0±2.8s | 96.7±2.7s |
| mean reward | -0.4±0.1 | -0.4±0.1 | -0.4±0.1 | -0.4±0.1 |

## Headline (SRPT vs RoundRobin, paired across seeds)

- **Mean experiment time: +37.6% ± 1.7%** (lower is better → reduction).
- **Short-tenant latency: +62.4% ± 1.8%**.
- Final experiment time (makespan): 95.4s → 96.7s (-1.4%, ~flat — preemption *reallocates*, adds no cost).
- Mean reward parity: RoundRobin -0.433 vs SRPT -0.415 (training quality preserved).
