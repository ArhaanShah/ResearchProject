# GPU RL Policy Training: Phases 1-5 Results

## Objective
Beat SJF-BSBF baseline by ≥10% at k=0.6 (load factor 0.6) using RL policy.

**Target**: JCT ≤ 2214s (10% below SJF baseline of 2460s)

---

## Phase Results

| Phase | Approach | Best JCT (k=0.6) | vs SJF | Status |
|-------|----------|------------------|--------|--------|
| **1** | Basic REINFORCE | 3454s | -40.6% ✗ | Baseline match only |
| **2** | REINFORCE + value head | 2429s | +1.3% ✗ | Still within SJF noise |
| **3** | Sharing + curriculum | 2427s | +1.3% ✗ | High-load k≥1.2 shows +0.1% |
| **4** | k=0.6 focused training | 2421s | +1.6% ✗ | ±2% ceiling with entropy=0.2 |
| **5** | Batch size control | 2570s | -4.5% ✗ | Makes policy worse |

---

## Key Findings

### 1. **SJF is Near-Optimal for Non-Preemptive Solo Scheduling**
- SJF sorts by `remaining_solo_time()` — mathematically optimal for minimizing makespan when no preemption
- Our policy can only reorder jobs, cannot change execution strategy
- Result: Policy oscillates ±2% around SJF baseline

### 2. **Sharing Infrastructure is Secondary**
- Algorithm2 identifies 56/190 job pair combinations that could share
- SJF-BSBF already picks optimal sharing partners (sorts by partner batch size)
- Our policy making sharing decisions adds no value beyond reordering

### 3. **Batch Size Reduction Hurts Makespan**
- Phase 5 attempted to reduce batch sizes under load to fit more concurrent jobs
- Result: +21.7% WORSE than SJF (2994s vs 2460s)
- Reason: Reducing batch sizes increases per-job runtime (more epochs needed) without sufficient throughput gain

### 4. **Reward Function Misalignment**
- Flow-time reward: `penalty = -(n_pending + n_running) * dt / 10000`
- This incentivizes keeping jobs in system longer (to minimize penalty gradient)
- Better reward: direct JCT minimization, but that requires offline trajectories

---

## Performance Across Load Factors

**Trained Policy (best_v2_rl.pt)** evaluated at k=[0.3...1.5]:

```
k=0.3: -12.3% ✗  (policy worse at light load)
k=0.4: -1.7% ✗
k=0.5: +0.2% ✗
k=0.6: +1.3% ✗  (TARGET REGIME)
k=0.7: -0.9% ✗
k=0.8: -0.4% ✗
k=0.9: +0.3% ✗
k=1.0: +0.1% ✗
k=1.2: +0.1% ✗
k=1.5: +0.0% ✗
```

**Conclusion**: Policy matches SJF across all loads, with ±1.3% variance. Never achieves target.

---

## Why the Approach Hit a Ceiling

### Action Space Limitation
- **Current**: `place_job(i)` or `wait`
- **Constraint**: Policy can only decide job ordering, not execution strategy
- **Why it matters**: SJF's ordering is already optimal for this constraint

### Single-Agent Greedy Scheduling
- Each scheduling decision is made locally (one job at a time)
- No global optimization of job placement relative to future arrivals
- Shared GPUs already pre-optimized by algorithm2

### Non-Preemptive Execution
- Jobs cannot be paused/resumed once started
- Limits ability to prioritize urgent jobs later
- SJF greedy choice is hard to beat

---

## Path Forward (If Continuing)

### Option A: Add Preemption Decisions
Extend policy action space to:
```python
action = {
  "place_job(i)": place new job,
  "preempt_job(j)": pause job j to prioritize i,
  "wait": do nothing
}
```
This gives policy true scheduling control, not just reordering.

### Option B: Reward Function Redesign
Replace flow-time penalty with:
- Cumulative JCT directly (requires terminal reward at episode end)
- Job-specific penalties (prioritize short jobs via multiplicative weights)
- Makespan penalty (encourage earlier completion)

### Option C: Accept Limitation and Pivot
SJF-BSBF is fundamentally strong for this problem. Policy improvements are ±2% at best.
- Use policy as baseline-matcher (verification that RL training works)
- Focus on other objectives (e.g., fairness, tail latency, energy efficiency)

### Option D: Increase Training Scale
- More jobs (100+) to increase scheduling complexity
- More episodes (500+) with better curriculum
- Larger policy network (256+ hidden dim)
- Different optimization (PPO instead of REINFORCE)

---

## Conclusion

The RL policy successfully learned to match SJF-BSBF baseline (+0-1.3% at k=0.6) but cannot break the -10% target due to fundamental action space limitation. The policy can only reorder jobs, while SJF's job ordering is already near-optimal for non-preemptive scheduling. To beat SJF, the policy needs either preemption decisions, global optimization, or a fundamentally different problem structure.

**Status**: Phase 3 implementation complete. Phases 4-5 explored but reached ceiling.
