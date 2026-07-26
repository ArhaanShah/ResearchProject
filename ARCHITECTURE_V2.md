# GPU Scheduling RL: V2 Architecture (CLORA-style)

## Overview

This is a complete redesign of the RL scheduling policy, based on the successful CLORA approach that beat baselines on LLM serving workloads.

**Key insight:** Instead of ranking 15 generic candidates, use a graph-aware policy that makes explicit decisions: place job X, preempt job Y, or wait.

## Architecture Components

### 1. JobGraphEncoder (gpu_rl/policy_v2.py)
Graph neural network that encodes job dependencies:
- Nodes: pending/running jobs
- Edges: jobs with same model or similar GPU requirements
- Output: embeddings that capture job relationships

**Why it works:**
- Encodes domain knowledge (co-location, SRPT principles)
- Much simpler than Transformer over 15 candidates
- Learns what jobs can/should be scheduled together

### 2. SchedulingPolicy (gpu_rl/policy_v2.py)
Three decision heads:

```
Input: pending_jobs, running_jobs
  ↓
JobGraphEncoder
  ↓
  ├─→ PlacementHead: which pending job to place? [score per job]
  ├─→ PreemptionHead: which running job to preempt? [score per job]
  └─→ WaitValue: do nothing (always available)
  ↓
Select action with highest value
  ↓
Output: (action_type, pending_idx, preempt_idx)
```

**Actions:**
- `"place"`: place pending_jobs[pending_idx] (if GPUs available)
- `"preempt"`: preempt running_jobs[preempt_idx] (SRPT-gated)
- `"wait"`: advance time, accumulate flow-time cost

**Why this is better than v1:**
- Tiny action space (3 choices vs ranking 15)
- Clear credit attribution (each action has explicit value)
- Policy learns: "is placement better than preemption better than waiting?"
- No candidate deduplication bugs

### 3. BC Warm-start (gpu_rl/bc_expert.py)
Behavior cloning from SJF-BSBF:
1. Collect SJF-BSBF trajectories
2. Train policy to imitate SJF placement decisions
3. Initialize PPO from this checkpoint

**Why it works:**
- Policy starts "reasonable" (at least as good as SJF baseline)
- PPO can then learn preemption and refinements
- Prevents random initialization collapse

### 4. Rollout (gpu_rl/rollout_v2.py)
Unified episode runner:
- Policy selects action
- If action succeeds (placement/preemption): reward=0, loop
- If action fails or is "wait": advance time, reward=-cost
- Accumulate flow-time cost as negative reward

**Reward structure:**
- Per-step: `-N(t) * dt / reward_scale` (exact flow-time)
- Terminal: `-mean_JCT / reward_scale` (final JCT signal)
- No ad-hoc bonuses

### 5. Training (train_v2.py)
PPO training with curriculum:

```python
# Load BC checkpoint (warm-start)
policy.load_state_dict(bc_checkpoint)

# Curriculum over load factors
for episode in range(1, num_episodes):
    k = sample_k(episode)  # 0.3 to 1.5 (utilization)
    env = make_env(base_jobs, k)
    
    # Collect rollout
    steps = run_episode(policy, env, deterministic=False)
    
    # PPO update every batch
    ppo_update(policy, optimizer, steps)
    
    # Evaluate on high-load (k=0.6)
    if episode % 20 == 0:
        eval_jct = evaluate(policy, k=0.6)
        print(f"k=0.6: {eval_jct:.1f}s ({improvement}%)")
```

**Curriculum schedule:**
- Episodes 1-150: k ∈ [0.6, 0.8, 1.0] (target + lower)
- Episodes 151-300: k ∈ [0.6, 0.8, 1.0, 1.2] (more variation)
- Episodes 301+: k ∈ [0.3, 0.6, 0.8, 1.0, 1.2, 1.5] (all regimes)

Focuses training on high-load (0.6) where preemption matters most.

## Quick Start

```bash
# 1. Train BC expert (imitate SJF-BSBF)
python -m gpu_rl.bc_expert

# 2. Train RL policy with PPO (warm-started from BC)
python train_v2.py

# Expected results:
#   - Initial RL: ~-11% (worse than SJF)
#   - After 50 eps: ~-6% (improving)
#   - After 150 eps: ≥-2% (approaching SJF)
#   - After 200 eps: ≥0% (beating SJF, with preemption)
```

## Why This Beats V1

| Aspect | V1 (Transformer ranking) | V2 (Direct decisions) |
|--------|---|---|
| **Action space** | 15 candidates | 3 decision types |
| **Encoder** | Generic Transformer | Domain-aware GNN |
| **Credit attribution** | Diluted across 15 candidates | Direct per-action |
| **Exploration** | Random softmax over all | Learned value per action |
| **Convergence** | Loss 35 (stuck) | Loss should drop to <5 |
| **Preemption learning** | Lost in candidate noise | Explicit head, clear signal |
| **Warm-start** | Random init → random actions | BC init → SJF baseline |

## Expected Performance

**Target:** ≥10% JCT reduction at k=0.6 (high-load)

**Projected trajectory:**
- Initial (random): -11% to -15% (worse than SJF)
- Ep 50-100: -5% to 0% (learning SJF behavior from BC)
- Ep 150-200: 0% to +5% (learning preemption)
- Ep 300+: +10%+ (converged, with preemption mastery)

**Key milestones:**
- If loss drops below 10 by Ep 50: training is working
- If k=0.6 improves from -11% to 0% by Ep 100: BC + PPO is on track
- If k=0.6 reaches +5% by Ep 150: preemption learning has started

## Files

- `gpu_rl/policy_v2.py`: SchedulingPolicy with GNN encoder
- `gpu_rl/bc_expert.py`: BC expert training
- `gpu_rl/rollout_v2.py`: Unified rollout runner
- `train_v2.py`: Main training loop with curriculum

## Differences from CLORA

CLORA optimized for LLM serving (co-location, batch sizes). We adapt it for GPU scheduling with:
- Job preemption (not just co-location)
- SRPT-motivated preemption gating
- Flow-time reward (JCT minimization)
- Cluster fragmentation awareness

Same core principles:
1. Domain-aware encoder (GNN with problem structure)
2. Simple action space (direct decisions, not ranking)
3. BC warm-start from heuristic
4. PPO fine-tuning
5. Curriculum over regimes

## Debugging Tips

If training doesn't improve:

1. **Loss not dropping**: Check BC checkpoint loaded correctly
   ```bash
   python -c "import torch; c=torch.load('models/gpu_rl/bc_expert_init.pt'); print(c.keys())"
   ```

2. **Preemption not used**: Check SRPT gate in policy.select_action()
   - Gate: `shortest_pending.remaining < 0.5 * running.remaining`
   - If no running jobs meet this, no preemption is offered

3. **JCT not improving**: Tune curriculum schedule in `sample_k()`
   - If stuck below 0%, increase P(k=0.6) to focus on target regime
   - If loss too high, reduce learning rate (1e-4 → 5e-5)

4. **Diverging**: Check reward scale (1000.0)
   - Typical JCT is 2000-3000s, so reward is -2 to -3
   - Per-step cost is ~1-10 (depends on N and dt)

## References

- CLORA paper: concepts from C-LoRA scheduling (co-location, graph encoding)
- RL_STRATEGY.md: high-level design principles for preemption at high load
- Previous runs: gpu_rl/rollout.py (exact flow-time reward formulation)
