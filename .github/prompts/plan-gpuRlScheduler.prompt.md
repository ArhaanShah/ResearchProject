## Plan: Improve RL Scheduler to Surpass SJF-BSBF

The current PPO policy is handicapped by a narrow action space, and a shallow candidate scorer. The best path to beating SJF-BSBF is not just hyperparameter tuning; it is to make the policy see more of the queue state, let it choose among more scheduling strategies, and train it with denser feedback so it can learn tradeoffs SJF-BSBF hardcodes. Recommended approach: keep the theorem-safe environment, but upgrade the policy to a richer ranking-and-selection model with better state features before considering a larger redesign.

**Steps**
1. Expand the state representation in `gpu_rl/candidate_builder.py` and `gpu_rl/ppo.py` to include queue-shape and fragmentation features, not just one job and one partner. Add summaries such as pending-job remaining-time statistics, job-age statistics, cluster fragmentation, and per-node utilization so the policy can reason about global scheduling pressure.
2. Deepen `gpu_rl/policy.py` from the current 2-layer MLP into a stronger scorer with normalization and residual depth. Keep the candidate-wise actor interface, but make the encoder substantially more expressive so the policy can model non-linear interactions between queue state, job state, and partner state.
4. Broaden the candidate set in `gpu_rl/candidate_builder.py` so the policy can compare multiple scheduling views instead of only the current remaining-solo-time ordering. Add alternative ranking heuristics such as arrival order, job-age order, and estimated JCT order, then let the policy choose among them or their derived candidates.
5. Add an ablation-friendly training schedule in `gpu_rl/train.py` and `gpu_rl/ppo.py` so the new architecture can be validated incrementally. Train and evaluate in stages: baseline only, feature expansion only, then candidate-space expansion.

**Relevant files**
- `gpu_rl/candidate_builder.py` — current candidate generation, feature extraction, and action construction.
- `gpu_rl/policy.py` — current shallow actor-critic network that scores candidates.
- `gpu_rl/ppo.py` — rollout loop, reward handling, environment construction, and evaluation path.
- `gpu_rl/train.py` — training loop, evaluation cadence, and checkpointing.
- `gpu_env/sjf_bsbf.py` — baseline heuristic behavior to preserve as a comparison target.
- `gpu_env/theorem1.py` — theorem-driven batch-size selection logic used by candidate generation.

**Verification**
1. Run a controlled A/B evaluation on the same seeds against SJF-BSBF and Pollux with `gpu_rl/evaluate.py` or `gpu_rl/compare_holdout.py`, comparing average JCT, makespan, and jobs finished.
2. Track training curves from `results/gpu_rl/training_metrics.csv` to confirm the new state and reward signal reduce variance and improve eval JCT over time.
3. Run ablations after each stage so the gain from each change is isolated: features only, architecture only, then candidate-space expansion.
4. Require the final policy to beat SJF-BSBF by a meaningful margin on both immediate and Poisson arrivals before treating the change as successful.

**Decisions**
- Preserve theorem-safe candidate construction and the BSBF feasibility checks; the goal is to make the learned policy smarter, not to weaken correctness constraints.
- Prioritize low-risk additive improvements first because the current policy is already close in Poisson workloads but far behind on immediate arrivals.
- Avoid a full GNN rewrite until the stronger MLP-plus-features baseline has been tested, because that is the cheapest way to determine whether the bottleneck is representation or search.

**Further Considerations**
1. Preferred first implementation slice: Feature expansion is the safest starting point.
3. If you want a smaller-risk path, keep the action space intact and focus on richer features first.
