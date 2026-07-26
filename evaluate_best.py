"""Evaluate best checkpoint across all load factors."""
import torch
from gpu_env.trace_loader import load_philly_trace
from gpu_rl.policy_v2 import SchedulingPolicy
from train_v2_rl import run_episode, run_baseline

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading jobs...")
base_jobs = load_philly_trace("philly_trace.csv", 50, 42)

print("Loading best checkpoint...")
policy = SchedulingPolicy(128, 2).to(device)
ckpt = torch.load("models/gpu_rl/best_v2_rl.pt", map_location=device, weights_only=False)
policy.load_state_dict(ckpt["model_state_dict"])
policy.wait_value.data = torch.tensor(-3.0, device=device)

print(f"\n{'='*70}")
print("Evaluation across load factors (50 jobs)")
print(f"{'='*70}\n")

results = []
for k in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]:
    print(f"k={k:.1f}...", end=" ", flush=True)
    sjf_jct = run_baseline(base_jobs, k)
    rl_jct = run_episode(policy, base_jobs, k, device)["avg_jct"]
    imp = (1 - rl_jct / sjf_jct) * 100
    results.append((k, sjf_jct, rl_jct, imp))
    print(f"SJF={sjf_jct:.0f}s | RL={rl_jct:.0f}s | Δ={imp:+.1f}%")

print(f"\n{'='*70}\n")
print("Summary:")
for k, sjf, rl, imp in results:
    target = sjf * 0.9
    status = "✓ TARGET" if rl <= target else "✗"
    print(f"k={k:.1f}: {imp:+.1f}% {status}")
