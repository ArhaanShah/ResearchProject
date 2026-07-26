"""Check SJF baselines with 50 jobs at different load factors."""
import torch
from gpu_env.trace_loader import load_philly_trace
from train_v2_rl import run_baseline

print("Computing baselines with 50 jobs...")
base_jobs = load_philly_trace("philly_trace.csv", 50, 42)

for k in [0.6, 0.8, 1.0, 1.2, 1.5]:
    sjf_jct = run_baseline(base_jobs, k)
    target = sjf_jct * 0.9
    print(f"k={k:.1f}: SJF JCT={sjf_jct:.0f}s, target (10% better)={target:.0f}s")
