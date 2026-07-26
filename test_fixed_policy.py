"""Test: Does policy now place jobs?"""
import time
import torch
from gpu_env.trace_loader import load_philly_trace
from gpu_rl.policy_v2 import SchedulingPolicy

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

base_jobs = load_philly_trace("philly_trace.csv", 10, 42)
policy = SchedulingPolicy(128, 2).to(device)
ckpt = torch.load("models/gpu_rl/bc_expert_init.pt", map_location=device, weights_only=False)
policy.load_state_dict(ckpt["model_state_dict"])

print("Testing policy with fixed wait_value...\n")
pending = base_jobs[:3]

with torch.no_grad():
    for i in range(3):
        action_type, pending_idx, _, _, _ = policy.select_action(
            pending, [], 0.0, 16, deterministic=False
        )
        print(f"Call {i+1}: action={action_type}, idx={pending_idx}")
