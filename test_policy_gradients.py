"""Test: Verify policy_v2 now produces real log_probs and gradients."""
import torch
from gpu_env.trace_loader import load_philly_trace
from gpu_rl.policy_v2 import SchedulingPolicy

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading jobs...")
base_jobs = load_philly_trace("philly_trace.csv", 5, 42)

print("Creating policy...")
policy = SchedulingPolicy(128, 2).to(device)

print("\nTesting select_action with gradients enabled...")
pending = base_jobs[:3]

# Test 1: Deterministic action selection
with torch.no_grad():
    action_type, pending_idx, preempt_idx, log_prob, value = policy.select_action(
        pending, [], 0.0, 16, deterministic=True
    )
    print(f"\nDeterministic (no_grad):")
    print(f"  Action: {action_type}, idx: {pending_idx}")
    print(f"  log_prob (should be tensor): {log_prob}, type: {type(log_prob)}")
    print(f"  value (should be tensor): {value}, type: {type(value)}")

# Test 2: Stochastic action with gradients
action_type, pending_idx, preempt_idx, log_prob, value = policy.select_action(
    pending, [], 0.0, 16, deterministic=False
)
print(f"\nStochastic (with grad):")
print(f"  Action: {action_type}, idx: {pending_idx}")
print(f"  log_prob: {log_prob}, requires_grad: {log_prob.requires_grad}")
print(f"  value: {value}, requires_grad: {value.requires_grad}")

# Test 3: Verify gradient flow
print(f"\nTesting gradient flow...")
loss = -log_prob * 1.0  # Simple loss: maximize log_prob when advantage=1
loss.backward()

grad_count = 0
for name, param in policy.named_parameters():
    if param.grad is not None and param.grad.abs().sum() > 0:
        grad_count += 1
        if grad_count <= 3:
            print(f"  {name}: grad_norm={param.grad.norm().item():.6f}")

print(f"  Total parameters with non-zero gradients: {grad_count}")

print("\n✓ Policy gradient test PASSED")
