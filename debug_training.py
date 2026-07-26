"""Debug: Check if gradients flow during one episode."""
import torch
from gpu_env.trace_loader import load_philly_trace
from gpu_rl.policy_v2 import SchedulingPolicy
from train_v2_rl import PolicyScheduler, run_episode

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading jobs...")
base_jobs = load_philly_trace("philly_trace.csv", 10, 42)

print("Creating policy...")
policy = SchedulingPolicy(128, 2).to(device)
ckpt = torch.load("models/gpu_rl/bc_expert_init.pt", map_location=device, weights_only=False)
policy.load_state_dict(ckpt["model_state_dict"], strict=False)
policy.wait_value.data = torch.tensor(-10.0, device=device)

print("Running one episode...")
result = run_episode(policy, base_jobs, 0.6, device)

print(f"\nEpisode summary:")
print(f"  JCT: {result['avg_jct']:.0f}s")
print(f"  Finished: {result['n_finished']} jobs")
print(f"  Decisions made: {len(result['log_probs'])}")
print(f"  Rewards collected: {len(result['rewards'])}")

# Check log_probs
log_probs = result['log_probs']
print(f"\nLog_prob stats:")
print(f"  First 3 log_probs: {[f'{lp.item():.4f}' for lp in log_probs[:3]]}")
print(f"  All require grad: {all(lp.requires_grad for lp in log_probs)}")

# Compute loss
returns = torch.zeros(len(log_probs), device=device)
advantages = torch.randn(len(log_probs), device=device)

loss = -(torch.stack(log_probs) * advantages).mean()
print(f"\nLoss: {loss.item():.6f}")

# Backprop
loss.backward()

# Check gradients
print(f"\nGradients flowing:")
grad_count = 0
for name, param in policy.named_parameters():
    if param.grad is not None and param.grad.abs().sum() > 0:
        grad_count += 1
        if grad_count <= 3:
            print(f"  {name}: {param.grad.norm().item():.6f}")

print(f"  Total parameters with gradients: {grad_count}/{sum(1 for _ in policy.parameters())}")
print("\n✓ Debug complete")
