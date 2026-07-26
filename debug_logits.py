"""Debug: What values is the network actually outputting?"""
import torch
from gpu_env.trace_loader import load_philly_trace
from gpu_rl.policy_v2 import SchedulingPolicy

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

base_jobs = load_philly_trace("philly_trace.csv", 10, 42)
policy = SchedulingPolicy(128, 2).to(device)
ckpt = torch.load("models/gpu_rl/bc_expert_init.pt", map_location=device, weights_only=False)
policy.load_state_dict(ckpt["model_state_dict"])

print("Debugging network outputs...\n")
pending = base_jobs[:3]

with torch.no_grad():
    # Encode jobs
    pending_emb = policy.encoder(pending, 0.0, 16)
    print(f"Pending embeddings shape: {pending_emb.shape}")
    print(f"Pending embeddings sample: {pending_emb[0, :3]}")
    
    # Placement scores
    placement_scores = policy.placement_head(pending_emb).squeeze(-1)
    print(f"\nPlacement scores: {placement_scores}")
    
    # Wait value
    wait_val = policy.wait_value.item()
    print(f"Wait value: {wait_val}")
    
    print(f"\nBest placement score: {placement_scores.max().item():.4f}")
    print(f"Best placement wins? {placement_scores.max().item() > wait_val}")
