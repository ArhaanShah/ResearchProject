import torch
import json
import random
import numpy as np
from typing import List

from train_final_rl import dict_to_job
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.rollout import run_episode
from gpu_rl import FEATURE_DIM
from train_phase2_fixed import make_env, scale_jobs_load

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load BC policy
    bc_policy = CandidateActorCritic(feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4).to(device)
    bc_ckpt = torch.load("models/gpu_rl/contended_best.pt", map_location=device)
    bc_state = bc_ckpt["model_state_dict"] if "model_state_dict" in bc_ckpt else bc_ckpt
    bc_policy.load_state_dict({k: v for k, v in bc_state.items() if not k.startswith("critic.")}, strict=False)
    bc_policy.eval()

    # Load PPO policy
    ppo_policy = CandidateActorCritic(feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4).to(device)
    ppo_ckpt = torch.load("models/gpu_rl/ppo_phase2_fixed_best.pt", map_location=device)
    ppo_state = ppo_ckpt["model_state_dict"] if "model_state_dict" in ppo_ckpt else ppo_ckpt
    ppo_policy.load_state_dict({k: v for k, v in ppo_state.items() if not k.startswith("critic.")}, strict=False)
    ppo_policy.eval()

    # Load data
    with open("trace-data/philly_eval_240.json", "r") as f:
        val_jobs = [dict_to_job(j) for j in json.load(f)]
        
    print("Gathering states from an episode...")
    # Rollout with BC policy to get representative states
    jobs = scale_jobs_load(val_jobs[:80], 1.5)
    env = make_env(jobs)
    steps, _, _ = run_episode(bc_policy, env, deterministic=False, collect=True, device=device)
    
    mats = [s.features for s in steps]
    
    print(f"Collected {len(mats)} states. Computing metrics...")
    
    entropies = []
    top_masses = []
    kls = []

    with torch.no_grad():
        for feat in mats:
            feat_t = torch.as_tensor(feat, dtype=torch.float32, device=device)
            ppo_logits, _ = ppo_policy.forward(feat_t)
            probs = torch.softmax(ppo_logits, dim=-1)
            
            # 1. Entropy
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1)
            entropies.append(entropy.item())
            
            # 2. Action concentration
            top_mass = (probs > 0.05).float().sum(dim=-1)
            top_masses.append(top_mass.item())
            
            # 3. KL divergence from BC
            bc_logits, _ = bc_policy.forward(feat_t)
            bc_probs = torch.softmax(bc_logits, dim=-1)
            kl = (bc_probs * (torch.log(bc_probs + 1e-8) - torch.log(probs + 1e-8))).sum(-1)
            kls.append(kl.item())

    print(f"entropy={np.mean(entropies):.4f} | active_actions={np.mean(top_masses):.1f} | kl_from_bc={np.mean(kls):.4f}")

if __name__ == "__main__":
    main()
