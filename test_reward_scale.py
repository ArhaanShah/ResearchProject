import torch
from gpu_env.trace_loader import load_philly_trace
from gpu_rl.policy import CandidateActorCritic
from gpu_rl import FEATURE_DIM
from gpu_rl.rollout import run_episode
from train_phase2 import make_env, scale_jobs_load
import random

device = torch.device("cpu")
policy = CandidateActorCritic(feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4).to(device)
ckpt = torch.load("models/gpu_rl/contended_best.pt", map_location=device)
if "model_state_dict" in ckpt:
    policy.load_state_dict(ckpt["model_state_dict"])
else:
    policy.load_state_dict(ckpt)
policy.eval()

jobs = load_philly_trace("philly_trace.csv", num_jobs=50, seed=42)
jobs = scale_jobs_load(jobs, 1.5)

steps, summ, _ = run_episode(policy, make_env(jobs), deterministic=True, collect=True, reward_scale=3000.0)
print(f"Rescaled reward: {sum(s.reward for s in steps):.3f}")

