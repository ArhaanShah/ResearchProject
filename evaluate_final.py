import argparse
import json
import torch
import numpy as np
from typing import List

from train_final_rl import dict_to_job, make_env, scale_jobs_load, sjf_bsbf_baseline
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.rollout import run_episode
from gpu_rl import FEATURE_DIM

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="models/gpu_rl/final_best.pt")
    ap.add_argument("--loads", nargs="+", type=float, default=[1.0, 1.25, 1.5, 2.0])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    policy = CandidateActorCritic(feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4).to(device)
    try:
        checkpoint = torch.load(args.model, map_location=device)
        if "model_state_dict" in checkpoint:
            policy.load_state_dict(checkpoint["model_state_dict"])
        else:
            policy.load_state_dict(checkpoint)
        print(f"Loaded {args.model}")
    except Exception as e:
        print(f"Failed to load model: {e}")
        return
    policy.eval()

    eval_files = {
        "Small scale (240 jobs)": "trace-data/philly_eval_240.json",
        "Large scale (480 jobs)": "trace-data/philly_eval_480.json",
        "Stress test (720 jobs)": "trace-data/philly_eval_720.json"
    }

    print("\nStarting evaluation...")
    print(f"{'Scale':>25} | {'Load':>5} | {'RL_JCT':>9} | {'SJF_JCT':>9} | {'dJCT':>7} | {'dMS':>7}")
    print("-" * 75)

    for scale_name, file_path in eval_files.items():
        with open(file_path, "r") as f:
            base_jobs = [dict_to_job(j) for j in json.load(f)]
            
        for load in args.loads:
            jobs = scale_jobs_load(base_jobs, load)
            sjf_jct, sjf_ms = sjf_bsbf_baseline(jobs)
            _, summ, _ = run_episode(policy, make_env(jobs), deterministic=True, collect=False, device=device)
            
            rl_jct = summ["avg_jct"]
            rl_ms = summ["makespan"]
            
            dj = (1 - rl_jct / sjf_jct) * 100 if sjf_jct else 0.0
            dm = (rl_ms / sjf_ms - 1) * 100 if sjf_ms else 0.0
            
            print(f"{scale_name:>25} | {load:>5.2f} | {rl_jct:9.0f} | {sjf_jct:9.0f} | {dj:+6.1f}% | {dm:+6.1f}%")

if __name__ == "__main__":
    main()
