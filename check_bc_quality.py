import torch
import json
from collections import Counter

from train_final_rl import dict_to_job, make_env, sjf_bsbf_baseline
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.rollout import run_episode
from gpu_rl import FEATURE_DIM

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load pure BC model trained earlier
    policy = CandidateActorCritic(feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4).to(device)
    try:
        policy.load_state_dict(torch.load("models/gpu_rl/contended_best.pt", map_location=device)["model_state_dict"])
    except:
        policy.load_state_dict(torch.load("models/gpu_rl/contended_best.pt", map_location=device))
    policy.eval()

    # Load 240-job trace
    print("Loading 240-job trace...")
    with open("trace-data/philly_eval_240.json", "r") as f:
        jobs = [dict_to_job(j) for j in json.load(f)]
        
    sjf_jct, sjf_ms = sjf_bsbf_baseline(jobs)
    
    env = make_env(jobs)
    steps, summ, _ = run_episode(policy, env, deterministic=True, collect=True, device=device)
    bc_jct = summ["avg_jct"]
    
    # Extract action counts
    action_counts = Counter()
    for step in steps:
        idx = step.action
        cands = step.features # we don't have cand objects in step, but we can look at features
        # Features have flags at indices 46, 47, 48, 49 -> [solo, share, wait, preempt]
        flags = cands[idx][46:50]
        if flags[0] > 0.5:
            action_counts["solo"] += 1
        elif flags[1] > 0.5:
            action_counts["share"] += 1
        elif flags[2] > 0.5:
            action_counts["wait"] += 1
        elif flags[3] > 0.5:
            action_counts["preempt"] += 1

    total = sum(action_counts.values())
    wait_solo_pct = (action_counts["wait"] + action_counts["solo"]) / max(1, total) * 100
    share_pct = action_counts["share"] / max(1, total) * 100
    preempt_pct = action_counts["preempt"] / max(1, total) * 100

    print("\n--- BC Quality Interpretation ---")
    print("\n1. Action Distribution:")
    for k, v in action_counts.items():
        print(f"  {k}: {v} ({v/max(1, total)*100:.1f}%)")
    print(f"  Wait + Solo combined: {wait_solo_pct:.1f}%")

    print("\n2. BC JCT vs SJF-BSBF JCT")
    print(f"  BC JCT:       {bc_jct:.2f}")
    print(f"  SJF-BSBF JCT: {sjf_jct:.2f}")
    
    dJCT = (1 - bc_jct / sjf_jct) * 100 if sjf_jct else 0.0
    print(f"  Improvement:  {dJCT:+.2f}%")

    print("\n3. Share/Preempt Rate")
    print(f"  Share rate: {share_pct:.1f}%")
    print(f"  Preempt rate: {preempt_pct:.1f}%")

if __name__ == "__main__":
    main()
