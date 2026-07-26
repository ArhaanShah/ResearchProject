import torch
import numpy as np
import json
from train_final_rl import dict_to_job, make_env, scale_jobs_load, sjf_bsbf_baseline
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.candidate_builder import build_candidates
from gpu_rl.rollout import run_episode
from gpu_rl import FEATURE_DIM

def test_reward_sign(policy, jobs, device):
    env = make_env(jobs)
    sjf_jct, sjf_ms = sjf_bsbf_baseline(jobs)
    sjf_flow_time = sjf_jct * len(jobs)
    sjf_reward = -sjf_flow_time / 1000.0 # using scale 1000.0
    
    steps, summ, _ = run_episode(policy, env, deterministic=True, collect=True, reward_scale=1000.0, device=device)
    bc_reward = sum(step.reward for step in steps)
    bc_flow_time = summ["avg_jct"] * len(jobs)
    
    print(f"SJF-BSBF Flow Time: {sjf_flow_time:.1f} -> Expected Reward: {sjf_reward:.3f}")
    print(f"BC Flow Time:       {bc_flow_time:.1f} -> Actual BC Reward:  {bc_reward:.3f}")
    print(f"Wait, does sum(step.reward) perfectly match -flow_time/scale? Expected: {-bc_flow_time/1000.0:.3f}")

def test_return_variance(policy, base_jobs, device):
    returns = []
    # 10 different load profiles to check variance
    for xi in np.linspace(1.0, 2.0, 10):
        jobs = scale_jobs_load(base_jobs, xi)
        env = make_env(jobs)
        steps, _, _ = run_episode(policy, env, deterministic=False, collect=True, reward_scale=1000.0, device=device)
        ret = sum(step.reward for step in steps)
        returns.append(ret)
        
    mean_ret = np.mean(returns)
    std_ret = np.std(returns)
    print(f"Mean return: {mean_ret:.3f}")
    print(f"Std return:  {std_ret:.3f}")
    print(f"Std/Mean ratio: {abs(std_ret / mean_ret):.3f}")
    if abs(std_ret / mean_ret) > 0.5:
        print("WARNING: Too much variance, PPO will struggle. Consider normalizing returns.")
    else:
        print("SUCCESS: Return variance is healthy.")

def test_candidate_sizes(policy, jobs, device):
    env = make_env(jobs)
    obs = env.observe()
    done = False
    
    sizes = []
    while not done:
        cands = build_candidates(obs, env.interference_model, include_wait=True)
        sizes.append(len(cands))
        
        # apply bc action
        from gpu_rl.candidate_builder import candidate_feature_matrix
        if not cands:
            obs, _, done = env.step({})
            continue
            
        feats = torch.as_tensor(candidate_feature_matrix(cands), dtype=torch.float32, device=device)
        with torch.no_grad():
            a_t, _, _, _ = policy.act(feats, deterministic=True)
        idx = int(a_t.item())
        cand = cands[idx]
        
        acted = False
        if cand.kind == "preempt" and cand.job_id is not None:
            r = next((j for j in env.running_jobs if j.job_id == cand.job_id), None)
            if r is not None:
                env._preempt_job(r)
                acted = True
        elif cand.kind in ("solo", "share") and cand.job_id is not None and cand.decision is not None:
            job = next((j for j in env.pending_jobs if j.job_id == cand.job_id), None)
            if job is not None:
                env.pending_jobs.remove(job)
                env._start_job(job, cand.decision)
                acted = True
                
        if not acted:
            obs, _, done = env.step({})
        else:
            obs = env.observe()
            done = len(env.finished_jobs) == env.num_jobs

    print(f"Min candidates: {min(sizes)}")
    print(f"Max candidates: {max(sizes)}")
    if min(sizes) < 1:
        print("WARNING: Min candidates is 0! Wait action must be included.")
    if max(sizes) > 50:
        print("WARNING: Max candidates > 50. Attention might be expensive.")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    policy = CandidateActorCritic(feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4).to(device)
    policy.load_state_dict(torch.load("models/gpu_rl/contended_best.pt", map_location=device)["model_state_dict"])
    policy.eval()
    
    with open("trace-data/philly_eval_240.json", "r") as f:
        jobs = [dict_to_job(j) for j in json.load(f)][:80]
        
    print("\n--- Check 1: Reward Signal ---")
    test_reward_sign(policy, jobs, device)
    
    print("\n--- Check 2: Value Network Baseline ---")
    test_return_variance(policy, jobs, device)
    
    print("\n--- Check 3: Candidate Set Size ---")
    test_candidate_sizes(policy, jobs, device)

if __name__ == "__main__":
    main()
