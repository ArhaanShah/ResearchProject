import copy
import json
import torch
import numpy as np
import argparse

from train_final_rl import dict_to_job, make_env, sjf_bsbf_baseline
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.candidate_builder import build_candidates, candidate_feature_matrix
from gpu_rl import FEATURE_DIM

def flow_time_estimate(env) -> float:
    cost = 0.0
    now = env.wall_time
    for j in env.pending_jobs:
        cost += max(0.0, now - j.arrival_time) + j.remaining_solo_time()
    for j in env.running_jobs:
        iter_time = j.get_iteration_time(j.sub_batch_size, j.xi_self)
        cost += max(0.0, now - j.arrival_time) + j.remaining_iters() * iter_time
    return cost

def apply_action(env, cand):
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
    return acted

def get_bc_action(env, policy, device):
    obs = env.observe()
    cands = build_candidates(obs, env.interference_model, include_wait=True)
    if not cands:
        return [], None
    feats_np = candidate_feature_matrix(cands)
    feats_t = torch.as_tensor(feats_np, dtype=torch.float32, device=device)
    with torch.no_grad():
        a_t, _, _, _ = policy.act(feats_t, deterministic=True)
    idx = int(a_t.item())
    return cands, cands[idx]

def greedy_rollout_cost(env, remaining_depth, policy, device):
    if remaining_depth <= 0:
        return flow_time_estimate(env)
    
    if len(env.finished_jobs) == env.num_jobs:
        return 0.0

    total_cost = 0.0
    # Simulate step: get action, apply, if wait -> advance time, recurse
    cands, cand = get_bc_action(env, policy, device)
    if not cand:
        # no candidates, advance time
        n_in = len(env.pending_jobs) + len(env.running_jobs)
        t0 = env.wall_time
        _, _, done = env.step({})
        dt = env.wall_time - t0
        total_cost += n_in * dt
        if done: return total_cost
        return total_cost + greedy_rollout_cost(env, remaining_depth - 1, policy, device)

    acted = apply_action(env, cand)
    if not acted:
        n_in = len(env.pending_jobs) + len(env.running_jobs)
        t0 = env.wall_time
        _, _, done = env.step({})
        dt = env.wall_time - t0
        total_cost += n_in * dt
        if done: return total_cost

    return total_cost + greedy_rollout_cost(env, remaining_depth - 1, policy, device)


def run_lookahead_episode(env, policy, device, depth=2):
    obs = env.observe()
    done = False
    
    steps = 0
    while not done and steps < 30000:
        cands = build_candidates(obs, env.interference_model, include_wait=True)
        if not cands:
            env.step({})
            done = len(env.finished_jobs) == env.num_jobs
            continue
            
        best_cand = None
        best_score = float('inf')
        
        # Evaluate each candidate with lookahead
        for cand in cands:
            env_clone = copy.deepcopy(env)
            acted = apply_action(env_clone, cand)
            
            cost_so_far = 0.0
            if not acted:
                n_in = len(env_clone.pending_jobs) + len(env_clone.running_jobs)
                t0 = env_clone.wall_time
                _, _, d = env_clone.step({})
                dt = env_clone.wall_time - t0
                cost_so_far += n_in * dt
                
            score = cost_so_far + greedy_rollout_cost(env_clone, depth - 1, policy, device)
            
            if score < best_score:
                best_score = score
                best_cand = cand
                
        # Apply the best candidate to the REAL env
        acted = apply_action(env, best_cand)
        if not acted:
            env.step({})
        obs = env.observe()
        done = len(env.finished_jobs) == env.num_jobs
        steps += 1
        
        if steps % 100 == 0:
            print(f"Step {steps}, time={env.wall_time:.1f}, fin={len(env.finished_jobs)}")
            
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    return sum(jcts)/len(jcts) if jcts else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="models/gpu_rl/final_best.pt")
    ap.add_argument("--eval-data", type=str, default="trace-data/philly_eval_240.json")
    ap.add_argument("--depth", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    policy = CandidateActorCritic(feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4).to(device)
    # If final_best.pt doesn't exist, we fallback to contended_best.pt since final_best hasn't trained yet!
    # Wait, the user said "on top of your existing greedy/BC policy". Let's load contended_best.pt.
    import os
    model_path = args.model
    if not os.path.exists(model_path):
        model_path = "models/gpu_rl/contended_best.pt"
    
    checkpoint = torch.load(model_path, map_location=device)
    if "model_state_dict" in checkpoint:
        policy.load_state_dict(checkpoint["model_state_dict"])
    else:
        policy.load_state_dict(checkpoint)
    policy.eval()

    from train_final_rl import scale_jobs_load
    with open(args.eval_data, "r") as f:
        # Run on the first 80 jobs, but scale the load to 1.5x (contended)
        jobs = scale_jobs_load([dict_to_job(j) for j in json.load(f)][:80], 1.5)
        
    print(f"Evaluating {len(jobs)} jobs with lookahead depth {args.depth} at load 1.5x...")
    sjf_jct, sjf_ms = sjf_bsbf_baseline(jobs)
    print(f"SJF-BSBF avg JCT: {sjf_jct:.1f}")

    env = make_env(jobs)
    lookahead_jct = run_lookahead_episode(env, policy, device, depth=args.depth)
    print(f"Lookahead avg JCT: {lookahead_jct:.1f}")
    
    dj = (1 - lookahead_jct / sjf_jct) * 100 if sjf_jct else 0.0
    print(f"Improvement over SJF-BSBF: {dj:+.2f}%")

if __name__ == "__main__":
    main()
