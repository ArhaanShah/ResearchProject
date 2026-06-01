import csv
import sys
import copy
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.trace_loader import load_philly_trace
from tiresias import tiresias_schedule
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.candidate_builder import build_candidates, candidate_feature_matrix

def scale_trace_arrivals(base_jobs, k_factor):
    scaled = copy.deepcopy(base_jobs)
    if not scaled: return scaled
    scaled[0].arrival_time = base_jobs[0].arrival_time
    for i in range(1, len(scaled)):
        delta = base_jobs[i].arrival_time - base_jobs[i-1].arrival_time
        scaled[i].arrival_time = scaled[i-1].arrival_time + (delta * k_factor)
    return scaled

def run_scheduler(jobs, scheduler_func) -> Tuple[float, float]:
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=scheduler_func,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs)
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(env.wall_time + 30.0, __import__('gpu_env.env', fromlist=['TickEvent']).TickEvent())

    done = False
    while not done:
        _, _, done = env.step()
    
    jcts = [job.completion_time - job.arrival_time for job in env.finished_jobs]
    avg_jct = sum(jcts) / len(jcts) if jcts else 0.0
    
    makespan = max(j.completion_time for j in env.finished_jobs) - min(j.arrival_time for j in env.finished_jobs) if env.finished_jobs else 1.0
    total_gpu_time = sum((j.completion_time - j.start_time) * j.num_gpus for j in env.finished_jobs)
    util = total_gpu_time / (makespan * 16) if makespan > 0 else 0.0
    
    return avg_jct, util

def run_rl_bsbf(jobs, policy) -> Tuple[float, float]:
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=None,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs), auto_schedule_events=False,
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(env.wall_time + 30.0, __import__('gpu_env.env', fromlist=['TickEvent']).TickEvent())
    
    obs = env.observe()
    done = False
    
    while not done:
        made_decisions = True
        while made_decisions:
            made_decisions = False
            candidates = build_candidates(obs, env.interference_model, candidate_mode="expanded", feature_mode="expanded")
            
            if candidates:
                # 1. Extract the feature matrix for the current cluster state
                feat_matrix = candidate_feature_matrix(candidates) # Fixed: removed obs as it's not in the signature
                feat_tensor = torch.tensor(feat_matrix, dtype=torch.float32)
                
                # 2. Get scheduling priority scores from your trained PPO policy
                with torch.no_grad():
                    action_logits, _ = policy(feat_tensor) 
                    
                # 3. Deterministically pick the best scheduling action during evaluation
                action_idx = torch.argmax(action_logits).item()
                cand = candidates[action_idx]
                
                job = next((j for j in env.pending_jobs if j.job_id == cand.job_id), None)
                if job:
                    env.pending_jobs.remove(job)
                    env._start_job(job, cand.decision)
                    obs = env.observe()
                    made_decisions = True
                    
        obs, _, done = env.step({})
            
    # Calculate performance metrics
    jcts = [job.completion_time - job.arrival_time for job in env.finished_jobs]
    avg_jct = sum(jcts) / len(jcts) if jcts else 0.0
    makespan = max(j.completion_time for j in env.finished_jobs) - min(j.arrival_time for j in env.finished_jobs) if env.finished_jobs else 1.0
    total_gpu_time = sum((j.completion_time - j.start_time) * j.num_gpus for j in env.finished_jobs)
    util = total_gpu_time / (makespan * 16) if makespan > 0 else 0.0
    
    return avg_jct, util

if __name__ == "__main__":
    print("Loading Philly trace...")
    base_jobs = load_philly_trace(csv_path="philly_trace.csv", num_jobs=50, seed=42)

    policy = CandidateActorCritic()
    try:
        policy.load_state_dict(torch.load('models/gpu_rl/best.pt', map_location='cpu', weights_only=False)['model_state_dict'])
        policy.eval()
        print("Loaded RL policy from models/gpu_rl/best.pt")
    except Exception as e:
        print(f"Could not load RL policy: {e}")
        sys.exit(1)

    load_multipliers = [1.5, 1.2, 1.0, 0.8, 0.6, 0.4, 0.3]
    
    jct_tiresias = []
    jct_sjf_bsbf = []
    jct_rl_bsbf = []

    for k in load_multipliers:
        print(f"\nEvaluating k = {k}...")
        jobs = scale_trace_arrivals(base_jobs, k)

        jct_t, u_t = run_scheduler(jobs, tiresias_schedule)
        print(f"  Tiresias: JCT={jct_t:.2f}s, Util={u_t*100:.1f}%")

        jct_s, u_s = run_scheduler(jobs, sjf_bsbf_schedule)
        print(f"  SJF-BSBF: JCT={jct_s:.2f}s, Util={u_s*100:.1f}%")

        jct_r, u_r = run_rl_bsbf(jobs, policy)
        print(f"  RL-BSBF:  JCT={jct_r:.2f}s, Util={u_r*100:.1f}%")

        jct_tiresias.append(jct_t)
        jct_sjf_bsbf.append(jct_s)
        jct_rl_bsbf.append(jct_r)

    # Convert k-multipliers to Normalized Load percentages
    normalized_loads = [round((1.0 / k) * 100) for k in load_multipliers]
    
    plt.figure(figsize=(9, 6))
    plt.plot(normalized_loads, jct_tiresias, label="Tiresias", marker="o", color="red", linewidth=2)
    plt.plot(normalized_loads, jct_sjf_bsbf, label="SJF-BSBF", marker="s", color="orange", linewidth=2)
    plt.plot(normalized_loads, jct_rl_bsbf, label="RL-BSBF", marker="^", color="blue", linewidth=2)
    
    # Highlight the boundaries
    plt.axvline(x=100, color='green', linestyle='--', alpha=0.6, label='Nominal Load Boundary (100%)')
    plt.axvline(x=167, color='purple', linestyle='--', alpha=0.6, label='High Load Inflection (167%)')
    
    # Increase font sizes so they are legible in a two-column LaTeX document template
    plt.title("Queueing Curve: Finding the Nominal vs High Load Boundary", fontsize=14, fontweight='bold')
    plt.xlabel("Normalized Cluster Load (%)", fontsize=12)
    plt.ylabel("Average Job Completion Time (s)", fontsize=12)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    plt.legend(fontsize=11, loc="best")
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig("load_sweep.png", dpi=300)
    print("\nCorrected results saved to load_sweep.png")
