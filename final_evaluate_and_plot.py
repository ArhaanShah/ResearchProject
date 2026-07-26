import json
import matplotlib.pyplot as plt
import numpy as np
import torch
import copy
import os

from gpu_env import Environment, PaperMeasuredInterference, run_pollux_workload
from gpu_env.env import TickEvent
from gpu_rl.policy import CandidateActorCritic
from gpu_rl import FEATURE_DIM
from gpu_rl.rollout import run_episode

# Schedulers
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from fifo import fifo_schedule

def scale_jobs_load(jobs, xi: float):
    compression = 1.0 / max(0.1, xi)
    scaled = copy.deepcopy(jobs)
    for j in scaled:
        j.arrival_time *= compression
    return scaled

def run_workload(jobs, scheduler_fn):
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=scheduler_fn,
        interference_model=PaperMeasuredInterference(), num_jobs=len(jobs),
        auto_schedule_events=True
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(180.0, TickEvent())
    
    done = False
    while not done:
        _, _, done = env.step()
        
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    avg_jct = sum(jcts) / len(jcts) if jcts else 0.0
    makespan = max(j.completion_time for j in env.finished_jobs) if env.finished_jobs else 0.0
    return avg_jct, makespan, jcts

def make_env_rl(jobs):
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=None,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs), auto_schedule_events=False,
    )
    env.jobs = copy.deepcopy(jobs)
    env.pending_jobs = []
    env.running_jobs = []
    env.finished_jobs = []
    env.wall_time = 0.0
    env.max_time = float("inf")
    env.timeline.reset()
    env.cluster.reset()
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(180.0, TickEvent())
    return env

def dict_to_job(d):
    from gpu_env.job import DDLJob
    return DDLJob(**d)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    policy = CandidateActorCritic(feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4).to(device)
    ckpt = torch.load("models/gpu_rl/ppo_phase2_fixed_best.pt", map_location=device)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    policy.load_state_dict(state_dict, strict=False)
    policy.eval()

    with open("trace-data/philly_eval_240.json", "r") as f:
        val_jobs = [dict_to_job(j) for j in json.load(f)]

    loads = [1.0, 1.25, 1.5, 1.75, 2.0]
    
    results = {
        "FIFO": {"jct": [], "ms": []},
        "SJF-BSBF": {"jct": [], "ms": []},
        "RL Policy": {"jct": [], "ms": []},
        "Pollux": {"jct": [], "ms": []}
    }
    
    print("Evaluating Schedulers...")
    for load in loads:
        print(f"\n--- Load Multiplier: {load} ---")
        jobs = scale_jobs_load(val_jobs, load)
        
        # FIFO
        f_jct, f_ms, _ = run_workload(jobs, fifo_schedule)
        results["FIFO"]["jct"].append(f_jct)
        results["FIFO"]["ms"].append(f_ms)
        print(f"FIFO     -> JCT: {f_jct:6.1f}s | MS: {f_ms:6.1f}s")
        
        # SJF-BSBF
        s_jct, s_ms, _ = run_workload(jobs, sjf_bsbf_schedule)
        results["SJF-BSBF"]["jct"].append(s_jct)
        results["SJF-BSBF"]["ms"].append(s_ms)
        print(f"SJF-BSBF -> JCT: {s_jct:6.1f}s | MS: {s_ms:6.1f}s")
        
        # RL
        _, summ, _ = run_episode(policy, make_env_rl(jobs), deterministic=True, collect=False, device=device)
        rl_jct = summ["avg_jct"]
        rl_ms = summ["makespan"]
        results["RL Policy"]["jct"].append(rl_jct)
        results["RL Policy"]["ms"].append(rl_ms)
        print(f"RL Policy-> JCT: {rl_jct:6.1f}s | MS: {rl_ms:6.1f}s")
        
        # Pollux
        try:
            pollux_res = run_pollux_workload(jobs, num_servers=4, gpus_per_server=4)
            p_jct = pollux_res["avg_jct"]
            p_ms = pollux_res["makespan"]
        except Exception as e:
            print(f"Pollux failed: {e}")
            p_jct = np.nan
            p_ms = np.nan
        results["Pollux"]["jct"].append(p_jct)
        results["Pollux"]["ms"].append(p_ms)
        print(f"Pollux   -> JCT: {p_jct:6.1f}s | MS: {p_ms:6.1f}s")

    # Plotting
    import matplotlib.pyplot as plt
    
    os.makedirs("results", exist_ok=True)
    
    # 1. Average JCT Plot
    plt.figure(figsize=(8, 6))
    for name, data in results.items():
        plt.plot(loads, data["jct"], marker='o', linewidth=2, label=name)
    plt.title('Average JCT vs Cluster Load', fontsize=14)
    plt.xlabel('Load Multiplier (Higher = Tighter Arrivals)', fontsize=12)
    plt.ylabel('Average Job Completion Time (s)', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig('results/jct_vs_load.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Makespan Plot
    plt.figure(figsize=(8, 6))
    for name, data in results.items():
        plt.plot(loads, data["ms"], marker='s', linewidth=2, label=name)
    plt.title('Makespan vs Cluster Load', fontsize=14)
    plt.xlabel('Load Multiplier (Higher = Tighter Arrivals)', fontsize=12)
    plt.ylabel('Makespan (s)', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig('results/makespan_vs_load.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Bar chart of relative improvement over SJF-BSBF at max load
    plt.figure(figsize=(8, 6))
    names = ["FIFO", "Pollux", "RL Policy"]
    improvements = []
    for name in names:
        jct = results[name]["jct"][-1]
        base = results["SJF-BSBF"]["jct"][-1]
        if not np.isnan(jct):
            imp = (1 - jct/base) * 100
        else:
            imp = 0
        improvements.append(imp)
        
    colors = ['#F18F01' if x < 0 else '#2E86AB' for x in improvements]
    bars = plt.bar(names, improvements, color=colors)
    plt.axhline(0, color='black', linewidth=1)
    plt.title('JCT Improvement over SJF-BSBF at Max Load (2.0x)', fontsize=14)
    plt.ylabel('Improvement (%)', fontsize=12)
    
    for bar in bars:
        height = bar.get_height()
        label_pos = height + 1 if height > 0 else height - 3
        plt.text(bar.get_x() + bar.get_width()/2., label_pos,
                f'{height:+.1f}%',
                ha='center', va='bottom' if height > 0 else 'top', fontsize=11, fontweight='bold')
                
    plt.savefig('results/jct_improvement_max_load.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("\nSaved plots to 'results/' directory:")
    print(" - results/jct_vs_load.png")
    print(" - results/makespan_vs_load.png")
    print(" - results/jct_improvement_max_load.png")

if __name__ == "__main__":
    main()
