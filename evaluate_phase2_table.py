import numpy as np
import torch
import copy
from typing import List

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.env import TickEvent
from gpu_env.trace_loader import load_philly_trace
from gpu_rl.policy import CandidateActorCritic
from gpu_rl import FEATURE_DIM
from gpu_rl.rollout import run_episode

def scale_jobs_load(jobs, xi: float):
    compression = 1.0 / max(0.1, xi)
    scaled = copy.deepcopy(jobs)
    for j in scaled:
        j.arrival_time *= compression
    return scaled

def sjf_bsbf_baseline(jobs):
    from gpu_env.sjf_bsbf import schedule
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=schedule,
        interference_model=PaperMeasuredInterference(), num_jobs=len(jobs),
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(180.0, TickEvent())
    done = False
    while not done:
        _, _, done = env.step()
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    return sum(jcts) / len(jcts) if jcts else 0.0

def make_env(jobs):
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

def main():
    device = torch.device("cpu")
    policy = CandidateActorCritic(feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4).to(device)
    
    ckpt_path = "models/gpu_rl/ppo_phase2_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device)
    if "model_state_dict" in ckpt:
        policy.load_state_dict(ckpt["model_state_dict"])
    else:
        policy.load_state_dict(ckpt)
    policy.eval()

    configs = [
        {"scale": 240, "loads": [1.0, 1.25, 1.5, 2.0], "seeds": 5},
        {"scale": 480, "loads": [1.0, 1.25, 1.5, 2.0], "seeds": 5},
        {"scale": 720, "loads": [1.0, 1.25, 1.5, 2.0], "seeds": 5},
    ]

    print("Complete Results Table (Mean ± Std dJCT % over SJF-BSBF)")
    print(f"{'Scale (Jobs)':<15} | {'Load':<10} | {'dJCT (%)':<15}")
    print("-" * 45)

    # Base seeds for reproducibility
    base_seeds = [42, 101, 202, 303, 404]

    for conf in configs:
        scale = conf["scale"]
        for load in conf["loads"]:
            djcts = []
            for i in range(conf["seeds"]):
                seed = base_seeds[i]
                # Note: For real datasets, 240, 480, 720 jobs might need different logic
                # Assuming load_philly_trace supports num_jobs up to 720
                jobs = load_philly_trace("philly_trace.csv", num_jobs=scale, seed=seed)
                jobs = scale_jobs_load(jobs, load)
                
                sjf_jct = sjf_bsbf_baseline(jobs)
                
                _, summ, _ = run_episode(policy, make_env(jobs), deterministic=True, collect=False, device=device)
                rl_jct = summ["avg_jct"]
                
                djct = (1 - rl_jct / sjf_jct) * 100 if sjf_jct else 0.0
                djcts.append(djct)
                
            mean_djct = np.mean(djcts)
            std_djct = np.std(djcts)
            print(f"{scale:<15} | {load:<10.2f} | {mean_djct:>6.2f} ± {std_djct:<5.2f}")

if __name__ == "__main__":
    main()
