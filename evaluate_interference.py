import copy
import sys
import torch
import json
import numpy as np
from pathlib import Path
from typing import List

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.interference_model import InterferenceModel
from gpu_env.trace_loader import load_philly_trace
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_env.sjf_ffs import schedule as sjf_ffs_schedule
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.rollout import run_episode

class ScaledInterference(InterferenceModel):
    def __init__(self, base_model, ratio):
        self.base_model = base_model
        self.ratio = ratio
        
    def __call__(self, job_a, job_b, sub_batch):
        xi_a, xi_b = self.base_model(job_a, job_b, sub_batch)
        return 1.0 + (xi_a - 1.0) * self.ratio, 1.0 + (xi_b - 1.0) * self.ratio

def run_heuristic(jobs: List, scheduler_func, interference_model) -> float:
    env = Environment(
        num_servers=8, gpus_per_server=4, scheduler=scheduler_func,
        interference_model=interference_model,
        num_jobs=len(jobs),
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    from gpu_env.env import TickEvent
    env.timeline.push(env.wall_time + 30.0, TickEvent())

    done = False
    while not done:
        _, _, done = env.step()

    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    avg_jct = sum(jcts) / len(jcts) if jcts else 0.0
    return avg_jct

def run_rl_bsbf(jobs: List, policy: CandidateActorCritic, interference_model) -> float:
    env = Environment(
        num_servers=8, gpus_per_server=4, scheduler=None,
        interference_model=interference_model,
        num_jobs=len(jobs), auto_schedule_events=True,
    )
    env.jobs = copy.deepcopy(jobs)
    env.pending_jobs = []
    env.running_jobs = []
    env.finished_jobs = []
    env.wall_time = 0.0
    env.timeline.reset()
    env.cluster.reset()
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    from gpu_env.env import TickEvent
    env.timeline.push(env.wall_time + 30.0, TickEvent())

    device = torch.device("cpu")
    _, summary, _ = run_episode(
        policy, env,
        deterministic=True,
        collect=False,
        device=device,
    )
    return summary["avg_jct"]

def main():
    print("Loading Philly trace...")
    base_jobs = load_philly_trace(csv_path="trace-data/parsed_philly.csv", num_jobs=100, seed=42)

    policy = CandidateActorCritic()
    device = torch.device("cpu")
    checkpoint_candidates = [
        Path("models/gpu_rl/contended_best.pt"),
        Path("models/gpu_rl/best.pt"),
        Path("models/gpu_rl/best_highload.pt"),
    ]
    policy_path = next((p for p in checkpoint_candidates if p.exists()), None)
    if policy_path is None:
        print("Error: no trained PPO checkpoint found")
        sys.exit(1)
    
    ckpt = torch.load(policy_path, map_location=device, weights_only=False)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()
    print(f"Loaded RL policy from {policy_path}")

    ratios = [1.0, 1.25, 1.5, 2.0, 2.5]
    results = {'SJF-BSBF': [], 'SJF-FFS': [], 'Our RL': []}

    print(f"\n{'Ratio':>5s} | {'SJF-BSBF':>12s} | {'SJF-FFS':>12s} | {'Our RL':>12s}")
    print("-" * 50)

    base_interf = PaperMeasuredInterference()

    for ratio in ratios:
        interf = ScaledInterference(base_interf, ratio)
        
        jct_bsbf = run_heuristic(base_jobs, sjf_bsbf_schedule, interf)
        jct_ffs = run_heuristic(base_jobs, sjf_ffs_schedule, interf)
        jct_rl = run_rl_bsbf(base_jobs, policy, interf)

        # Convert to hours
        jct_bsbf_h = jct_bsbf / 3600
        jct_ffs_h = jct_ffs / 3600
        jct_rl_h = jct_rl / 3600

        print(f"{ratio:5.2f} | {jct_bsbf_h:10.2f}h | {jct_ffs_h:10.2f}h | {jct_rl_h:10.2f}h")

        results['SJF-BSBF'].append(jct_bsbf_h)
        results['SJF-FFS'].append(jct_ffs_h)
        results['Our RL'].append(jct_rl_h)

    with open("interference_sweep.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
