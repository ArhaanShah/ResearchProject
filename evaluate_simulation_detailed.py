import argparse
import copy
import sys
import torch
import json
from pathlib import Path
from typing import List

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.trace_loader import load_philly_trace
from fifo import run_workload, fifo_schedule, sjf_schedule_no_sharing
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_env.sjf_ffs import schedule as sjf_ffs_schedule
from tiresias import tiresias_schedule
from gpu_env.pollux import run_pollux_workload
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.rollout import run_episode

def run_heuristic_detailed(jobs: List, scheduler_func, tick_interval=None):
    env = Environment(
        num_servers=8, gpus_per_server=4, scheduler=scheduler_func,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
        tick_interval=tick_interval,
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    from gpu_env.env import TickEvent
    if tick_interval is not None:
        env.timeline.push(env.wall_time + tick_interval, TickEvent())
    else:
        env.timeline.push(env.wall_time + 30.0, TickEvent())

    done = False
    while not done:
        _, _, done = env.step()

    job_details = []
    for j in env.finished_jobs:
        job_details.append({
            "job_id": j.job_id,
            "model_name": j.model_name,
            "arrival_time": j.arrival_time,
            "start_time": j.start_time,
            "completion_time": j.completion_time,
            "jct": j.completion_time - j.arrival_time,
            "queue_time": j.start_time - j.arrival_time
        })
    return job_details

def run_rl_detailed(jobs: List, policy: CandidateActorCritic):
    env = Environment(
        num_servers=8, gpus_per_server=4, scheduler=None,
        interference_model=PaperMeasuredInterference(),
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
    _, _, env_out = run_episode(
        policy, env,
        deterministic=True,
        collect=False,
        device=device,
    )

    job_details = []
    for j in env_out.finished_jobs:
        job_details.append({
            "job_id": j.job_id,
            "model_name": j.model_name,
            "arrival_time": j.arrival_time,
            "start_time": j.start_time,
            "completion_time": j.completion_time,
            "jct": j.completion_time - j.arrival_time,
            "queue_time": j.start_time - j.arrival_time
        })
    return job_details

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=str, default="trace-data/parsed_philly.csv")
    parser.add_argument("--num-jobs", type=int, default=150)
    args = parser.parse_args()

    print(f"Loading {args.num_jobs} jobs from {args.trace}...")
    # Scale arrival times by some factor to induce queuing
    jobs = load_philly_trace(args.trace, num_jobs=args.num_jobs, seed=42)
    # Let's compress arrivals slightly to make queuing time more visible across models
    for j in jobs:
        j.arrival_time = j.arrival_time * 0.8
    
    results = {}

    print("Running FIFO...")
    results["FIFO"] = run_heuristic_detailed(copy.deepcopy(jobs), fifo_schedule)
    
    print("Running SJF...")
    results["SJF"] = run_heuristic_detailed(copy.deepcopy(jobs), sjf_schedule_no_sharing)

    print("Running Tiresias...")
    results["Tiresias"] = run_heuristic_detailed(copy.deepcopy(jobs), tiresias_schedule, tick_interval=60.0)

    print("Running Pollux...")
    pollux_out = run_pollux_workload(copy.deepcopy(jobs), num_servers=8, gpus_per_server=4)
    pollux_jobs = pollux_out["env"].jobs
    
    job_details = []
    for j in pollux_jobs:
        if j.completion_time >= 0:
            job_details.append({
                "job_id": j.job_id,
                "model_name": j.model_name,
                "arrival_time": j.arrival_time,
                "start_time": j.start_time,
                "completion_time": j.completion_time,
                "jct": j.completion_time - j.arrival_time,
                "queue_time": j.start_time - j.arrival_time
            })
    results["Pollux"] = job_details

    print("Running SJF-BSBF...")
    results["SJF-BSBF"] = run_heuristic_detailed(copy.deepcopy(jobs), sjf_bsbf_schedule)

    print("Running SJF-FFS...")
    results["SJF-FFS"] = run_heuristic_detailed(copy.deepcopy(jobs), sjf_ffs_schedule)

    print("Running RL...")
    device = torch.device("cpu")
    checkpoint_candidates = [
        Path("models/gpu_rl/contended_best.pt"),
        Path("models/gpu_rl/best.pt"),
    ]
    policy_path = next((p for p in checkpoint_candidates if p.exists()), None)
    if policy_path is not None:
        policy = CandidateActorCritic()
        ckpt = torch.load(policy_path, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["model_state_dict"])
        policy.eval()
        results["Our RL"] = run_rl_detailed(copy.deepcopy(jobs), policy)
    else:
        print("RL checkpoint not found.")

    with open("simulation_detailed.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
