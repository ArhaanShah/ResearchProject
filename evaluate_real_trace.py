import argparse
import copy
from pathlib import Path
import torch
import json
import sys

from gpu_env.trace_loader import load_philly_trace
from fifo import run_workload, fifo_schedule
from gpu_env import schedule as sjf_bsbf_schedule, Environment, PaperMeasuredInterference
from gpu_env.sjf_ffs import schedule as sjf_ffs_schedule
from gpu_env.pollux import run_pollux_workload
from gpu_rl.policy import CandidateActorCritic
from gpu_rl import FEATURE_DIM
from gpu_rl.rollout import run_episode

def run_rl_bsbf(jobs, policy):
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
    _, summary, env_out = run_episode(
        policy, env,
        deterministic=True,
        collect=False,
        device=device,
    )
    return summary["avg_jct"], summary["makespan"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=str, default="trace-data/parsed_philly.csv")
    parser.add_argument("--num-jobs", type=int, default=500)
    args = parser.parse_args()

    print(f"Loading {args.num_jobs} jobs from {args.trace}...")
    jobs = load_philly_trace(args.trace, num_jobs=args.num_jobs, seed=42)
    
    num_servers = 8
    gpus_per_server = 4
    print(f"Cluster: {num_servers} servers, {gpus_per_server} GPUs/server")
    
    results = {}
    
    print("\n[1/4] Evaluating FCFS...")
    fcfs = run_workload(copy.deepcopy(jobs), fifo_schedule, num_servers, gpus_per_server)
    results["FCFS"] = {k: fcfs[k] for k in ["jobs_finished", "avg_jct", "makespan"]}
    print("FCFS metrics:", results["FCFS"])
    
    print("\n[2/5] Evaluating SJF-BSBF...")
    sjf = run_workload(copy.deepcopy(jobs), sjf_bsbf_schedule, num_servers, gpus_per_server)
    results["SJF-BSBF"] = {k: sjf[k] for k in ["jobs_finished", "avg_jct", "makespan"]}
    print("SJF-BSBF metrics:", results["SJF-BSBF"])
    
    print("\n[3/5] Evaluating SJF-FFS...")
    sjf_ffs = run_workload(copy.deepcopy(jobs), sjf_ffs_schedule, num_servers, gpus_per_server)
    results["SJF-FFS"] = {k: sjf_ffs[k] for k in ["jobs_finished", "avg_jct", "makespan"]}
    print("SJF-FFS metrics:", results["SJF-FFS"])
    
    print("\n[4/5] Evaluating Pollux (Greedy)...")
    pollux = run_pollux_workload(copy.deepcopy(jobs), num_servers, gpus_per_server)
    results["Pollux"] = {k: pollux[k] for k in ["jobs_finished", "avg_jct", "makespan"]}
    print("Pollux metrics:", results["Pollux"])
    
    print("\n[5/5] Evaluating RL (PPO)...")
    device = torch.device("cpu")
    checkpoint_candidates = [
        Path("models/gpu_rl/ppo_phase2_fixed_best.pt"),
        Path("models/gpu_rl/ppo_phase2_best.pt"),
        Path("models/gpu_rl/contended_best.pt"),
        Path("models/gpu_rl/best.pt"),
        Path("models/gpu_rl/best_highload.pt"),
    ]
    policy_path = next((p for p in checkpoint_candidates if p.exists()), None)
    if policy_path is None:
        print("Error: no trained PPO checkpoint found")
        sys.exit(1)

    policy = CandidateActorCritic()
    ckpt = torch.load(policy_path, map_location=device, weights_only=False)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()
    print(f"Loaded RL policy from {policy_path}")
    
    avg_jct, makespan = run_rl_bsbf(copy.deepcopy(jobs), policy)
    results["RL"] = {"jobs_finished": len(jobs), "avg_jct": avg_jct, "makespan": makespan}
    print("RL metrics:", results["RL"])
        
    print("\n" + "="*50)
    print(f"{'Scheduler':<12} | {'Avg JCT (s)':<12} | {'Makespan (s)':<12}")
    print("-" * 50)
    for name, r in results.items():
        print(f"{name:<12} | {r['avg_jct']:<12.1f} | {r['makespan']:<12.1f}")
    print("="*50)
    
    with open("real_trace_results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
