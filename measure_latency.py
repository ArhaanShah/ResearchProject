import time
import json
import numpy as np
import torch

from gpu_env.trace_loader import load_philly_trace
from gpu_env import Environment, PaperMeasuredInterference
from gpu_rl.policy import CandidateActorCritic
from gpu_rl import FEATURE_DIM
from gpu_rl.candidate_builder import build_candidates, candidate_feature_matrix

def main():
    device = torch.device("cpu") # Latency usually measured on CPU for scheduling to be realistic unless they use GPU scheduling
    policy = CandidateActorCritic(feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4).to(device)
    
    # Load BC checkpoint just for having realistic weights
    ckpt = torch.load("models/gpu_rl/contended_best.pt", map_location=device)
    if "model_state_dict" in ckpt:
        policy.load_state_dict(ckpt["model_state_dict"])
    else:
        policy.load_state_dict(ckpt)
    policy.eval()

    jobs = load_philly_trace("philly_trace.csv", num_jobs=240, seed=42)
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=None,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs), auto_schedule_events=False,
    )
    env.jobs = jobs
    for job in jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
        
    obs = env.observe()
    done = False
    
    latencies = []
    
    while not done:
        cands = build_candidates(obs, env.interference_model, include_wait=True)
        if not cands:
            obs, _, done = env.step({})
            continue
            
        feats_np = candidate_feature_matrix(cands)
        feats_t = torch.as_tensor(feats_np, dtype=torch.float32, device=device)
        
        # Measure scheduling latency
        t0 = time.perf_counter()
        with torch.no_grad():
            a_t, _, _, _ = policy.act(feats_t, deterministic=True)
        latencies.append(time.perf_counter() - t0)
        
        idx = int(a_t.item())
        cand = cands[idx]
        
        acted = False
        if cand.kind == "preempt" and cand.job_id is not None:
            r = next((j for j in env.running_jobs if j.job_id == cand.job_id), None)
            if r is not None:
                env._preempt_job(r)
                obs = env.observe()
                acted = True
        elif cand.kind in ("solo", "share") and cand.job_id is not None and cand.decision is not None:
            job = next((j for j in env.pending_jobs if j.job_id == cand.job_id), None)
            if job is not None:
                env.pending_jobs.remove(job)
                env._start_job(job, cand.decision)
                obs = env.observe()
                acted = True
                
        if not acted:
            obs, _, done = env.step({})

    print(f"Measured {len(latencies)} scheduling decisions.")
    print(f"Median latency: {np.median(latencies)*1000:.2f} ms")
    print(f"P99 latency:    {np.percentile(latencies, 99)*1000:.2f} ms")

if __name__ == "__main__":
    main()
