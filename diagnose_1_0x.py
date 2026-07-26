"""Diagnose scheduling decisions at 1.0x load."""
import torch
import random
import numpy as np
from gpu_env.trace_loader import load_philly_trace
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_env import Environment, PaperMeasuredInterference
from gpu_rl.policy import CandidateActorCritic
from gpu_rl import FEATURE_DIM
from train_final_rl import scale_jobs_load, dict_to_job
from gpu_rl.candidate_builder import build_candidates, candidate_feature_matrix
from gpu_rl.rollout import run_episode
import json

device = torch.device("cpu")
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

with open("trace-data/philly_eval_240.json", "r") as f:
    base_jobs = [dict_to_job(j) for j in json.load(f)]

jobs_1_0 = scale_jobs_load(base_jobs, 1.0)

print(f"Loaded {len(jobs_1_0)} jobs for load=1.0x")

import copy

def run_sjf(jobs):
    jobs_copy = copy.deepcopy(jobs)
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=sjf_bsbf_schedule,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs_copy), auto_schedule_events=True
    )
    env.jobs = jobs_copy
    for job in jobs_copy:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    
    done = False
    while not done:
        t, ev, done = env.step()
    
    job_start_times = {}
    for job in env.finished_jobs:
        job_start_times[job.job_id] = job.start_time
    
    return env, job_start_times

# 1. Run SJF
env_sjf, sjf_start_times = run_sjf(jobs_1_0)


# 2. Run RL
policy = CandidateActorCritic(feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4).to(device)
ckpt = torch.load("models/gpu_rl/ppo_phase2_fixed_best.pt", map_location=device)
state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
policy.load_state_dict(state_dict, strict=False)
policy.eval()

# Let's run it step-by-step
env_rl = Environment(
    num_servers=4, gpus_per_server=4, scheduler=None,
    interference_model=PaperMeasuredInterference(),
    num_jobs=len(jobs_1_0), auto_schedule_events=False
)
env_rl.jobs = copy.deepcopy(jobs_1_0)
for job in env_rl.jobs:
    env_rl.timeline.push(job.arrival_time, ("arrival", job.job_id))

done = False
steps = 0

rl_decisions = []

while not done and steps < 100000:
    obs = env_rl.observe()
    cands = build_candidates(obs, env_rl.interference_model, include_wait=True)
    if not cands:
        _, _, done = env_rl.step({})
        continue
    
    feats = candidate_feature_matrix(cands)
    with torch.no_grad():
        f_t, mask_t = torch.tensor(feats, dtype=torch.float32, device=device).unsqueeze(0), torch.ones(1, len(cands), dtype=torch.bool, device=device)
        logits, _ = policy.forward_batch(f_t, mask_t)
        idx = int(logits[0].argmax().item())
        
    cand = cands[idx]
    
    # Analyze the state: which jobs are waiting?
    waiting_jobs = [j.job_id for j in env_rl.pending_jobs]
    free_gpus = len(env_rl.cluster.free_gpus)
    
    if cand.kind in ("solo", "share") and cand.job_id is not None:
        job = next((j for j in env_rl.pending_jobs if j.job_id == cand.job_id), None)
        if job is not None:
            rl_decisions.append({
                "time": env_rl.wall_time,
                "action": f"start {cand.job_id} ({cand.kind} on {cand.decision})",
                "job_id": cand.job_id,
                "free_gpus": free_gpus,
                "waiting_jobs": waiting_jobs.copy(),
                "logits": {cands[i].job_id if cands[i].job_id else cands[i].kind: round(logits[0][i].item(), 2) for i in range(len(cands))}
            })
            env_rl.pending_jobs.remove(job)
            env_rl._start_job(job, cand.decision)
            steps += 1
            continue
            
    elif cand.kind == "wait":
        # Check if there are jobs that could have been scheduled
        schedulable = [c for c in cands if c.kind != "wait" and c.kind != "preempt"]
        if schedulable:
            rl_decisions.append({
                "time": env_rl.wall_time,
                "action": "wait",
                "job_id": None,
                "free_gpus": free_gpus,
                "waiting_jobs": waiting_jobs.copy(),
                "logits": {cands[i].job_id if cands[i].job_id else cands[i].kind: round(logits[0][i].item(), 2) for i in range(len(cands))}
            })
    
    _, _, done = env_rl.step({})
    steps += 1

print("\n--- Decision Log ---")
for dec in rl_decisions:
    if dec["action"] == "wait":
        print(f"T={dec['time']:4.0f} | Free GPUs: {dec['free_gpus']:2d} | Waiting Jobs: {dec['waiting_jobs']} | ACTION: WAIT | Wait>Jobs: {list(dec['logits'].keys())}")
    else:
        # Check what SJF did
        job_id = dec["job_id"]
        # Find which job in waiting_jobs has the shortest remaining time
        # SJF prioritizes shortest solo time
        sjf_choice = None
        min_time = float("inf")
        for jid in dec["waiting_jobs"]:
            j = next((x for x in jobs_1_0 if x.job_id == jid), None)
            if j:
                if j.remaining_solo_time() < min_time:
                    min_time = j.remaining_solo_time()
                    sjf_choice = jid
        
        print(f"T={dec['time']:4.0f} | Free GPUs: {dec['free_gpus']:2d} | ACTION: {dec['action'].upper()} | SJF would pick: {sjf_choice}")
        if job_id != sjf_choice:
            j_rl = next((x for x in jobs_1_0 if x.job_id == job_id), None)
            j_sjf = next((x for x in jobs_1_0 if x.job_id == sjf_choice), None)
            print(f"         └─> RL picked job {job_id} (len: {j_rl.remaining_solo_time():.0f}), SJF would pick {sjf_choice} (len: {j_sjf.remaining_solo_time():.0f})")

rl_jcts = [j.completion_time - j.arrival_time for j in env_rl.finished_jobs]
sjf_jcts = [j.completion_time - j.arrival_time for j in env_sjf.finished_jobs]

print(f"\n--- Performance Summary ---")
print(f"RL  Avg JCT: {sum(rl_jcts)/len(rl_jcts):.2f}")
print(f"SJF Avg JCT: {sum(sjf_jcts)/len(sjf_jcts):.2f}")
print(f"RL Jobs Completed: {len(env_rl.finished_jobs)}")
print(f"SJF Jobs Completed: {len(env_sjf.finished_jobs)}")
