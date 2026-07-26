"""
Final RL Training Pipeline (3000-5000 episodes)
Implements offline JSON loading, class-weighted BC loss, high-load exclusive BC pre-training,
and PPO refinement over a huge variety of job loads and interferences.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.env import TickEvent
from gpu_env.job import DDLJob
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_rl import FEATURE_DIM
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.candidate_builder import build_candidates, candidate_feature_matrix
from gpu_rl.rollout import run_episode
from gpu_rl.ppo import compute_returns_advantages, RolloutStep

# Oracle function
from train_contended import srpt_choice, pad_batch, ppo_update_batched

def dict_to_job(d: dict) -> DDLJob:
    return DDLJob(
        job_id=d["job_id"],
        arrival_time=d["arrival_time"],
        num_gpus=d["num_gpus"],
        batch_size=d["batch_size"],
        num_iters=d["num_iters"],
        alpha_comp=d["alpha_comp"],
        beta_comp=d["beta_comp"],
        alpha_comm=d["alpha_comm"],
        beta_comm=d["beta_comm"],
        delta=d["delta"],
        msg_size=d["msg_size"],
        model_name=d["model_name"]
    )

def load_json_jobs(filepath: str) -> List[List[DDLJob]]:
    with open(filepath, "r") as f:
        data = json.load(f)
    return [[dict_to_job(j) for j in window] for window in data]

def scale_jobs_load(jobs: List[DDLJob], xi: float) -> List[DDLJob]:
    """Scale arrival times according to load parameter xi. 
    xi = 1.0 means no scaling.
    xi > 1.0 means higher load (compressed arrival times, compression = 1.0 / xi)."""
    compression = 1.0 / max(0.1, xi)
    scaled = copy.deepcopy(jobs)
    for j in scaled:
        j.arrival_time *= compression
    return scaled

def make_env(jobs: List[DDLJob]) -> Environment:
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

def sjf_bsbf_baseline(jobs: List[DDLJob]) -> Tuple[float, float]:
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=sjf_bsbf_schedule,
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
    avg = sum(jcts) / len(jcts) if jcts else 0.0
    ms = max((j.completion_time for j in env.finished_jobs), default=0.0)
    return avg, ms


def behavior_clone(
    policy: CandidateActorCritic, dataset: List[Tuple[np.ndarray, int]],
    device, epochs: int = 4, batch_size: int = 64, lr: float = 3e-4,
) -> None:
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    policy.train()
    idxs = list(range(len(dataset)))
    class_weights = torch.tensor([1.0, 3.0, 0.5, 5.0], dtype=torch.float32, device=device) # solo, share, wait, preempt
    
    for ep in range(epochs):
        random.shuffle(idxs)
        total_loss, total_correct, total = 0.0, 0, 0
        for start in range(0, len(idxs), batch_size):
            chunk = idxs[start:start + batch_size]
            mats = [dataset[j][0] for j in chunk]
            targets = torch.as_tensor([dataset[j][1] for j in chunk], dtype=torch.long, device=device)
            feats, mask = pad_batch(mats, device)
            logits, _ = policy.forward_batch(feats, mask)
            
            b_idx = torch.arange(len(chunk), device=device)
            target_flags = feats[b_idx, targets, 46:50]
            sample_weights = (target_flags * class_weights).sum(dim=1)
            
            loss_unreduced = F.cross_entropy(logits, targets, reduction="none")
            loss = (loss_unreduced * sample_weights).mean()
            
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item()) * len(chunk)
            total_correct += int((logits.argmax(dim=1) == targets).sum().item())
            total += len(chunk)
        print(f"  [BC ep {ep+1}/{epochs}] loss={total_loss/total:.4f} acc={total_correct/total:.3f}")

def evaluate(policy, val_jobs: List[DDLJob], device, compressions=[0.5, 1.0, 1.5, 2.0]) -> Dict[str, object]:
    policy.eval()
    djcts, dms = [], []
    detail = []
    
    for comp in compressions:
        xi = comp # user requested 0.5x, 1.0x, 1.5x, 2.0x load levels. load level == xi
        jobs = scale_jobs_load(val_jobs, xi)
        sjf_jct, sjf_ms = sjf_bsbf_baseline(jobs)
        _, summ, _ = run_episode(policy, make_env(jobs), deterministic=True, collect=False, device=device)
        dj = (1 - summ["avg_jct"] / sjf_jct) * 100 if sjf_jct else 0.0
        dm = (summ["makespan"] / sjf_ms - 1) * 100 if sjf_ms else 0.0
        djcts.append(dj); dms.append(dm)
        detail.append((xi, summ["avg_jct"], sjf_jct, dj, dm))
        
    return {
        "mean_djct": float(np.mean(djcts)),
        "mean_dms": float(np.mean(dms)),
        "detail": detail,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-data", type=str, default="trace-data/philly_windows_50_100.json")
    ap.add_argument("--val-data", type=str, default="trace-data/philly_eval_240.json")
    ap.add_argument("--bc-episodes", type=int, default=200) # Use 200 windows for BC data
    ap.add_argument("--ppo-episodes", type=int, default=3000)
    ap.add_argument("--ppo-batch", type=int, default=16) # Episodes per PPO update
    ap.add_argument("--val-freq", type=int, default=200)
    ap.add_argument("--out", type=str, default="models/gpu_rl/final_best.pt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading JSON windows...")
    windows = load_json_jobs(args.json_data)
    with open(args.val_data, "r") as f:
        val_jobs = [dict_to_job(j) for j in json.load(f)]
        
    policy = CandidateActorCritic(feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4).to(device)

    # 1. BC on HIGH LOAD only (1.0x - 2.0x)
    print(f"\nCollecting BC dataset from {args.bc_episodes} high-load episodes...")
    dataset = []
    for _ in range(args.bc_episodes):
        w = random.choice(windows)
        xi = random.uniform(1.0, 2.0) # HIGH LOAD ONLY
        jobs = scale_jobs_load(w, xi)
        env = make_env(jobs)
        obs = env.observe()
        done = False
        steps = 0
        while not done and steps < 60000:
            cands = build_candidates(obs, env.interference_model, include_wait=True)
            if not cands:
                obs, _, done = env.step({})
                continue
            feats = candidate_feature_matrix(cands)
            idx = srpt_choice(cands, obs)
            dataset.append((feats, idx))
            cand = cands[idx]
            acted = False
            if cand.kind == "preempt" and cand.job_id is not None:
                r = next((j for j in env.running_jobs if j.job_id == cand.job_id), None)
                if r is not None:
                    env._preempt_job(r); obs = env.observe(); acted = True
            elif cand.kind in ("solo", "share") and cand.job_id is not None:
                job = next((j for j in env.pending_jobs if j.job_id == cand.job_id), None)
                if job is not None:
                    env.pending_jobs.remove(job)
                    env._start_job(job, cand.decision)
                    obs = env.observe(); acted = True
            if acted:
                steps += 1
                continue
            obs, _, done = env.step({})
            steps += 1

    print("Behavior cloning with class weights...")
    behavior_clone(policy, dataset, device, epochs=8)
    
    res = evaluate(policy, val_jobs, device)
    print(f"After BC: mean dJCT vs SJF={res['mean_djct']:+.1f}%")
    best = res["mean_djct"]
    
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), args.out)

    # 2. PPO Refinement on Random Load (1.0x - 2.5x)
    print(f"\nPPO refinement for {args.ppo_episodes} episodes...")
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
    
    iters = args.ppo_episodes // args.ppo_batch
    ep_count = 0
    for it in range(1, iters + 1):
        batch_steps: List[RolloutStep] = []
        policy.eval()
        for _ in range(args.ppo_batch):
            w = random.choice(windows)
            xi = random.uniform(1.0, 2.5) # RANDOM LOAD 1.0 - 2.5
            jobs = scale_jobs_load(w, xi)
            
            sjf_jct, sjf_ms = sjf_bsbf_baseline(jobs)
            steps, _, _ = run_episode(
                policy, make_env(jobs), deterministic=False, collect=True,
                reward_scale=1000.0, sjf_bsbf_makespan=sjf_ms,
                makespan_lam=0.5, device=device,
            )
            batch_steps.extend(steps)
            ep_count += 1
            
        policy.train()
        m = ppo_update_batched(policy, optimizer, batch_steps, device, train_epochs=4)
        
        if it % max(1, args.val_freq // args.ppo_batch) == 0:
            res = evaluate(policy, val_jobs, device)
            flag = ""
            if res["mean_djct"] > best:
                best = res["mean_djct"]
                torch.save(policy.state_dict(), args.out)
                flag = " >> new best"
            print(f"[PPO ep {ep_count:4d}] loss={m['loss']:.3f} ent={m['entropy']:.3f} | "
                  f"val_dJCT={res['mean_djct']:+.1f}%{flag}")

    print(f"\nDone. Best mean dJCT: {best:+.1f}% saved to {args.out}")

if __name__ == "__main__":
    main()
