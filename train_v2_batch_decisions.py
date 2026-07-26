"""
Phase 5: Policy controls batch size decisions during placement.

Instead of just reordering jobs, policy can reduce batch sizes under high load
to fit more concurrent jobs, reducing overall makespan.

Action space: place_job(i, batch_scale) where batch_scale in [0.5, 0.75, 1.0]
"""
import copy
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.sjf_bsbf import SoloDecision, ShareDecision, schedule as sjf_bsbf_schedule
from gpu_env.theorem1 import algorithm2
from gpu_env.trace_loader import load_philly_trace

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class BatchScalePolicy(nn.Module):
    """Policy that selects job AND batch scale."""
    def __init__(self, hidden_dim=128, num_layers=2):
        super().__init__()
        
        from gpu_rl.policy_v2 import JobGraphEncoder
        self.encoder = JobGraphEncoder(5, hidden_dim, num_layers)
        
        # Placement scores
        self.placement_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        
        # Batch scale head: output 3 logits for [0.5, 0.75, 1.0]
        self.batch_scale_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),  # 3 batch scale options
        )
        
        self.wait_value = nn.Parameter(torch.tensor(-3.0))
        
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
    
    def select_action(self, pending_jobs, running_jobs, now, total_gpus, deterministic=False):
        """
        Select (job_idx, batch_scale_idx, log_prob, value).
        batch_scale_idx in [0,1,2] -> [0.5, 0.75, 1.0]
        """
        if pending_jobs:
            pending_emb = self.encoder(pending_jobs, now, total_gpus)
            placement_logits = self.placement_head(pending_emb).squeeze(-1)
            n_pending = len(pending_jobs)
        else:
            placement_logits = torch.zeros(0, device=self.wait_value.device)
            n_pending = 0
        
        # Joint action: [place_job_0@scale0, place_job_0@scale1, place_job_0@scale2, ..., wait]
        # Total actions: n_pending * 3 + 1
        joint_logits_list = []
        
        if n_pending > 0:
            for i in range(n_pending):
                job_emb = pending_emb[i:i+1]  # shape (1, hidden_dim)
                batch_scale_logits = self.batch_scale_head(job_emb).squeeze(0)  # shape (3,)
                joint_logits_list.extend([
                    placement_logits[i] + batch_scale_logits[0],  # job i @ 0.5
                    placement_logits[i] + batch_scale_logits[1],  # job i @ 0.75
                    placement_logits[i] + batch_scale_logits[2],  # job i @ 1.0
                ])
        
        # Add wait action
        joint_logits_list.append(self.wait_value)
        joint_logits = torch.stack(joint_logits_list)
        joint_probs = F.softmax(joint_logits, dim=0)
        dist = torch.distributions.Categorical(probs=joint_probs)
        
        if deterministic:
            action_idx = torch.argmax(joint_logits).item()
        else:
            action_idx = dist.sample().item()
        
        log_prob = dist.log_prob(torch.tensor(action_idx, device=joint_logits.device))
        
        # Decode action
        if action_idx < n_pending * 3:
            job_idx = action_idx // 3
            batch_scale_idx = action_idx % 3
            action_type = "place"
        else:
            job_idx = None
            batch_scale_idx = None
            action_type = "wait"
        
        # Value estimate
        if pending_jobs:
            state_emb = pending_emb.mean(dim=0)
        else:
            state_emb = torch.zeros(128, device=self.wait_value.device)
        value_estimate = self.value_head(state_emb.unsqueeze(0)).squeeze(0)
        
        return action_type, job_idx, batch_scale_idx, log_prob, value_estimate

class BatchScaleScheduler:
    """Scheduler with batch scale control."""
    def __init__(self, policy, device):
        self.policy = policy
        self.device = device
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.last_time = 0.0
    
    def __call__(self, pending, cluster, interference, current_time):
        batch_scales = [0.5, 0.75, 1.0]
        
        action_type, job_idx, batch_scale_idx, log_prob, value = self.policy.select_action(
            pending, [], current_time, len(cluster.gpus), deterministic=False
        )
        
        # Flow-time reward
        dt = current_time - self.last_time
        n_pending = len(pending)
        n_running = len(cluster.running_jobs) if hasattr(cluster, 'running_jobs') else 0
        penalty = -(n_pending + n_running) * dt / 10000.0 if dt > 0 else 0.0
        
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(penalty)
        self.last_time = current_time
        
        decisions = {}
        if action_type == "place" and job_idx is not None and job_idx < len(pending):
            job = pending[job_idx]
            batch_scale = batch_scales[batch_scale_idx]
            scaled_batch = max(1, int(job.batch_size * batch_scale))
            
            free = cluster.free_gpus
            if len(free) >= job.num_gpus:
                chosen = sorted(free, key=lambda g: (g.node_id, g.gpu_id))[:job.num_gpus]
                decisions[job.job_id] = SoloDecision(
                    gpu_ids=[g.gpu_id for g in chosen],
                    batch_size=scaled_batch,
                    start_time=current_time,
                )
        
        return decisions

def scale_trace(jobs, k):
    s = copy.deepcopy(jobs)
    if not s:
        return s
    for i in range(1, len(s)):
        s[i].arrival_time = s[i - 1].arrival_time + (jobs[i].arrival_time - jobs[i - 1].arrival_time) * k
    return s

def run_episode(policy, base_jobs, k, device):
    scheduler = BatchScaleScheduler(policy, device)
    jobs = scale_trace(base_jobs, k)
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=scheduler,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs), auto_schedule_events=True,
    )
    env.jobs = jobs
    for job in jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    done = False
    while not done:
        _, _, done = env.step()
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    avg_jct = sum(jcts) / len(jcts) if jcts else float("inf")
    return {
        "log_probs": scheduler.log_probs,
        "values": scheduler.values,
        "rewards": scheduler.rewards,
        "avg_jct": avg_jct,
    }

def run_baseline(base_jobs, k):
    jobs = scale_trace(base_jobs, k)
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=sjf_bsbf_schedule,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs), auto_schedule_events=True,
    )
    env.jobs = jobs
    for job in jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    done = False
    while not done:
        _, _, done = env.step()
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    return sum(jcts) / len(jcts) if jcts else float("inf")

def compute_returns_and_advantages(rewards, values, gamma=0.99, gae_lambda=0.95):
    from train_v2_rl import compute_returns_and_advantages as orig_fn
    return orig_fn(rewards, values, gamma, gae_lambda)

def reinforce_update(policy, optimizer, log_probs, values, returns, advantages, entropy_coef=0.1):
    log_probs = torch.stack(log_probs)
    values = torch.stack(values).squeeze(-1)
    policy_loss = -(log_probs * advantages).mean()
    value_loss = F.mse_loss(values, returns)
    entropy_bonus = (-log_probs).mean()
    loss = policy_loss + 0.5 * value_loss - entropy_coef * entropy_bonus
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    optimizer.step()
    return {"loss": loss.item()}

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

print("Loading 50 jobs...")
base_jobs = load_philly_trace("philly_trace.csv", 50, 42)

print("Computing baseline...")
sjf_06 = run_baseline(base_jobs, 0.6)
target = sjf_06 * 0.9
print(f"  SJF k=0.6: {sjf_06:.0f}s, target: {target:.0f}s")

print("\nCreating batch-scale policy...")
policy = BatchScalePolicy(128, 2).to(device)
optimizer = torch.optim.Adam(policy.parameters(), lr=5e-4)

print(f"\n{'='*70}")
print(f"Phase 5: Batch Scale Control (100 episodes)")
print(f"{'='*70}\n")

best_jct = float("inf")

for ep in range(1, 101):
    k = random.choice([0.6, 0.8, 1.0])
    print(f"Ep {ep:3d} (k={k:.1f})...", end=" ", flush=True)
    
    result = run_episode(policy, base_jobs, k, device)
    jct = result["avg_jct"]
    
    if jct == float("inf"):
        print("ERROR")
        continue
    
    log_probs = result["log_probs"]
    values = result["values"]
    rewards = result["rewards"]
    
    if log_probs:
        returns, advantages = compute_returns_and_advantages(rewards, values)
        reinforce_update(policy, optimizer, log_probs, values, returns, advantages)
        
        imp = (1 - jct / sjf_06) * 100 if k == 0.6 else None
        msg = f"JCT={jct:.0f}s"
        if imp is not None:
            msg += f" ({imp:+.1f}%)"
        print(msg)
        
        if jct < best_jct:
            best_jct = jct
            torch.save({"model_state_dict": policy.state_dict()}, "models/gpu_rl/batch_scale.pt")

print(f"\n{'='*70}")
print(f"✓ Phase 5 Complete: best={best_jct:.0f}s")
print(f"{'='*70}\n")
