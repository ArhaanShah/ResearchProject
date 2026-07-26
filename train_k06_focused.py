"""
Phase 4: Focused training on k=0.6 regime with stronger entropy regularization.

Goal: Escape local optimum where policy matches SJF and break through -10% target.
Strategy: High entropy (0.2), aggressive learning rate, heavy curriculum weight on k=0.6.
"""
import copy
import random
import time
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.sjf_bsbf import SoloDecision, ShareDecision, schedule as sjf_bsbf_schedule
from gpu_env.theorem1 import algorithm2
from gpu_env.trace_loader import load_philly_trace
from gpu_rl.policy_v2 import SchedulingPolicy
from train_v2_rl import PolicyScheduler, compute_returns_and_advantages, scale_trace

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def run_episode(policy, base_jobs, k, device):
    """Run one episode."""
    scheduler = PolicyScheduler(policy, device)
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
    """Run SJF baseline."""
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

def reinforce_update(policy, optimizer, log_probs, values, returns, advantages, entropy_coef=0.2):
    """REINFORCE with strong entropy to force exploration."""
    log_probs = torch.stack(log_probs)
    values = torch.stack(values).squeeze(-1)
    
    policy_loss = -(log_probs * advantages).mean()
    value_loss = F.mse_loss(values, returns)
    entropy_bonus = (-log_probs).mean()
    
    # Much higher entropy coefficient to escape local optimum
    loss = policy_loss + 0.5 * value_loss - entropy_coef * entropy_bonus
    
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    optimizer.step()
    
    return {
        "loss": loss.item(),
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy_bonus": entropy_bonus.item(),
    }

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

print("Loading 50 jobs...")
base_jobs = load_philly_trace("philly_trace.csv", 50, 42)

print("Computing SJF baseline at k=0.6...")
sjf_06 = run_baseline(base_jobs, 0.6)
target = sjf_06 * 0.9
print(f"  SJF k=0.6: {sjf_06:.0f}s")
print(f"  Target: {target:.0f}s (-10%)")

print("\nLoading best checkpoint...")
policy = SchedulingPolicy(128, 2).to(device)
ckpt = torch.load("models/gpu_rl/best_v2_rl.pt", map_location=device, weights_only=False)
policy.load_state_dict(ckpt["model_state_dict"])
policy.wait_value.data = torch.tensor(-3.0, device=device)

# Aggressive learning for focused training
optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)

print(f"\n{'='*70}")
print(f"Phase 4: k=0.6-Focused Training (200 episodes)")
print(f"Strategy: entropy_coef=0.2, LR=1e-3, wait_value=-3.0")
print(f"{'='*70}\n")

best_jct = float("inf")
episode_times = []

for ep in range(1, 201):
    # Always k=0.6 for focused learning
    k = 0.6
    
    print(f"Ep {ep:3d} (k=0.6)...", end=" ", flush=True)
    start = time.time()
    
    result = run_episode(policy, base_jobs, k, device)
    jct = result["avg_jct"]
    
    if jct == float("inf"):
        print(f"ERROR: No jobs")
        continue
    
    log_probs = result["log_probs"]
    values = result["values"]
    rewards = result["rewards"]
    
    if log_probs:
        returns, advantages = compute_returns_and_advantages(rewards, values, gamma=0.99, gae_lambda=0.95)
        
        # Strong entropy to force exploration
        loss_stats = reinforce_update(policy, optimizer, log_probs, values, returns, advantages, entropy_coef=0.2)
        
        elapsed = time.time() - start
        episode_times.append(elapsed)
        imp = (1 - jct / sjf_06) * 100
        
        print(f"JCT={jct:.0f}s ({imp:+.1f}%) [{elapsed:.1f}s]")
        
        if jct < best_jct:
            best_jct = jct
            torch.save({"model_state_dict": policy.state_dict()}, "models/gpu_rl/best_k06_focused.pt")
            print(f"         >> NEW BEST: {jct:.0f}s ({imp:+.1f}%)")
            
            if jct <= target:
                print(f"\n{'='*70}")
                print(f"✓✓✓ TARGET ACHIEVED at episode {ep}!")
                print(f"    RL: {jct:.0f}s ({imp:+.1f}%)")
                print(f"    vs SJF: {sjf_06:.0f}s")
                print(f"{'='*70}\n")
                break
        
        if ep % 20 == 0:
            avg_time = np.mean(episode_times[-20:])
            print(f"         Avg ep time: {avg_time:.1f}s")

print(f"\n{'='*70}")
print(f"✓ Phase 4 Complete")
print(f"Best JCT: {best_jct:.0f}s ({(1 - best_jct/sjf_06)*100:+.1f}% vs SJF at k=0.6)")
print(f"{'='*70}\n")
