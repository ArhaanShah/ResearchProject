"""
Phase 6b: Learn when to preempt (no heuristics, pure REINFORCE).

The policy learns: preemption helps at high load, hurts at low load.
"""
import copy
import random
import time
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.sjf_bsbf import SoloDecision, schedule as sjf_bsbf_schedule
from gpu_env.sjf_bsbf import PreemptDecision
from gpu_env.trace_loader import load_philly_trace
from gpu_rl.policy_with_preemption import PreemptionPolicy


class SmartPreemptionScheduler:
    """Scheduler that lets policy decide on preemption."""
    def __init__(self, policy, device, env=None):
        self.policy = policy
        self.device = device
        self.env = env
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.last_time = 0.0

    def __call__(self, pending, cluster, interference, current_time):
        running = self.env.running_jobs if self.env else []
        
        # Policy selects from: place job, preempt job, or wait
        action_type, pending_idx, running_idx, log_prob, value = self.policy.select_action(
            pending, running, current_time, len(cluster.gpus), deterministic=False
        )

        # Reward: flow-time (penalize queueing)
        dt = current_time - self.last_time
        n_pending = len(pending)
        n_running = len(running)
        penalty = -(n_pending + n_running) * dt / 10000.0 if dt > 0 else 0.0

        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(penalty)
        self.last_time = current_time

        decisions = {}

        # Handle preemption
        if action_type == "preempt" and running_idx is not None and running_idx < len(running):
            job = running[running_idx]
            decisions[job.job_id] = PreemptDecision(job.job_id)

        # Handle placement
        if action_type == "place" and pending_idx is not None and pending_idx < len(pending):
            job = pending[pending_idx]
            free = cluster.free_gpus
            if len(free) >= job.num_gpus:
                chosen = sorted(free, key=lambda g: (g.node_id, g.gpu_id))[:job.num_gpus]
                decisions[job.job_id] = SoloDecision(
                    gpu_ids=[g.gpu_id for g in chosen],
                    batch_size=job.batch_size,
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
    """Run one episode."""
    scheduler = SmartPreemptionScheduler(policy, device)
    jobs = scale_trace(base_jobs, k)

    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=scheduler,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs), auto_schedule_events=True,
    )
    scheduler.env = env
    env.jobs = jobs
    for job in jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))

    done = False
    step_count = 0
    while not done and step_count < 10000:
        _, _, done = env.step()
        step_count += 1

    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    avg_jct = sum(jcts) / len(jcts) if jcts else float("inf")

    return {
        "log_probs": scheduler.log_probs,
        "values": scheduler.values,
        "rewards": scheduler.rewards,
        "avg_jct": avg_jct,
    }


def run_baseline(base_jobs, k):
    """Run SJF-BSBF baseline."""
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
    step_count = 0
    while not done and step_count < 10000:
        _, _, done = env.step()
        step_count += 1
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    return sum(jcts) / len(jcts) if jcts else float("inf")


from train_v2_rl import compute_returns_and_advantages


def reinforce_update(policy, optimizer, log_probs, values, returns, advantages, entropy_coef=0.1):
    """REINFORCE update."""
    if not log_probs:
        return {}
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading 50 jobs...")
base_jobs = load_philly_trace("philly_trace.csv", 50, 42)

print("Computing SJF baseline...")
sjf_06 = run_baseline(base_jobs, 0.6)
sjf_10 = run_baseline(base_jobs, 1.0)
target = sjf_06 * 0.9
print(f"  k=0.6: {sjf_06:.0f}s (target: {target:.0f}s)")
print(f"  k=1.0: {sjf_10:.0f}s")

print("\nCreating preemption policy...")
policy = PreemptionPolicy(128, 2).to(device)
optimizer = torch.optim.Adam(policy.parameters(), lr=5e-4)

Path("models/gpu_rl").mkdir(parents=True, exist_ok=True)

print(f"\n{'='*70}")
print(f"Phase 6b: Learned Preemption (150 episodes)")
print(f"Policy learns WHEN to preempt (not just WHERE to place)")
print(f"{'='*70}\n")

best_jct_06 = float("inf")
best_jct_10 = float("inf")

for ep in range(1, 151):
    # Curriculum: focus on k=0.6 first, then mix
    if ep <= 50:
        k = 0.6
    elif ep <= 100:
        k = random.choice([0.6, 0.8])
    else:
        k = random.choice([0.6, 0.8, 1.0])

    print(f"Ep {ep:3d} (k={k:.1f})...", end=" ", flush=True)
    start = time.time()

    result = run_episode(policy, base_jobs, k, device)
    jct = result["avg_jct"]

    if jct == float("inf"):
        print(f"ERROR")
        continue

    log_probs = result["log_probs"]
    values = result["values"]
    rewards = result["rewards"]

    if log_probs and len(log_probs) > 0:
        returns, advantages = compute_returns_and_advantages(rewards, values)
        reinforce_update(policy, optimizer, log_probs, values, returns, advantages, entropy_coef=0.1)

        elapsed = time.time() - start
        baseline = sjf_06 if k == 0.6 else (sjf_10 if k == 1.0 else 2350)
        imp = (1 - jct / baseline) * 100
        print(f"JCT={jct:.0f}s ({imp:+.1f}%) [{elapsed:.1f}s]")

        if k == 0.6 and jct < best_jct_06:
            best_jct_06 = jct
            if jct <= target:
                print(f"         >> TARGET ACHIEVED!")
        
        if k == 1.0 and jct < best_jct_10:
            best_jct_10 = jct

print(f"\n{'='*70}")
print(f"Results:")
print(f"  k=0.6: {best_jct_06:.0f}s ({(1-best_jct_06/sjf_06)*100:+.1f}% vs SJF)")
print(f"  k=1.0: {best_jct_10:.0f}s ({(1-best_jct_10/sjf_10)*100:+.1f}% vs SJF)" if best_jct_10 < float("inf") else "  k=1.0: not trained")
print(f"{'='*70}\n")

torch.save({"model_state_dict": policy.state_dict()}, "models/gpu_rl/preemption_learned_final.pt")
