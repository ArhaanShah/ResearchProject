"""
Phase 6 Optimized: Preemption with performance fixes.

Key optimization: Avoid re-encoding jobs on every scheduler call.
Use a simpler action selection for preemption (based on job age/remaining time).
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
from gpu_rl.policy_v2 import SchedulingPolicy  # Use simpler policy


class SimplePreemptionScheduler:
    """Lightweight preemption scheduler."""
    def __init__(self, policy, device, env=None):
        self.policy = policy
        self.device = device
        self.env = env
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.last_time = 0.0
        self.preempt_counter = 0

    def __call__(self, pending, cluster, interference, current_time):
        running = self.env.running_jobs if self.env else []

        # Use simpler action selection: just placement + occasional preemption
        action_type, pending_idx, _, log_prob, value = self.policy.select_action(
            pending, [], current_time, len(cluster.gpus), deterministic=False
        )

        # Add simple preemption heuristic: if queuing builds up, preempt oldest long job
        should_preempt = False
        preempt_job = None
        if len(pending) >= 3 and len(running) > 0 and self.preempt_counter < 5:
            # Find longest-running job (good candidate for preemption)
            oldest = min(running, key=lambda j: j.start_time) if running else None
            if oldest and oldest.remaining_iters() > 100:  # Only preempt if long job
                should_preempt = True
                preempt_job = oldest
                self.preempt_counter += 1

        # Reward: penalize queue buildup
        dt = current_time - self.last_time
        n_pending = len(pending)
        n_running = len(running)
        penalty = -(n_pending + n_running) * dt / 10000.0 if dt > 0 else 0.0

        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(penalty)
        self.last_time = current_time

        decisions = {}

        # Apply preemption if heuristic triggered
        if should_preempt and preempt_job:
            decisions[preempt_job.job_id] = PreemptDecision(preempt_job.job_id)

        # Then place pending job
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
    scheduler = SimplePreemptionScheduler(policy, device)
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
    while not done:
        _, _, done = env.step()
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    return sum(jcts) / len(jcts) if jcts else float("inf")


from train_v2_rl import compute_returns_and_advantages


def reinforce_update(policy, optimizer, log_probs, values, returns, advantages, entropy_coef=0.1):
    """REINFORCE update."""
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
target = sjf_06 * 0.9
print(f"  k=0.6: {sjf_06:.0f}s (target: {target:.0f}s for -10%)")

print("\nCreating policy...")
policy = SchedulingPolicy(128, 2).to(device)
optimizer = torch.optim.Adam(policy.parameters(), lr=5e-4)
policy.wait_value.data = torch.tensor(-3.0, device=device)

Path("models/gpu_rl").mkdir(parents=True, exist_ok=True)

print(f"\n{'='*70}")
print(f"Phase 6: Optimized Preemption (100 episodes)")
print(f"{'='*70}\n")

best_jct = float("inf")

for ep in range(1, 101):
    k = 0.6 if ep <= 50 else random.choice([0.6, 0.8, 1.0])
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

    if log_probs:
        returns, advantages = compute_returns_and_advantages(rewards, values)
        reinforce_update(policy, optimizer, log_probs, values, returns, advantages)

        elapsed = time.time() - start
        imp = (1 - jct / sjf_06) * 100
        print(f"JCT={jct:.0f}s ({imp:+.1f}%) [{elapsed:.1f}s]")

        if jct < best_jct:
            best_jct = jct
            torch.save({"model_state_dict": policy.state_dict()}, "models/gpu_rl/preemption_simple_best.pt")
            if jct <= target:
                print(f"\n✓✓✓ TARGET ACHIEVED!")
                break

print(f"\n{'='*70}")
print(f"Best: {best_jct:.0f}s ({(1 - best_jct/sjf_06)*100:+.1f}% vs SJF)")
print(f"{'='*70}\n")
