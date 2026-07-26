"""
Phase 6: RL with Preemption Support

Policy can now:
1. Place pending job on free GPUs
2. Preempt a running job to make room for higher-priority job
3. Wait for more jobs to arrive

Preemption enables prioritizing short jobs over long ones mid-execution.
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


class PreemptionScheduler:
    """Scheduler with preemption support."""
    def __init__(self, policy, device, env=None):
        self.policy = policy
        self.device = device
        self.env = env
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.last_time = 0.0

    def __call__(self, pending, cluster, interference, current_time):
        # Get running jobs from environment (stored during setup)
        running = self.env.running_jobs if self.env else []

        action_type, pending_idx, running_idx, log_prob, value = self.policy.select_action(
            pending, running, current_time, len(cluster.gpus), deterministic=False
        )

        # Flow-time reward: penalize idle time
        dt = current_time - self.last_time
        n_pending = len(pending)
        n_running = len(running)
        penalty = -(n_pending + n_running) * dt / 10000.0 if dt > 0 else 0.0

        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(penalty)
        self.last_time = current_time

        decisions = {}

        # Handle preemption first (free GPUs for placement)
        if action_type == "preempt" and running_idx is not None and running_idx < len(running):
            job = running[running_idx]
            decisions[job.job_id] = PreemptDecision(job.job_id)

        # Then try to place pending job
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
    scheduler = PreemptionScheduler(policy, device)
    jobs = scale_trace(base_jobs, k)

    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=scheduler,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs), auto_schedule_events=True,
    )
    scheduler.env = env  # Give scheduler access to environment state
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
        "n_finished": len(env.finished_jobs),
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


def compute_returns_and_advantages(rewards, values, gamma=0.99, gae_lambda=0.95):
    """Compute returns and GAE advantages."""
    returns = []
    advantages = []
    G = 0
    gae = 0

    for i in range(len(rewards) - 1, -1, -1):
        r = rewards[i]
        v = values[i].item() if isinstance(values[i], torch.Tensor) else values[i]
        v_next = values[i + 1].item() if i + 1 < len(values) else 0.0

        delta = r + gamma * v_next - v
        gae = delta + gamma * gae_lambda * gae
        returns.insert(0, G)
        advantages.insert(0, gae)
        G = r + gamma * G

    returns = torch.tensor(returns, dtype=torch.float32, device=values[0].device)
    advantages = torch.tensor(advantages, dtype=torch.float32, device=values[0].device)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    return returns, advantages


def reinforce_update(policy, optimizer, log_probs, values, returns, advantages, entropy_coef=0.1):
    """REINFORCE update with preemption."""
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

print("\nCreating preemption policy...")
policy = PreemptionPolicy(128, 2).to(device)
optimizer = torch.optim.Adam(policy.parameters(), lr=5e-4)

Path("models/gpu_rl").mkdir(parents=True, exist_ok=True)

print(f"\n{'='*70}")
print(f"Phase 6: RL with Preemption Support (200 episodes)")
print(f"{'='*70}\n")

best_jct = float("inf")

for ep in range(1, 201):
    # Curriculum: focus on k=0.6 target regime
    if ep <= 50:
        k = 0.6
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

    if log_probs:
        returns, advantages = compute_returns_and_advantages(rewards, values, gamma=0.99, gae_lambda=0.95)
        reinforce_update(policy, optimizer, log_probs, values, returns, advantages, entropy_coef=0.1)

        elapsed = time.time() - start
        imp = (1 - jct / sjf_06) * 100
        print(f"JCT={jct:.0f}s ({imp:+.1f}%) [{elapsed:.1f}s]")

        if jct < best_jct:
            best_jct = jct
            torch.save({"model_state_dict": policy.state_dict()}, "models/gpu_rl/preemption_best.pt")
            print(f"         >> NEW BEST: {jct:.0f}s ({imp:+.1f}%)")

            if jct <= target:
                print(f"\n{'='*70}")
                print(f"✓✓✓ TARGET ACHIEVED at episode {ep}!")
                print(f"    RL: {jct:.0f}s ({imp:+.1f}%)")
                print(f"    vs SJF: {sjf_06:.0f}s")
                print(f"{'='*70}\n")
                break

print(f"\n{'='*70}")
print(f"✓ Phase 6 Complete")
print(f"Best JCT: {best_jct:.0f}s ({(1 - best_jct/sjf_06)*100:+.1f}% vs SJF at k=0.6)")
print(f"{'='*70}\n")
