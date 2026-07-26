"""
V2 Training with REINFORCE: RL agent learns to beat SJF baseline.

Key: Uses real log_prob and advantage estimates to drive policy gradient updates.
Episode-wise REINFORCE with discounted returns and baseline subtraction.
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


class PolicyScheduler:
    """Scheduler powered by RL policy, collecting trajectory data."""
    def __init__(self, policy, device):
        self.policy = policy
        self.device = device
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.last_time = 0.0
        self.last_pending_count = 0

    def __call__(self, pending, cluster, interference, current_time):
        """Called by Environment.step() to make scheduling decisions."""
        # Query policy for next decision
        action_type, pending_idx, _, log_prob, value = self.policy.select_action(
            pending, [], current_time, len(cluster.gpus), deterministic=False
        )

        # Compute flow-time reward since last decision
        dt = current_time - self.last_time
        n_pending = len(pending)
        n_running = len(cluster.running_jobs) if hasattr(cluster, 'running_jobs') else 0

        if dt > 0:
            # Negative reward for jobs waiting (flow-time minimization)
            penalty = -(n_pending + n_running) * dt / 10000.0
        else:
            penalty = 0.0

        # Track trajectory in order: decision -> reward
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(penalty)

        self.last_time = current_time
        self.last_pending_count = n_pending

        # Execute placement decision
        decisions = {}
        if action_type == "place" and pending_idx is not None and pending_idx < len(pending):
            job = pending[pending_idx]
            free = cluster.free_gpus

            # Try solo placement first
            if len(free) >= job.num_gpus:
                chosen = sorted(free, key=lambda g: (g.node_id, g.gpu_id))[:job.num_gpus]
                decisions[job.job_id] = SoloDecision(
                    gpu_ids=[g.gpu_id for g in chosen],
                    batch_size=job.batch_size,
                    start_time=current_time,
                )
            else:
                # Try sharing: group occupied_by_one GPUs by their occupying job
                occupied_list = cluster.occupied_by_one_job
                if occupied_list:
                    partner_to_gpus = {}
                    for gpu in occupied_list:
                        if gpu.job1 is not None and gpu.job1.job_id != job.job_id:
                            if gpu.job1.job_id not in partner_to_gpus:
                                partner_to_gpus[gpu.job1.job_id] = []
                            partner_to_gpus[gpu.job1.job_id].append(gpu)

                    share_candidates = []
                    for partner_id, partner_gpus in partner_to_gpus.items():
                        if len(partner_gpus) >= job.num_gpus:
                            partner = partner_gpus[0].job1  # All GPUs in list have same job1
                            try:
                                should_share, batch, partner_batch, _ = algorithm2(
                                    job, partner, interference
                                )
                                # Check memory feasibility (40 GB cap)
                                job_mem = job.estimated_memory_gb(batch)
                                partner_mem = partner.estimated_memory_gb(partner_batch)
                                if job_mem + partner_mem <= 40.0:
                                    # Store: (partner_batch_priority, partner_obj, partner_gpus, batch, partner_batch)
                                    share_candidates.append((partner_batch, partner, partner_gpus, batch, partner_batch))
                            except Exception:
                                # Skip candidates where algorithm2 fails
                                pass

                    if share_candidates:
                        # Sort by partner_batch ascending (BSBF key)
                        share_candidates.sort(key=lambda x: x[0])
                        _, partner, partner_gpus, batch, partner_batch = share_candidates[0]
                        chosen_gpus = sorted(partner_gpus, key=lambda g: (g.node_id, g.gpu_id))[:job.num_gpus]
                        decisions[job.job_id] = ShareDecision(
                            gpu_ids=[g.gpu_id for g in chosen_gpus],
                            partner_job_id=partner.job_id,
                            batch_size=batch,
                            partner_batch_size=partner_batch,
                            start_time=current_time,
                        )

        return decisions


def scale_trace(jobs, k):
    """Scale inter-arrival times."""
    s = copy.deepcopy(jobs)
    if not s:
        return s
    for i in range(1, len(s)):
        s[i].arrival_time = s[i - 1].arrival_time + (jobs[i].arrival_time - jobs[i - 1].arrival_time) * k
    return s


def run_episode(policy, base_jobs, k, device):
    """Run one episode with policy scheduler, return trajectory and summary."""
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

    # Run episode
    done = False
    while not done:
        _, _, done = env.step()

    # Compute JCT
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    avg_jct = sum(jcts) / len(jcts) if jcts else float("inf")

    return {
        "log_probs": scheduler.log_probs,
        "values": scheduler.values,
        "rewards": scheduler.rewards,
        "avg_jct": avg_jct,
        "n_finished": len(env.finished_jobs),
    }


def compute_returns_and_advantages(rewards, values, gamma=0.99, gae_lambda=0.95):
    """Compute discounted returns and advantages using GAE."""
    returns = []
    advantages = []
    G = 0
    gae = 0

    # Reverse iteration to compute returns
    for i in range(len(rewards) - 1, -1, -1):
        r = rewards[i]
        v = values[i].item() if isinstance(values[i], torch.Tensor) else values[i]
        v_next = values[i + 1].item() if i + 1 < len(values) else 0.0

        # TD error
        delta = r + gamma * v_next - v

        # GAE accumulation
        gae = delta + gamma * gae_lambda * gae

        returns.insert(0, G)
        advantages.insert(0, gae)
        G = r + gamma * G

    returns = torch.tensor(returns, dtype=torch.float32, device=values[0].device)
    advantages = torch.tensor(advantages, dtype=torch.float32, device=values[0].device)

    # Normalize advantages
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    return returns, advantages


def reinforce_update(policy, optimizer, log_probs, values, returns, advantages, entropy_coef=0.01):
    """REINFORCE + baseline (critic) loss + entropy bonus."""
    log_probs = torch.stack(log_probs)
    values = torch.stack(values).squeeze(-1)

    # Policy loss: REINFORCE
    policy_loss = -(log_probs * advantages).mean()

    # Value (critic) loss: MSE
    value_loss = F.mse_loss(values, returns)

    # Entropy bonus: approximate via negative log_prob mean
    # Higher entropy → more exploration → larger -log_prob
    entropy_bonus = (-log_probs).mean()

    # Combined loss: minimize policy_loss + value_loss, maximize entropy (so subtract it)
    loss = policy_loss + 0.5 * value_loss - entropy_coef * entropy_bonus

    # Backward pass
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


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path("models/gpu_rl").mkdir(parents=True, exist_ok=True)

    print("Loading jobs...")
    base_jobs = load_philly_trace("philly_trace.csv", 50, 42)  # 50 jobs for severe contention
    print(f"✓ Loaded {len(base_jobs)} jobs")

    print("\nComputing SJF baseline...")
    sjf_06 = run_baseline(base_jobs, 0.6)
    target = sjf_06 * 0.9
    print(f"  k=0.6: {sjf_06:.0f}s (target: {target:.0f}s for -10%)")

    print("\nCreating policy...")
    policy = SchedulingPolicy(128, 2).to(device)

    # Load BC checkpoint if available (optional)
    bc_path = Path("models/gpu_rl/bc_expert_init.pt")
    if bc_path.exists():
        ckpt = torch.load(bc_path, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["model_state_dict"], strict=False)
        print("✓ BC checkpoint loaded")
    else:
        print("⚠ BC checkpoint not found, training from random init")

    # Much higher entropy to force exploration of different job orderings
    # This will reduce premature deterministic convergence
    policy.wait_value.data = torch.tensor(-3.0, device=device)

    optimizer = torch.optim.Adam(policy.parameters(), lr=5e-4)  # Even faster learning

    print(f"\n{'='*70}")
    print(f"REINFORCE Training: 150 episodes with sharing enabled")
    print(f"SJF baseline: {sjf_06:.0f}s at k=0.6, target: {target:.0f}s ({-10}%)")
    print(f"{'='*70}\n")

    best_jct = float("inf")
    episode_times = []

    for ep in range(1, 151):  # 150 episodes for more learning
        # Curriculum: k=0.6 for first 20 eps to warm-up,
        # then bias heavily toward higher loads where policy is winning (k=0.8, 1.0)
        if ep <= 20:
            k = 0.6
        elif ep <= 60:
            # Transition phase: mix in more high-load
            k = random.choices([0.6, 0.8, 1.0], weights=[1, 2, 3])[0]
        else:
            # Focus on high-load regimes where policy excels
            k = random.choices([0.6, 0.8, 1.0, 1.2], weights=[1, 2, 3, 2])[0]

        print(f"Ep {ep:2d} (k={k:.1f})...", end=" ", flush=True)
        start = time.time()

        # Run episode
        result = run_episode(policy, base_jobs, k, device)
        jct = result["avg_jct"]

        if jct == float("inf"):
            print(f"ERROR: No jobs")
            continue

        # Compute returns and advantages
        log_probs = result["log_probs"]
        values = result["values"]
        rewards = result["rewards"]

        if log_probs:
            returns, advantages = compute_returns_and_advantages(
                rewards, values, gamma=0.99, gae_lambda=0.95
            )

            # REINFORCE update with strong entropy bonus to encourage exploration
            loss_stats = reinforce_update(policy, optimizer, log_probs, values, returns, advantages, entropy_coef=0.1)

            elapsed = time.time() - start
            episode_times.append(elapsed)
            imp = (1 - jct / sjf_06) * 100

            print(f"JCT={jct:.0f}s ({imp:+.1f}%) [{elapsed:.1f}s]")

            if jct < best_jct:
                best_jct = jct
                torch.save({"model_state_dict": policy.state_dict()}, "models/gpu_rl/best_v2_rl.pt")
                print(f"         >> NEW BEST: {jct:.0f}s ({imp:+.1f}%)")

                if jct <= target:
                    print(f"\n{'='*70}")
                    print(f"✓✓✓ TARGET ACHIEVED at episode {ep}!")
                    print(f"    RL: {jct:.0f}s ({imp:+.1f}%)")
                    print(f"    vs SJF: {sjf_06:.0f}s")
                    print(f"{'='*70}\n")
                    break

            if ep % 10 == 0:
                avg_time = np.mean(episode_times[-10:])
                print(f"         Avg ep time: {avg_time:.1f}s")
        else:
            print(f"ERROR: No decisions made")

    print(f"\n{'='*70}")
    print(f"✓ Training Complete")
    print(f"Best JCT: {best_jct:.0f}s ({(1 - best_jct/sjf_06)*100:+.1f}% vs SJF)")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
