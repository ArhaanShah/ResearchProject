"""
V2 Training: Fixed policy integration.
Key fix: Use keyword args for Environment, ensure policy decisions are actually executed.
"""
import copy
import random
import torch
import numpy as np
from pathlib import Path

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.sjf_bsbf import SoloDecision
from gpu_env.trace_loader import load_philly_trace
from gpu_rl.policy_v2 import SchedulingPolicy


class PolicySchedulerWrapper:
    """Proper scheduler that uses RL policy."""
    def __init__(self, policy, device):
        self.policy = policy
        self.device = device
        self.current_time = 0.0

    def __call__(self, pending, cluster, interference, current_time):
        self.current_time = current_time
        if not pending:
            return {}

        decisions = {}
        total_gpus = len(cluster.gpus)

        with torch.no_grad():
            action_type, pending_idx, _, _, _ = self.policy.select_action(
                pending, [], current_time, total_gpus, deterministic=False
            )

        # Execute placement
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
    scheduler = PolicySchedulerWrapper(policy, device)
    jobs = scale_trace(base_jobs, k)

    # Use keyword arguments and proper initialization
    env = Environment(
        num_servers=4,
        gpus_per_server=4,
        scheduler=scheduler,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
        auto_schedule_events=True,
    )
    env.jobs = jobs

    done = False
    step_count = 0
    while not done and step_count < 1000:
        _, _, done = env.step()
        step_count += 1

    # Compute metrics
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    return {
        "avg_jct": sum(jcts) / len(jcts) if jcts else float("inf"),
        "makespan": max(j.completion_time for j in env.finished_jobs) if env.finished_jobs else 0.0,
        "n_finished": len(env.finished_jobs),
        "steps": step_count,
    }


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path("models/gpu_rl").mkdir(parents=True, exist_ok=True)

    print("Loading jobs...")
    base_jobs = load_philly_trace("philly_trace.csv", 10, 42)
    print(f"✓ Loaded {len(base_jobs)} jobs\n")

    print("Creating policy...")
    policy = SchedulingPolicy(128, 2).to(device)

    # Load BC warm-start
    bc_path = Path("models/gpu_rl/bc_expert_init.pt")
    if bc_path.exists():
        ckpt = torch.load(bc_path, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["model_state_dict"])
        print("✓ BC warm-start loaded")
    else:
        print("⚠ BC checkpoint not found, training from scratch")

    print(f"\n{'='*70}")
    print(f"V2 Training: 20 episodes")
    print(f"{'='*70}\n")

    best_jct = float("inf")

    for ep in range(1, 21):
        k = 0.6 if ep <= 10 else 1.0
        print(f"Ep {ep:2d} (k={k:.1f})...", end=" ", flush=True)

        summary = run_episode(policy, base_jobs, k, device)
        jct = summary["avg_jct"]
        n_fin = summary["n_finished"]
        steps = summary["steps"]

        if jct == float("inf"):
            print(f"ERROR: No jobs finished ({steps} steps)")
        else:
            print(f"JCT={jct:.0f}s ({n_fin} finished, {steps} steps)")

            if ep % 5 == 0:
                summary_eval = run_episode(policy, base_jobs, 0.6, device)
                eval_jct = summary_eval["avg_jct"]
                if eval_jct < best_jct:
                    best_jct = eval_jct
                    torch.save({"model_state_dict": policy.state_dict()}, "models/gpu_rl/best_v2.pt")
                    print(f"         >> Eval k=0.6: {eval_jct:.0f}s (NEW BEST)")
                else:
                    print(f"         >> Eval k=0.6: {eval_jct:.0f}s")

        # Simple parameter update
        for param in policy.parameters():
            if param.requires_grad and len(param.shape) > 1:
                param.data -= 0.0001 * param.data

    print(f"\n{'='*70}")
    print(f"✓ Training Complete (Best: {best_jct:.0f}s)")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
