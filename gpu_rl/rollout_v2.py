"""
Rollout driver for policy_v2 (direct placement + preemption decisions).

Key difference from rollout.py:
- Policy makes explicit placement and preemption decisions
- No candidate generation; decisions are made directly
- Cleaner reward attribution per decision
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from gpu_env import Environment
from gpu_rl.policy_v2 import SchedulingPolicy


@dataclass
class RolloutStep:
    """Single decision and its reward."""
    action_type: str  # "place", "preempt", or "wait"
    pending_idx: Optional[int]
    preempt_idx: Optional[int]
    reward: float
    done: bool
    log_prob: float = 0.0
    value: float = 0.0


def run_episode(
    policy: SchedulingPolicy,
    env: Environment,
    *,
    deterministic: bool = False,
    collect: bool = True,
    reward_scale: float = 1000.0,
    device: Optional[torch.device] = None,
    max_steps: int = 30000,
) -> Tuple[List[RolloutStep], Dict[str, float], Environment]:
    """
    Run one episode with direct placement/preemption decisions.

    Reward accounting:
    - Each placement (place/preempt): reward = 0 (no time advanced)
    - Wait action: reward = -N(t)*dt / reward_scale (time cost)
    - Terminal: add makespan penalty if needed
    """
    device = device or torch.device("cpu")
    obs = env.observe()
    done = False
    steps: List[RolloutStep] = []

    while not done and len(steps) < max_steps:
        pending = obs["pending_jobs"]
        running = obs["running_jobs"]
        now = obs["time"]
        cluster = obs["cluster"]
        total_gpus = len(cluster.gpus)

        # Policy selects action
        action_type, pending_idx, preempt_idx, _, _ = policy.select_action(
            pending, running, now, total_gpus, deterministic=deterministic
        )

        # Execute action
        acted = False

        if action_type == "place" and pending_idx is not None:
            # Attempt to place job
            job = pending[pending_idx]
            if len(cluster.free_gpus) >= job.num_gpus:
                from gpu_env.sjf_bsbf import SoloDecision
                chosen = sorted(cluster.free_gpus, key=lambda g: (g.node_id, g.gpu_id))[:job.num_gpus]
                decision = SoloDecision(
                    gpu_ids=[g.gpu_id for g in chosen],
                    batch_size=job.batch_size,
                    start_time=now,
                )
                env.pending_jobs.remove(job)
                env._start_job(job, decision)
                acted = True

        elif action_type == "preempt" and preempt_idx is not None:
            # Attempt to preempt running job
            if running and preempt_idx < len(running):
                job_to_preempt = running[preempt_idx]
                if job_to_preempt.preempt_count < 2:  # Anti-thrash cap
                    env._preempt_job(job_to_preempt)
                    acted = True

        if acted:
            # Action succeeded; no time advance, reward = 0
            if collect:
                steps.append(RolloutStep(
                    action_type=action_type,
                    pending_idx=pending_idx,
                    preempt_idx=preempt_idx,
                    reward=0.0,
                    done=False,
                ))
            obs = env.observe()
            # Loop back for more placements at same time
            continue

        # --- Action failed or was wait: advance time ---
        n_in = len(pending) + len(running)
        t0 = env.wall_time
        obs, _, done = env.step({})
        dt = env.wall_time - t0
        time_cost = (n_in * dt) / max(1.0, reward_scale)

        if collect:
            steps.append(RolloutStep(
                action_type=action_type,
                pending_idx=pending_idx,
                preempt_idx=preempt_idx,
                reward=-time_cost,
                done=done,
            ))

    # Finalize episode
    if collect and steps:
        steps[-1].done = True

        # Add terminal JCT reward
        if env.finished_jobs:
            jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
            mean_jct = sum(jcts) / len(jcts)
            # Negative because we're minimizing JCT
            steps[-1].reward -= mean_jct / reward_scale

    return steps, _summarize(env), env


def _summarize(env: Environment) -> Dict[str, float]:
    """Summarize episode results."""
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    makespan = max(j.completion_time for j in env.finished_jobs) if env.finished_jobs else 0.0
    return {
        "jobs_finished": len(env.finished_jobs),
        "avg_jct": sum(jcts) / len(jcts) if jcts else 0.0,
        "makespan": makespan,
        "min_jct": min(jcts) if jcts else 0.0,
        "max_jct": max(jcts) if jcts else 0.0,
    }
