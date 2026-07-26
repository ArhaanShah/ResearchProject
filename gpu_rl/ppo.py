from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Dict, List, Optional

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fifo import build_exact_workload, fifo_schedule, run_workload, sjf_schedule_no_sharing
from gpu_env import Environment, PaperMeasuredInterference, schedule as sjf_bsbf_schedule
from gpu_rl.candidate_builder import build_candidates, candidate_feature_matrix
from gpu_rl.policy import CandidateActorCritic


@dataclass
class RolloutStep:
    features: np.ndarray
    action: int
    log_prob: float
    value: float
    reward: float
    done: bool


def make_env(
    seed: int,
    num_jobs: int = 30,
    num_servers: int = 4,
    gpus_per_server: int = 4,
    with_poisson_arrivals: bool = True,
    mean_arrival: float = 71.0,
    scheduler=None,
) -> Environment:
    jobs = build_exact_workload(
        seed=seed,
        with_poisson_arrivals=with_poisson_arrivals,
        mean_arrival=mean_arrival,
        num_jobs=num_jobs,
    )
    env = Environment(
        num_servers=num_servers,
        gpus_per_server=gpus_per_server,
        scheduler=scheduler,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
        auto_schedule_events=scheduler is not None,
    )
    env.jobs = jobs
    env.pending_jobs = []
    env.running_jobs = []
    env.finished_jobs = []
    env.wall_time = 0.0
    env.max_time = float("inf")
    env.timeline.reset()
    env.cluster.reset()
    for job in jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    return env


def summarize_env(env: Environment) -> Dict[str, float]:
    jcts = [job.completion_time - job.arrival_time for job in env.finished_jobs]
    return {
        "jobs_finished": len(env.finished_jobs),
        "avg_jct": sum(jcts) / len(jcts) if jcts else 0.0,
        "makespan": max(job.completion_time for job in env.finished_jobs) if env.finished_jobs else 0.0,
        "min_jct": min(jcts) if jcts else 0.0,
        "max_jct": max(jcts) if jcts else 0.0,
    }


def run_policy_episode(
    policy: CandidateActorCritic,
    seed: int,
    num_jobs: int = 30,
    num_servers: int = 4,
    gpus_per_server: int = 4,
    with_poisson_arrivals: bool = True,
    mean_arrival: float = 71.0,
    deterministic: bool = False,
    reward_scale: float = 1000.0,
    max_steps: int = 10000,
    device: Optional[torch.device] = None,
    collect: bool = True,
    candidate_mode: str = "expanded",
    feature_mode: str = "expanded",
):
    device = device or torch.device("cpu")
    env = make_env(seed, num_jobs, num_servers, gpus_per_server, with_poisson_arrivals, mean_arrival)
    obs = env.observe()
    done = False
    steps: List[RolloutStep] = []

    while not done and len(steps) < max_steps:
        candidates = build_candidates(
            obs,
            env.interference_model,
            candidate_mode=candidate_mode,
            feature_mode=feature_mode,
        )
        features_np = candidate_feature_matrix(candidates)
        features_t = torch.as_tensor(features_np, dtype=torch.float32, device=device)
        with torch.no_grad():
            action_t, log_prob_t, value_t, _ = policy.act(features_t, deterministic=deterministic)
        action_idx = int(action_t.item())
        selected = candidates[action_idx]
        next_obs, reward, done = env.step(selected.to_env_action())
        scaled_reward = float(reward) / max(1.0, reward_scale)
        if collect:
            steps.append(
                RolloutStep(
                    features=features_np,
                    action=action_idx,
                    log_prob=float(log_prob_t.item()),
                    value=float(value_t.item()),
                    reward=scaled_reward,
                    done=done,
                )
            )
        obs = next_obs

    return steps, summarize_env(env), env


def compute_returns_advantages(
    steps: List[RolloutStep],
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Dict[str, np.ndarray]:
    returns = np.zeros(len(steps), dtype=np.float32)
    advantages = np.zeros(len(steps), dtype=np.float32)
    next_value = 0.0
    next_advantage = 0.0

    for idx in reversed(range(len(steps))):
        mask = 0.0 if steps[idx].done else 1.0
        delta = steps[idx].reward + gamma * next_value * mask - steps[idx].value
        advantages[idx] = delta + gamma * gae_lambda * mask * next_advantage
        returns[idx] = advantages[idx] + steps[idx].value
        next_value = steps[idx].value
        next_advantage = advantages[idx]

    if len(advantages) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    return {"returns": returns, "advantages": advantages}


def ppo_update(
    policy: CandidateActorCritic,
    optimizer: torch.optim.Optimizer,
    steps: List[RolloutStep],
    clip_ratio: float = 0.2,
    value_coef: float = 0.25,
    entropy_coef: float = 0.02,
    train_epochs: int = 10,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    max_grad_norm: float = 1.0,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    if not steps:
        return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
    device = device or torch.device("cpu")
    targets = compute_returns_advantages(steps, gamma=gamma, gae_lambda=gae_lambda)
    old_log_probs = torch.as_tensor([step.log_prob for step in steps], dtype=torch.float32, device=device)
    returns = torch.as_tensor(targets["returns"], dtype=torch.float32, device=device)
    advantages = torch.as_tensor(targets["advantages"], dtype=torch.float32, device=device)

    metrics = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
    for _ in range(train_epochs):
        log_probs = []
        values = []
        entropies = []
        for step in steps:
            features = torch.as_tensor(step.features, dtype=torch.float32, device=device)
            action = torch.as_tensor(step.action, dtype=torch.long, device=device)
            log_prob, value, entropy = policy.evaluate_action(features, action)
            log_probs.append(log_prob)
            values.append(value)
            entropies.append(entropy)

        log_probs_t = torch.stack(log_probs)
        values_t = torch.stack(values)
        entropy_t = torch.stack(entropies).mean()
        ratio = torch.exp(log_probs_t - old_log_probs)
        clipped_ratio = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio)
        policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()
        value_loss = F.mse_loss(values_t, returns)
        loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_t

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
        optimizer.step()

        metrics = {
            "loss": float(loss.item()),
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(entropy_t.item()),
        }
    return metrics


def baseline_results(
    seed: int,
    num_jobs: int,
    num_servers: int = 4,
    gpus_per_server: int = 4,
    with_poisson_arrivals: bool = True,
    mean_arrival: float = 71.0,
) -> Dict[str, Dict[str, float]]:
    jobs = build_exact_workload(
        seed=seed, with_poisson_arrivals=with_poisson_arrivals, mean_arrival=mean_arrival, num_jobs=num_jobs
    )
    import sys
    sys.path.append("/home/devarsh/Work/ResearchProject")
    from tiresias import tiresias_schedule
    
    return {
        "fifo": {k: v for k, v in run_workload(copy.deepcopy(jobs), fifo_schedule, num_servers, gpus_per_server).items() if k != "env"},
        "sjf": {k: v for k, v in run_workload(copy.deepcopy(jobs), sjf_schedule_no_sharing, num_servers, gpus_per_server).items() if k != "env"},
        "sjf_bsbf": {k: v for k, v in run_workload(copy.deepcopy(jobs), sjf_bsbf_schedule, num_servers, gpus_per_server).items() if k != "env"},
        "tiresias": {k: v for k, v in run_workload(copy.deepcopy(jobs), tiresias_schedule, num_servers, gpus_per_server, tick_interval=10.0).items() if k != "env"},
    }
