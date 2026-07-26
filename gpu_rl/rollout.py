"""
Unified rollout driver for RL training and evaluation.

Design principles
-----------------
1. One control flow for both training and evaluation (no more three divergent loops).
2. Reward = JCT delta on completion + small wait penalty when GPUs idle with jobs waiting.
3. Placements (solo/share/preempt) happen WITHOUT advancing simulation time;
   only a "wait" or failed action calls env.step({}) to advance the clock.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from gpu_env import Environment
from gpu_rl.candidate_builder import build_candidates, candidate_feature_matrix
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.ppo import RolloutStep


def _summarize(env: Environment) -> Dict[str, float]:
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    makespan = max(j.completion_time for j in env.finished_jobs) if env.finished_jobs else 0.0
    return {
        "jobs_finished": len(env.finished_jobs),
        "avg_jct": sum(jcts) / len(jcts) if jcts else 0.0,
        "makespan": makespan,
        "min_jct": min(jcts) if jcts else 0.0,
        "max_jct": max(jcts) if jcts else 0.0,
    }


def run_episode(
    policy: CandidateActorCritic,
    env: Environment,
    *,
    deterministic: bool,
    collect: bool,
    reward_scale: float = 1000.0,       # kept for caller compatibility, unused
    sjf_bsbf_makespan: Optional[float] = None,  # kept for caller compatibility, unused
    makespan_lam: float = 0.5,          # kept for caller compatibility, unused
    load_estimate: float = 1.0,         # kept for caller compatibility, unused
    sjf_job_jcts: Optional[Dict[int, float]] = None,  # per-job SJF-BSBF JCT as reward baseline
    reward_mode: str = "tail",          # "tail" = weight by tail position, "mean" = old behavior
    device: Optional[torch.device] = None,
    candidate_mode: str = "expanded",
    feature_mode: str = "expanded",
    max_steps: int = 30000,
    preempt_epsilon: float = 0.0,       # probability to force-select a preemption candidate
    preempt_shaping_coef: float = 0.40, # immediate reward coefficient for beneficial preemptions
) -> Tuple[List[RolloutStep], Dict[str, float], Environment]:
    """
    Run one episode.  Returns (steps, summary, env).

    Reward: JCT delta on completion + small wait penalty.
    Baseline: SJF-BSBF per-job JCT when sjf_job_jcts is provided (direct
    comparison signal), otherwise solo JCT (num_iters * t_iter_solo()).

    reward_mode:
      "tail" (default): weight = clip(baseline_jct / median_base, 1.0, 6.0)
                       so improving a tail job earns more than improving median job.
      "mean":           no weighting (backward-compatible old behavior).
    """
    device = device or torch.device("cpu")
    obs = env.observe()
    done = False
    steps: List[RolloutStep] = []

    prev_finished_ids = set()
    JCT_REWARD_SCALE = 0.03
    jct_acc = 0.0
    wait_acc = 0.0

    median_base = 0.0
    if reward_mode == "tail" and sjf_job_jcts:
        jct_values = list(sjf_job_jcts.values())
        if jct_values:
            median_base = float(np.median(jct_values))

    while not done and len(steps) < max_steps:
        cands = build_candidates(
            obs,
            env.interference_model,
            include_wait=True,
            candidate_mode=candidate_mode,
            feature_mode=feature_mode,
        )

        feats_np = candidate_feature_matrix(cands)
        feats_t = torch.as_tensor(feats_np, dtype=torch.float32, device=device)

        with torch.no_grad():
            # Always use temp=1.0 so the stored log_prob matches evaluate_action's
            # temperature-free distribution — mismatch was driving entropy explosion.
            a_t, logp_t, v_t, _ = policy.act(feats_t, deterministic=deterministic, temperature=1.0)

        idx = int(a_t.item())
        cand = cands[idx]

        # Epsilon-greedy preemption forcing: when training and epsilon fires,
        # override the sampled action with the best available preemption candidate.
        # The log_prob is computed under the current policy (not the epsilon
        # distribution) so the PPO importance ratio stays valid.
        if collect and preempt_epsilon > 0.0 and not deterministic:
            preempt_idxs = [i for i, c in enumerate(cands) if c.kind == "preempt"]
            if preempt_idxs and random.random() < preempt_epsilon:
                idx = preempt_idxs[0]
                cand = cands[idx]
                # Re-compute log_prob for the forced index under current policy
                with torch.no_grad():
                    logits, v_t = policy(feats_t)
                    dist = torch.distributions.Categorical(logits=logits)
                    logp_t = dist.log_prob(torch.tensor(idx, device=device))

        # --- Execute action without advancing simulation time ---
        acted = False
        step_reward = 0.0

        if cand.kind == "preempt" and cand.job_id is not None:
            r = next((j for j in env.running_jobs if j.job_id == cand.job_id), None)
            if r is not None:
                # Immediate SRPT shaping reward: credit the time we save by
                # evicting the longest-running job for the shortest pending job.
                # Only positive when the preemption is a clear SRPT win.
                if collect:
                    pending = list(obs["pending_jobs"])
                    if pending:
                        shortest = min(pending, key=lambda j: j.remaining_solo_time())
                        gain = max(0.0, r.remaining_solo_time() - shortest.remaining_solo_time())
                        # Normalise by baseline JCT of the victim so the signal is
                        # dimensionless and comparable across workloads.
                        base_victim = (sjf_job_jcts or {}).get(r.job_id,
                                       r.num_iters * r.t_iter_solo()) or 1.0
                        step_reward = preempt_shaping_coef * gain / max(base_victim, 1.0)
                env._preempt_job(r)
                obs = env.observe()
                acted = True

        elif cand.kind in ("solo", "share") and cand.job_id is not None and cand.decision is not None:
            job = next((j for j in env.pending_jobs if j.job_id == cand.job_id), None)
            if job is not None:
                env.pending_jobs.remove(job)
                env._start_job(job, cand.decision)
                obs = env.observe()
                acted = True

        if acted:
            if collect:
                steps.append(RolloutStep(
                    features=feats_np,
                    action=idx,
                    log_prob=float(logp_t.item()),
                    value=float(v_t.item()),
                    reward=step_reward,
                    done=False,
                ))
            # Loop back immediately — more placements may be possible at the same time.
            continue

        # --- Wait / failed action: advance simulation clock ---
        obs, _, done = env.step({})

        step_reward = 0.0
        pending = len(env.pending_jobs)
        free_gpus = len(env.cluster.free_gpus)
        total_gpus = len(env.cluster.gpus)
        if pending > 0 and free_gpus > 0:
            val = -0.005 * (free_gpus / total_gpus)
            step_reward += val
            wait_acc += abs(val)
            
        if collect:
            current_finished_ids = {j.job_id for j in env.finished_jobs}
            newly_finished_ids   = current_finished_ids - prev_finished_ids

            for job in env.finished_jobs:
                if job.job_id in newly_finished_ids:
                    actual_jct = job.completion_time - job.arrival_time
                    if sjf_job_jcts is not None and job.job_id in sjf_job_jcts:
                        baseline_jct = sjf_job_jcts[job.job_id]
                    else:
                        baseline_jct = job.num_iters * job.t_iter_solo()
                    jct_delta = math.log(baseline_jct / max(actual_jct, 1e-6))
                    if reward_mode == "tail" and median_base > 0:
                        weight = min(baseline_jct / median_base, 6.0)
                        weight = max(weight, 1.0)
                    else:
                        weight = 1.0
                    val = jct_delta * weight * JCT_REWARD_SCALE
                    step_reward += val
                    jct_acc += abs(val)

            prev_finished_ids = current_finished_ids

            # Record the wait as its own step so PPO gets independent gradient
            # signal on idle decisions, not folded into the preceding placement.
            steps.append(RolloutStep(
                features=feats_np, action=idx, log_prob=float(logp_t.item()),
                value=float(v_t.item()), reward=step_reward, done=done,
            ))

    # --- Finalise ---
    if collect and steps:
        steps[-1].done = True

    return steps, _summarize(env), env
