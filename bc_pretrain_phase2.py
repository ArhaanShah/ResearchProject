"""
Behavior Cloning pre-training against the FIXED SJF-BSBF scheduler.

Runs the RL environment with SJF-BSBF as the oracle, records (features, action_idx)
pairs where action_idx is the candidate that best matches SJF-BSBF's sequential
scheduling decision, then trains the CandidateActorCritic to imitate.

Output: models/gpu_rl/bc_sjf_fixed_init.pt
"""
from __future__ import annotations

import copy
import json
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.env import TickEvent
from gpu_env.job import DDLJob
from gpu_env.sjf_bsbf import schedule as sjf_schedule, SoloDecision, ShareDecision
from gpu_rl import FEATURE_DIM
from gpu_rl.candidate_builder import build_candidates, candidate_feature_matrix
from gpu_rl.policy import CandidateActorCritic

from train_final_rl import dict_to_job, load_json_jobs

AGING_ALPHA = 0.6


def scale_jobs_load(jobs: List[DDLJob], xi: float) -> List[DDLJob]:
    compression = 1.0 / max(0.1, xi)
    scaled = copy.deepcopy(jobs)
    for j in scaled:
        j.arrival_time *= compression
    return scaled


def make_env(jobs: List[DDLJob]) -> Environment:
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=None,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs), auto_schedule_events=False,
    )
    env.jobs = copy.deepcopy(jobs)
    env.pending_jobs = []
    env.running_jobs = []
    env.finished_jobs = []
    env.wall_time = 0.0
    env.max_time = float("inf")
    env.timeline.reset()
    env.cluster.reset()
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(180.0, TickEvent())
    return env


def aging_sjf_bsbf_oracle_idx(cands, obs, imodel, alpha=0.6) -> int:
    """
    Return the candidate index according to an aging-SJF-BSBF oracle.

    Orders pending jobs by: remaining_solo_time - alpha * age
    where age = now - arrival_time. This penalizes starved tail jobs.

    Strategy (non-preemptive, same as the fixed SJF-BSBF):
      1. If the aging-SJF ordered shortest job has free GPUs -> solo placement.
      2. Otherwise fall back to SJF-BSBF's sharing decisions via sjf_schedule.
      3. If nothing applies -> wait.
    """
    cluster = obs["cluster"]
    pending = list(obs["pending_jobs"])
    running = list(obs["running_jobs"])
    now = float(obs["time"])

    if not pending:
        return next((i for i, c in enumerate(cands) if c.kind == "wait"), len(cands) - 1)

    def aging_sjf_key(job):
        age = max(0.0, now - job.arrival_time)
        return job.remaining_solo_time() - alpha * age

    pending_aging = sorted(pending, key=aging_sjf_key)
    shortest = pending_aging[0]
    free_count = len(cluster.free_gpus)

    if free_count >= shortest.num_gpus:
        for i, cand in enumerate(cands):
            if cand.kind == "solo" and cand.job_id == shortest.job_id:
                return i

    sjf_decisions: Dict[int, object] = sjf_schedule(
        pending, cluster, imodel, now
    )
    for i, cand in enumerate(cands):
        if cand.job_id is None or cand.job_id not in sjf_decisions:
            continue
        dec = sjf_decisions[cand.job_id]
        if isinstance(dec, SoloDecision) and cand.kind == "solo":
            return i
        if isinstance(dec, ShareDecision) and cand.kind == "share":
            share_dec = cand.decision
            if isinstance(share_dec, ShareDecision) and share_dec.partner_job_id == dec.partner_job_id:
                return i

    return next((i for i, c in enumerate(cands) if c.kind == "wait"), len(cands) - 1)


def collect_bc_episode(
    jobs: List[DDLJob],
    imodel,
    candidate_mode: str = "expanded",
    feature_mode: str = "expanded",
    max_steps: int = 30000,
) -> List[Tuple[np.ndarray, int]]:
    """
    Run SJF-BSBF oracle through an episode and collect (features, action_idx) pairs.
    """
    env = make_env(jobs)
    obs = env.observe()
    done = False
    dataset: List[Tuple[np.ndarray, int]] = []
    steps = 0

    while not done and steps < max_steps:
        cands = build_candidates(
            obs, imodel, include_wait=True,
            candidate_mode=candidate_mode, feature_mode=feature_mode,
        )
        feats = candidate_feature_matrix(cands)
        idx = aging_sjf_bsbf_oracle_idx(cands, obs, imodel)
        # Only record steps where the oracle has a real choice (2+ candidates).
        # Single-candidate steps are trivially "wait" and add noise without signal.
        if len(cands) > 1:
            dataset.append((feats, idx))

        cand = cands[idx]

        if cand.kind in ("solo", "share") and cand.job_id is not None and cand.decision is not None:
            job = next((j for j in env.pending_jobs if j.job_id == cand.job_id), None)
            if job is not None:
                env.pending_jobs.remove(job)
                env._start_job(job, cand.decision)
                obs = env.observe()
                steps += 1
                continue

        # wait / no-op
        obs, _, done = env.step({})
        steps += 1

    return dataset


def pad_batch(mats: List[np.ndarray], device):
    B = len(mats)
    L = max(m.shape[0] for m in mats)
    F = mats[0].shape[1]
    feats = torch.zeros(B, L, F, dtype=torch.float32)
    mask  = torch.zeros(B, L, dtype=torch.bool)
    for i, m in enumerate(mats):
        n = m.shape[0]
        feats[i, :n] = torch.as_tensor(m, dtype=torch.float32)
        mask[i, :n]  = True
    return feats.to(device), mask.to(device)


def train_bc(
    policy: CandidateActorCritic,
    dataset: List[Tuple[np.ndarray, int]],
    device,
    epochs: int = 6,
    batch_size: int = 64,
    lr: float = 3e-4,
) -> None:
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    policy.train()
    idxs = list(range(len(dataset)))

    # Class weights: penalise "wait" less (it's the majority), preempt more
    wait_idx = -1  # can't know statically, use uniform weight
    weight = torch.ones(1, dtype=torch.float32, device=device)  # placeholder

    for ep in range(epochs):
        random.shuffle(idxs)
        total_loss = total_correct = total = 0
        for start in range(0, len(idxs), batch_size):
            chunk = idxs[start:start + batch_size]
            mats = [dataset[j][0] for j in chunk]
            targets = torch.as_tensor(
                [dataset[j][1] for j in chunk], dtype=torch.long, device=device
            )
            feats, mask = pad_batch(mats, device)
            logits, _ = policy.forward_batch(feats, mask)

            # Mask logits of padding positions so cross-entropy only considers valid candidates
            INF = 1e9
            logits_masked = logits.masked_fill(~mask, -INF)
            seq_len = logits.shape[1]
            targets_clamped = targets.clamp(0, seq_len - 1)
            loss = F.cross_entropy(logits_masked, targets_clamped)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

            preds = logits_masked.argmax(dim=1)
            total_correct += (preds == targets_clamped).sum().item()
            total_loss += loss.item() * len(chunk)
            total += len(chunk)

        acc = total_correct / max(1, total)
        print(f"  BC epoch {ep+1}/{epochs}: loss={total_loss/max(1,total):.4f} acc={acc:.3f}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    windows = load_json_jobs("trace-data/philly_windows_50_100.json")
    imodel = PaperMeasuredInterference()

    # Collect BC data from 300 training windows at a mix of load levels
    n_windows = 300
    xi_dist = [
        (0.40, 0.8, 1.2),   # 40% low load
        (0.35, 1.2, 1.8),   # 35% medium load
        (0.25, 1.8, 2.5),   # 25% high load
    ]
    sampled_windows = random.choices(windows, k=n_windows)

    print(f"Collecting BC data from {n_windows} episodes...")
    all_data: List[Tuple[np.ndarray, int]] = []
    for i, w in enumerate(sampled_windows):
        r = random.random()
        if r < 0.40:
            xi = random.uniform(0.8, 1.2)
        elif r < 0.75:
            xi = random.uniform(1.2, 1.8)
        else:
            xi = random.uniform(1.8, 2.5)
        jobs = scale_jobs_load(w, xi)
        data = collect_bc_episode(jobs, imodel)
        all_data.extend(data)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{n_windows} episodes collected, {len(all_data)} steps total")

    print(f"Total BC steps: {len(all_data)}")

    # Count action type distribution
    wait_count = share_count = solo_count = other_count = 0
    # (can't easily get kind here since we only recorded the index)
    # Just report action index statistics
    indices = [d[1] for d in all_data]
    print(f"Action index: min={min(indices)} max={max(indices)} mean={sum(indices)/len(indices):.1f}")

    # Build and train the policy
    policy = CandidateActorCritic(
        feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4
    ).to(device)

    print("\nBC pre-training...")
    train_bc(policy, all_data, device, epochs=8, batch_size=64, lr=3e-4)

    # Save checkpoint
    save_path = "models/gpu_rl/bc_tail_init.pt"
    torch.save({"model_state_dict": policy.state_dict()}, save_path)
    print(f"\nSaved aging-SJF-BSBF BC checkpoint to {save_path}")

    # Quick evaluation
    from train_phase2_fixed import evaluate_all_loads, make_env as make_env2
    from train_final_rl import dict_to_job
    with open("trace-data/philly_eval_240.json") as f:
        val_jobs = [dict_to_job(j) for j in json.load(f)]
    print("\nBC model evaluation:")
    res = evaluate_all_loads(policy, val_jobs, device)
    for k, v in res.items():
        print(f"  {k}: {v:+.1f}%")


if __name__ == "__main__":
    main()
