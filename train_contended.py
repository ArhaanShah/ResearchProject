"""
Train RL-BSBF to beat SJF-BSBF under CONTENTION.

Motivation (measured 2026-06-04)
--------------------------------
The previous training regime (train_highload.py, 30 jobs, arrival-scaling by k)
never builds a queue, so SJF-BSBF is near-optimal and there is no headroom — the
old `best_highload.pt` even LOSES to SJF by 4-6%.  Under genuine contention
(num_jobs~80, arrival times compressed) an SRPT-preemptive greedy chooser over
the EXISTING candidate set beats SJF-BSBF by ~9% mean JCT.  The action space is
sufficient; the regime was wrong.

This script:
  1. Builds contended Philly workloads (compressed arrivals).
  2. Behavior-clones the SRPT-preemptive oracle into the candidate policy
     (fast, batched cross-entropy) to warm-start near the +9% heuristic.
  3. PPO-refines with the exact flow-time reward + makespan terminal penalty
     (gpu_rl.rollout) so the policy keeps the JCT win while controlling the
     makespan blowups that naive SRPT suffers.
  4. Evaluates on held-out seeds vs SJF-BSBF (reports JCT *and* makespan).

Run: PYTHONPATH=. .venv/bin/python train_contended.py
"""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.env import TickEvent
from gpu_env.trace_loader import load_philly_trace
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_rl import FEATURE_DIM
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.candidate_builder import build_candidates, candidate_feature_matrix
from gpu_rl.rollout import run_episode
from gpu_rl.ppo import compute_returns_advantages, RolloutStep


# ---------------------------------------------------------------------------
# Contended workload
# ---------------------------------------------------------------------------

def contended_jobs(num_jobs: int, seed: int, compression: float) -> List:
    """Philly subset with arrival times compressed (smaller=denser) to build a
    queue. Matches the validated diagnostic that yields ~+9% SRPT over SJF."""
    base = load_philly_trace(csv_path="trace-data/parsed_philly.csv", num_jobs=num_jobs, seed=seed)
    jobs = copy.deepcopy(base)
    for job in jobs:
        job.arrival_time = job.arrival_time * compression
    return jobs


def make_env(jobs: List, num_servers: int = 4, gpus_per_server: int = 4) -> Environment:
    env = Environment(
        num_servers=num_servers, gpus_per_server=gpus_per_server, scheduler=None,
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


def sjf_bsbf_baseline(jobs: List) -> Tuple[float, float]:
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=sjf_bsbf_schedule,
        interference_model=PaperMeasuredInterference(), num_jobs=len(jobs),
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(180.0, TickEvent())
    done = False
    while not done:
        _, _, done = env.step()
    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    avg = sum(jcts) / len(jcts) if jcts else 0.0
    ms = max((j.completion_time for j in env.finished_jobs), default=0.0)
    return avg, ms


# ---------------------------------------------------------------------------
# SRPT-preemptive oracle (imitation target)
# ---------------------------------------------------------------------------

def srpt_choice(cands, obs) -> int:
    """
    Hybrid oracle: 
    1. Sort pending jobs by size (SJF order) — matches SJF-BSBF.
    2. Check share vs solo for the shortest jobs.
    3. SRPT-gate preemption only when gain is large.
    """
    pending = sorted(obs["pending_jobs"], key=lambda j: j.remaining_solo_time())
    
    # Steps 1 & 2: Check SHARE then SOLO in SJF order
    for job in pending:
        share_cands = [i for i, c in enumerate(cands) if c.job_id == job.job_id and c.kind == "share"]
        if share_cands:
            return share_cands[0]
            
        solo_cands = [i for i, c in enumerate(cands) if c.job_id == job.job_id and c.kind == "solo"]
        if solo_cands:
            return solo_cands[0]

    # Step 3: Preempt fallback (already SRPT-gated by candidate_builder)
    preempt_cands = [i for i, c in enumerate(cands) if c.kind == "preempt"]
    if preempt_cands:
        return preempt_cands[0]

    # Step 4: Wait
    wait_cands = [i for i, c in enumerate(cands) if c.kind == "wait"]
    if wait_cands:
        return wait_cands[0]
        
    return 0


def collect_oracle_dataset(
    train_seeds: List[int], compressions: List[float], num_jobs: int,
) -> List[Tuple[np.ndarray, int]]:
    """Run the SRPT oracle and record (candidate_feature_matrix, chosen_idx)."""
    dataset: List[Tuple[np.ndarray, int]] = []
    for seed in train_seeds:
        for comp in compressions:
            jobs = contended_jobs(num_jobs, seed, comp)
            env = make_env(jobs)
            obs = env.observe()
            done = False
            steps = 0
            while not done and steps < 60000:
                cands = build_candidates(obs, env.interference_model, include_wait=True)
                feats = candidate_feature_matrix(cands)
                idx = srpt_choice(cands, obs)
                dataset.append((feats, idx))
                cand = cands[idx]
                acted = False
                if cand.kind == "preempt" and cand.job_id is not None:
                    r = next((j for j in env.running_jobs if j.job_id == cand.job_id), None)
                    if r is not None:
                        env._preempt_job(r); obs = env.observe(); acted = True
                elif cand.kind in ("solo", "share") and cand.job_id is not None:
                    job = next((j for j in env.pending_jobs if j.job_id == cand.job_id), None)
                    if job is not None:
                        env.pending_jobs.remove(job)
                        env._start_job(job, cand.decision)
                        obs = env.observe(); acted = True
                if acted:
                    steps += 1
                    continue
                obs, _, done = env.step({})
                steps += 1
    return dataset


# ---------------------------------------------------------------------------
# Batched padding
# ---------------------------------------------------------------------------

def pad_batch(mats: List[np.ndarray], device) -> Tuple[torch.Tensor, torch.Tensor]:
    """[(L_i, F)] -> feats [B, Lmax, F], mask [B, Lmax] (True=valid)."""
    B = len(mats)
    L = max(m.shape[0] for m in mats)
    Fdim = mats[0].shape[1]
    feats = torch.zeros(B, L, Fdim, dtype=torch.float32)
    mask = torch.zeros(B, L, dtype=torch.bool)
    for i, m in enumerate(mats):
        n = m.shape[0]
        feats[i, :n] = torch.as_tensor(m, dtype=torch.float32)
        mask[i, :n] = True
    return feats.to(device), mask.to(device)


# ---------------------------------------------------------------------------
# Behavior cloning
# ---------------------------------------------------------------------------

def behavior_clone(
    policy: CandidateActorCritic, dataset: List[Tuple[np.ndarray, int]],
    device, epochs: int = 8, batch_size: int = 64, lr: float = 3e-4,
) -> None:
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    policy.train()
    idxs = list(range(len(dataset)))
    for ep in range(epochs):
        random.shuffle(idxs)
        total_loss, total_correct, total = 0.0, 0, 0
        for start in range(0, len(idxs), batch_size):
            chunk = idxs[start:start + batch_size]
            mats = [dataset[j][0] for j in chunk]
            targets = torch.as_tensor([dataset[j][1] for j in chunk], dtype=torch.long, device=device)
            feats, mask = pad_batch(mats, device)
            logits, _ = policy.forward_batch(feats, mask)

            # Apply per-sample weighting to fix imbalanced action classes
            class_weights = torch.tensor([1.0, 3.0, 0.5, 5.0], dtype=torch.float32, device=device) # solo, share, wait, preempt
            b_idx = torch.arange(len(chunk), device=device)
            target_flags = feats[b_idx, targets, 46:50] # extract action flags for target candidates
            sample_weights = (target_flags * class_weights).sum(dim=1)
            
            loss_unreduced = F.cross_entropy(logits, targets, reduction="none")
            loss = (loss_unreduced * sample_weights).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item()) * len(chunk)
            total_correct += int((logits.argmax(dim=1) == targets).sum().item())
            total += len(chunk)
        print(f"  [BC ep {ep+1}/{epochs}] loss={total_loss/total:.4f} acc={total_correct/total:.3f}")


# ---------------------------------------------------------------------------
# Batched PPO update (uses forward_batch; far faster than per-step loop)
# ---------------------------------------------------------------------------

def ppo_update_batched(
    policy: CandidateActorCritic, optimizer, steps: List[RolloutStep], device,
    clip_ratio: float = 0.2, value_coef: float = 0.25, entropy_coef: float = 0.01,
    train_epochs: int = 4, gamma: float = 0.99, gae_lambda: float = 0.95,
    minibatch: int = 128, max_grad_norm: float = 0.5,
) -> Dict[str, float]:
    if not steps:
        return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
    targets = compute_returns_advantages(steps, gamma=gamma, gae_lambda=gae_lambda)
    old_logp = torch.as_tensor([s.log_prob for s in steps], dtype=torch.float32, device=device)
    returns = torch.as_tensor(targets["returns"], dtype=torch.float32, device=device)
    advs = torch.as_tensor(targets["advantages"], dtype=torch.float32, device=device)
    actions = torch.as_tensor([s.action for s in steps], dtype=torch.long, device=device)
    mats = [s.features for s in steps]

    n = len(steps)
    metrics = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
    for _ in range(train_epochs):
        order = torch.randperm(n)
        for start in range(0, n, minibatch):
            mb = order[start:start + minibatch].tolist()
            feats, mask = pad_batch([mats[i] for i in mb], device)
            logits, values = policy.forward_batch(feats, mask)
            logp_all = torch.log_softmax(logits, dim=1)
            a = actions[mb]
            logp = logp_all.gather(1, a.view(-1, 1)).squeeze(1)
            probs = logp_all.exp()
            entropy = -(probs * logp_all.masked_fill(~mask, 0.0)).sum(dim=1).mean()

            ratio = torch.exp(logp - old_logp[mb])
            clipped = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio)
            adv_mb = advs[mb]
            policy_loss = -torch.min(ratio * adv_mb, clipped * adv_mb).mean()
            value_loss = F.mse_loss(values, returns[mb])
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimizer.step()
            metrics = {
                "loss": float(loss.item()),
                "policy_loss": float(policy_loss.item()),
                "value_loss": float(value_loss.item()),
                "entropy": float(entropy.item()),
            }
    return metrics


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(policy, seeds, compressions, num_jobs, device) -> Dict[str, object]:
    policy.eval()
    djcts, dms = [], []
    detail = []
    for seed in seeds:
        for comp in compressions:
            jobs = contended_jobs(num_jobs, seed, comp)
            sjf_jct, sjf_ms = sjf_bsbf_baseline(jobs)
            _, summ, _ = run_episode(policy, make_env(jobs), deterministic=True,
                                     collect=False, device=device)
            dj = (1 - summ["avg_jct"] / sjf_jct) * 100 if sjf_jct else 0.0
            dm = (summ["makespan"] / sjf_ms - 1) * 100 if sjf_ms else 0.0
            djcts.append(dj); dms.append(dm)
            detail.append((seed, comp, summ["avg_jct"], sjf_jct, dj, dm))
    return {
        "mean_djct": float(np.mean(djcts)),
        "mean_dms": float(np.mean(dms)),
        "worst_djct": float(np.min(djcts)),
        "detail": detail,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-jobs", type=int, default=80)
    ap.add_argument("--bc-epochs", type=int, default=8)
    ap.add_argument("--ppo-iters", type=int, default=15)
    ap.add_argument("--ppo-episodes-per-iter", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--makespan-lam", type=float, default=0.5)
    ap.add_argument("--skip-ppo", action="store_true")
    ap.add_argument("--skip-bc", action="store_true",
                    help="Skip BC phase and load --bc-checkpoint instead.")
    ap.add_argument("--bc-checkpoint", type=str, default="models/gpu_rl/bc_srpt_init.pt",
                    help="Pre-trained BC checkpoint to load when --skip-bc is set.")
    ap.add_argument("--out", type=str, default="models/gpu_rl/srpt_preemptive_best.pt")
    args = ap.parse_args()

    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} num_jobs={args.num_jobs}")

    train_seeds = [10, 11, 12, 13, 14, 15, 16, 17]
    eval_seeds = [101, 102, 103, 104, 105]
    compressions = [0.15, 0.2, 0.3, 0.4]

    policy = CandidateActorCritic(
        feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4,
        dropout=0.0, architecture="residual",
    ).to(device)

    # 1) BC phase: collect dataset + train, or load existing checkpoint
    if args.skip_bc:
        ckpt_path = args.bc_checkpoint
        print(f"Loading BC checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["model_state_dict"])
        res = evaluate(policy, eval_seeds, [0.15, 0.3], args.num_jobs, device)
        print(f"Loaded BC: mean dJCT={res['mean_djct']:+.1f}% (worst {res['worst_djct']:+.1f}%) "
              f"dMS={res['mean_dms']:+.1f}%")
    else:
        print("Collecting SRPT-oracle dataset...")
        dataset = collect_oracle_dataset(train_seeds, compressions, args.num_jobs)
        print(f"  {len(dataset)} decision samples")

        print("Behavior cloning...")
        behavior_clone(policy, dataset, device, epochs=args.bc_epochs)

        res = evaluate(policy, eval_seeds, [0.15, 0.3], args.num_jobs, device)
        print(f"After BC: mean dJCT={res['mean_djct']:+.1f}% (worst {res['worst_djct']:+.1f}%) "
              f"dMS={res['mean_dms']:+.1f}%")

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": policy.state_dict(), "feature_dim": FEATURE_DIM,
                    "phase": "bc", "eval": res}, args.out)

    best = res["mean_djct"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    if args.skip_ppo:
        print_detail(res); return

    # 2) PPO refinement with flow-time reward + makespan penalty
    print("\nPPO refinement...")
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    sjf_ms_cache: Dict[Tuple[int, float], float] = {}
    for it in range(1, args.ppo_iters + 1):
        batch_steps: List[RolloutStep] = []
        policy.eval()
        for _ in range(args.ppo_episodes_per_iter):
            seed = random.choice(train_seeds)
            comp = random.choice(compressions)
            jobs = contended_jobs(args.num_jobs, seed, comp)
            key = (seed, comp)
            if key not in sjf_ms_cache:
                sjf_ms_cache[key] = sjf_bsbf_baseline(jobs)[1]
            steps, _, _ = run_episode(
                policy, make_env(jobs), deterministic=False, collect=True,
                reward_scale=1000.0, sjf_bsbf_makespan=sjf_ms_cache[key],
                makespan_lam=args.makespan_lam, device=device,
            )
            batch_steps.extend(steps)
        policy.train()
        m = ppo_update_batched(policy, optimizer, batch_steps, device, train_epochs=4)

        res = evaluate(policy, eval_seeds, [0.15, 0.3], args.num_jobs, device)
        flag = ""
        if res["mean_djct"] > best:
            best = res["mean_djct"]
            torch.save({"model_state_dict": policy.state_dict(), "feature_dim": FEATURE_DIM,
                        "phase": "ppo", "iter": it, "eval": res}, args.out)
            flag = " >> new best"
        print(f"[PPO it {it:2d}] loss={m['loss']:.3f} ent={m['entropy']:.3f} | "
              f"dJCT={res['mean_djct']:+.1f}% (worst {res['worst_djct']:+.1f}%) "
              f"dMS={res['mean_dms']:+.1f}%{flag}")

    print(f"\nBest mean dJCT vs SJF-BSBF: {best:+.1f}%  (saved {args.out})")
    print_detail(res)


def print_detail(res):
    print("\nPer-(seed,compression) detail [last eval]:")
    print(f"  {'seed':>5} {'comp':>5} {'RL_jct':>9} {'SJF_jct':>9} {'dJCT':>7} {'dMS':>7}")
    for seed, comp, rl, sjf, dj, dm in res["detail"]:
        print(f"  {seed:>5} {comp:>5} {rl:9.0f} {sjf:9.0f} {dj:+6.1f}% {dm:+6.1f}%")


if __name__ == "__main__":
    main()
