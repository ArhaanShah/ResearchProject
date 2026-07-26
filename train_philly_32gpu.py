"""
Train RL scheduler on the real Philly trace with a 32-GPU cluster.

Operating point (proven by ablation study):
  32 GPUs, k_factor ≈ 0.0625  →  ~450% utilisation
  Ablation-measured headroom over SJF-BSBF: SRPT +22.4%, S1+S4 +21.0%
  RL target: ≥15% mean-JCT reduction vs SJF-BSBF at k=0.0625.

Training pipeline:
  Phase 1 – BC warmup (150 episodes):
    SRPT oracle labels → cross-entropy loss warm-starts the policy to value
    preemption, giving PPO a hot start over the SRPT-suboptimal SJF region.
  Phase 2 – PPO curriculum (600 episodes):
    k sampled from a contention-heavy distribution (see sample_k()).
    Reward: tail-weighted log-JCT-delta vs per-job SJF-BSBF reference.
  Evaluation: every 25 episodes at k=0.0625 and k=0.10.
"""
from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.env import TickEvent
from gpu_env.job import DDLJob
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_env.srpt_scheduler import srpt_schedule
from gpu_env.trace_loader import load_philly_trace
from gpu_rl import FEATURE_DIM
from gpu_rl.candidate_builder import build_candidates, candidate_feature_matrix
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.ppo import RolloutStep, ppo_update
from gpu_rl.rollout import run_episode

# ---------------------------------------------------------------------------
# Cluster configuration — 32 GPUs (8 servers × 4 GPUs per server)
# ---------------------------------------------------------------------------
NUM_SERVERS      = 8
GPUS_PER_SERVER  = 4
TOTAL_GPUS       = NUM_SERVERS * GPUS_PER_SERVER   # 32

# ---------------------------------------------------------------------------
# Load and contention targets
# ---------------------------------------------------------------------------
# k_factor is the inter-arrival COMPRESSION factor:
#   k=1.0  → original Philly timing  (~28% util at 32 GPUs)
#   k=0.0625 → 16× compression      (~450% util at 32 GPUs) ← eval target
# All k_factors below are in this convention (lower = more load).
EVAL_K        = 0.08     # primary eval operating point (~167% util, 23% SRPT headroom)
EVAL_K_MED    = 0.12     # secondary (moderate load, ~19% SRPT headroom)
TARGET_FRAC   = 0.85     # RL JCT ≤ 85% of SJF-BSBF JCT  (=15% reduction)

# ---------------------------------------------------------------------------
# Training hyper-parameters
# ---------------------------------------------------------------------------
BC_EPISODES   = 0    # skip BC: it collapses entropy
PPO_EPISODES  = 200
BATCH_SIZE    = 4        # frequent updates
EVAL_INTERVAL = 25
LR_BC         = 1e-4
LR_PPO        = 5e-5     # conservative LR for fine-tuning
ENTROPY_COEF  = 0.0      # zero — temp fix already handles entropy; no bonus needed
PREEMPT_EPSILON       = 0.10  # mild forcing; temp fix prevents entropy explosion now
PREEMPT_SHAPING_COEF  = 0.20  # light shaping to credit preemptions
TICK_INTERVAL = 60.0


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------

def scale_trace(base_jobs: List[DDLJob], k: float) -> List[DDLJob]:
    """Compress inter-arrival gaps by factor k (lower k = higher load)."""
    jobs = copy.deepcopy(base_jobs)
    if len(jobs) <= 1:
        return jobs
    jobs[0].arrival_time = base_jobs[0].arrival_time
    for i in range(1, len(jobs)):
        delta = base_jobs[i].arrival_time - base_jobs[i - 1].arrival_time
        jobs[i].arrival_time = jobs[i - 1].arrival_time + delta * k
    return jobs


def make_env(jobs: List[DDLJob], scheduler=None, auto: bool = False) -> Environment:
    jobs = copy.deepcopy(jobs)   # isolate from caller's job objects
    env = Environment(
        num_servers=NUM_SERVERS,
        gpus_per_server=GPUS_PER_SERVER,
        scheduler=scheduler,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
        auto_schedule_events=auto,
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
    env.timeline.push(env.wall_time + TICK_INTERVAL, TickEvent())
    return env


def run_baseline(jobs: List[DDLJob], scheduler) -> Tuple[float, float, Dict[int, float]]:
    """Run a baseline scheduler; return (avg_jct, makespan, per_job_jcts).
    Deep-copies jobs so prior run state doesn't bleed across calls."""
    env = make_env(copy.deepcopy(jobs), scheduler=scheduler, auto=True)
    done = False
    while not done:
        _, _, done = env.step()
    jcts = {j.job_id: j.completion_time - j.arrival_time for j in env.finished_jobs}
    avg = sum(jcts.values()) / max(1, len(jcts))
    mk  = max(j.completion_time for j in env.finished_jobs) if env.finished_jobs else 0.0
    return avg, mk, jcts


# ---------------------------------------------------------------------------
# k-factor curriculum
# ---------------------------------------------------------------------------

def sample_k() -> float:
    """
    Sample inter-arrival compression factor k.
    Focus mass on the eval target zone (k=0.08) where SRPT headroom is proven.
      20% high load   k ∈ [0.04, 0.07]   → ~200-210% util, +22-29% SRPT
      60% target zone k ∈ [0.07, 0.12]   → ~150-200% util, +18-24% SRPT (eval at 0.08)
      20% medium      k ∈ [0.12, 0.20]   → ~100-150% util, +15-19% SRPT
    """
    r = random.random()
    if r < 0.20:
        return random.uniform(0.04, 0.07)
    elif r < 0.80:
        return random.uniform(0.07, 0.12)
    else:
        return random.uniform(0.12, 0.20)


# ---------------------------------------------------------------------------
# Baseline caching (avoid re-running the same k twice)
# ---------------------------------------------------------------------------

class BaselineCache:
    def __init__(self, base_jobs: List[DDLJob]):
        self.base_jobs = base_jobs
        self._sjf: Dict[float, Tuple[float, float, Dict[int, float]]] = {}
        self._srpt: Dict[float, Tuple[float, float, Dict[int, float]]] = {}

    def sjf(self, k: float) -> Tuple[float, float, Dict[int, float]]:
        if k not in self._sjf:
            jobs = scale_trace(self.base_jobs, k)
            self._sjf[k] = run_baseline(jobs, sjf_bsbf_schedule)
        return self._sjf[k]

    def srpt(self, k: float) -> Tuple[float, float, Dict[int, float]]:
        if k not in self._srpt:
            jobs = scale_trace(self.base_jobs, k)
            self._srpt[k] = run_baseline(jobs, srpt_schedule)
        return self._srpt[k]


# ---------------------------------------------------------------------------
# BC Phase: SRPT oracle labelling
# ---------------------------------------------------------------------------

def _srpt_oracle_idx(candidates, obs) -> int:
    """
    Pick the candidate that best matches SRPT+SJF-BSBF oracle policy.

    Priority:
      1. Preemption of longest-remaining running job (if SRPT gate fires).
      2. Solo placement of shortest pending job.
      3. Any solo placement.
      4. Wait.
    """
    pending = list(obs["pending_jobs"])
    running = list(obs["running_jobs"])

    if not pending:
        for i, c in enumerate(candidates):
            if c.kind == "wait":
                return i
        return len(candidates) - 1

    shortest = min(pending, key=lambda j: j.remaining_solo_time())

    # SRPT: check preemption
    if running:
        longest = max(running, key=lambda j: j.remaining_solo_time())
        if (shortest.remaining_solo_time() < 0.50 * longest.remaining_solo_time()
                and longest.preempt_count < 2):
            for i, c in enumerate(candidates):
                if c.kind == "preempt" and c.job_id == longest.job_id:
                    return i

    # SJF solo of shortest pending
    for i, c in enumerate(candidates):
        if c.kind == "solo" and c.job_id == shortest.job_id:
            return i

    # Any solo
    for i, c in enumerate(candidates):
        if c.kind == "solo":
            return i

    # Wait
    for i, c in enumerate(candidates):
        if c.kind == "wait":
            return i

    return 0


def bc_warmup(
    policy: CandidateActorCritic,
    base_jobs: List[DDLJob],
    n_episodes: int,
    device: torch.device,
) -> None:
    """Phase 1: supervised learning from SRPT oracle labels."""
    optimizer = torch.optim.Adam(policy.parameters(), lr=LR_BC)
    total_loss = 0.0
    n_steps    = 0

    print(f"\n{'='*65}")
    print(f"  Phase 1: BC warmup  ({n_episodes} episodes, SRPT oracle)")
    print(f"{'='*65}")

    for ep in range(1, n_episodes + 1):
        k    = random.uniform(0.06, 0.12)
        jobs = scale_trace(base_jobs, k)
        env  = make_env(jobs, scheduler=None, auto=False)
        obs  = env.observe()
        done = False
        ep_loss = 0.0
        ep_steps = 0

        while not done:
            cands = build_candidates(obs, env.interference_model)
            if not cands:
                obs, _, done = env.step({})
                continue

            feats = torch.as_tensor(
                candidate_feature_matrix(cands), dtype=torch.float32, device=device
            )
            oracle_idx = _srpt_oracle_idx(cands, obs)

            logits, _ = policy(feats)
            target = torch.tensor(oracle_idx, dtype=torch.long, device=device)
            loss   = F.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            ep_loss  += loss.item()
            ep_steps += 1
            total_loss += loss.item()
            n_steps    += 1

            # Execute oracle action in env
            cand = cands[oracle_idx]
            if cand.kind == "preempt" and cand.job_id is not None:
                r = next((j for j in env.running_jobs if j.job_id == cand.job_id), None)
                if r is not None:
                    env._preempt_job(r)
                    obs = env.observe()
                    continue
            elif cand.kind in ("solo", "share") and cand.job_id is not None and cand.decision is not None:
                job = next((j for j in env.pending_jobs if j.job_id == cand.job_id), None)
                if job is not None:
                    env.pending_jobs.remove(job)
                    env._start_job(job, cand.decision)
                    obs = env.observe()
                    continue

            obs, _, done = env.step({})

        if ep % 25 == 0:
            avg_l = total_loss / max(n_steps, 1)
            print(f"  [BC ep {ep:4d}/{n_episodes}] k={k:.3f}  avg_loss={avg_l:.4f}")

    print(f"  BC warmup done.  avg_loss={total_loss/max(n_steps,1):.4f}  steps={n_steps}")


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate(
    policy: CandidateActorCritic,
    base_jobs: List[DDLJob],
    k: float,
    device: torch.device,
) -> float:
    jobs = scale_trace(base_jobs, k)
    env  = make_env(jobs)
    _, summary, _ = run_episode(
        policy, env, deterministic=True, collect=False, device=device,
    )
    return summary["avg_jct"]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path("models/gpu_rl")
    model_dir.mkdir(parents=True, exist_ok=True)

    # ── Load trace ──────────────────────────────────────────────────────────
    print(f"Loading Philly trace  (32 GPUs = {NUM_SERVERS}×{GPUS_PER_SERVER})")
    base_jobs = load_philly_trace(
        csv_path="trace-data/parsed_philly.csv",
        num_jobs=100,
        seed=seed,
    )
    print(f"  {len(base_jobs)} jobs loaded")

    total_gpu_s = sum(j.num_gpus * j.num_iters * j.t_iter_solo() for j in base_jobs)
    span_eval   = base_jobs[-1].arrival_time * EVAL_K + max(j.num_iters * j.t_iter_solo() for j in base_jobs)
    util_eval   = total_gpu_s / (TOTAL_GPUS * span_eval) * 100
    print(f"  Approx utilisation at k={EVAL_K}: {util_eval:.0f}%")

    # ── Pre-compute baselines ────────────────────────────────────────────────
    cache = BaselineCache(base_jobs)

    print("\nPre-computing baselines at eval operating points ...")
    sjf_jct_eval, _, _ = cache.sjf(EVAL_K)
    sjf_jct_med, _, _                           = cache.sjf(EVAL_K_MED)
    srpt_jct_eval, _, _                         = cache.srpt(EVAL_K)
    srpt_jct_med, _, _                          = cache.srpt(EVAL_K_MED)

    target_jct = sjf_jct_eval * TARGET_FRAC
    print(f"  k={EVAL_K:.4f}: SJF-BSBF={sjf_jct_eval:.1f}s  SRPT={srpt_jct_eval:.1f}s "
          f"(Δ={(1-srpt_jct_eval/sjf_jct_eval)*100:+.1f}%)")
    print(f"  k={EVAL_K_MED:.4f}: SJF-BSBF={sjf_jct_med:.1f}s  SRPT={srpt_jct_med:.1f}s "
          f"(Δ={(1-srpt_jct_med/sjf_jct_med)*100:+.1f}%)")
    print(f"  RL target: avg_JCT ≤ {target_jct:.1f}s at k={EVAL_K}  (−15% vs SJF-BSBF)")

    # ── Policy ───────────────────────────────────────────────────────────────
    policy = CandidateActorCritic(
        feature_dim=FEATURE_DIM,
        hidden_dim=128,
        num_layers=4,
        dropout=0.0,
        architecture="residual",
    ).to(device)

    # Try to load a warm-start checkpoint (SRPT BC init preferred)
    for ckpt_name in ["philly_32gpu_best.pt", "bc_srpt_init.pt", "bc_sjf_fixed_init.pt",
                      "bc_tail_init.pt", "best_bimodal.pt", "latest_bimodal.pt"]:
        ckpt_path = model_dir / ckpt_name
        if not ckpt_path.exists():
            continue
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            fd   = ckpt.get("feature_dim", FEATURE_DIM)
            if fd != FEATURE_DIM:
                print(f"  Skipped {ckpt_name}: feature_dim mismatch ({fd} vs {FEATURE_DIM})")
                continue
            policy.load_state_dict(ckpt["model_state_dict"])
            print(f"\nLoaded warm-start checkpoint: {ckpt_name}")
            break
        except Exception as e:
            print(f"  Skipped {ckpt_name}: {e}")

    # ── Phase 1: BC warmup ───────────────────────────────────────────────────
    bc_warmup(policy, base_jobs, BC_EPISODES, device)

    eval_jct_after_bc = evaluate(policy, base_jobs, EVAL_K, device)
    eval_jct_med_bc   = evaluate(policy, base_jobs, EVAL_K_MED, device)
    print(f"\n  After BC: k={EVAL_K}: {eval_jct_after_bc:.1f}s "
          f"({(1-eval_jct_after_bc/sjf_jct_eval)*100:+.1f}% vs SJF) | "
          f"k={EVAL_K_MED}: {eval_jct_med_bc:.1f}s "
          f"({(1-eval_jct_med_bc/sjf_jct_med)*100:+.1f}% vs SJF)")

    # ── Phase 2: PPO curriculum ───────────────────────────────────────────────
    optimizer = torch.optim.Adam(policy.parameters(), lr=LR_PPO)
    # Seed best_eval_jct from the actual after-BC evaluation so that the warm-start
    # JCT is never overwritten by an early high-entropy exploration eval.
    best_eval_jct = eval_jct_after_bc
    batch_steps: List[RolloutStep] = []
    update_metrics: Dict = {"loss": 0.0}

    print(f"\n{'='*65}")
    print(f"  Phase 2: PPO curriculum  ({PPO_EPISODES} episodes)")
    print(f"  k curriculum: 20% in [0.04,0.07]  60% in [0.07,0.12]  20% in [0.12,0.20]")
    print(f"  preempt_epsilon={PREEMPT_EPSILON}  shaping_coef={PREEMPT_SHAPING_COEF}  entropy_coef={ENTROPY_COEF}")
    print(f"{'='*65}\n")

    for ep in range(1, PPO_EPISODES + 1):
        k    = sample_k()
        jobs = scale_trace(base_jobs, k)

        # Per-job SJF-BSBF JCT reference for reward baseline
        _, _, sjf_k_perjob = cache.sjf(round(k, 4))
        env = make_env(jobs)

        steps, summary, _ = run_episode(
            policy, env,
            deterministic=False,
            collect=True,
            device=device,
            sjf_job_jcts=sjf_k_perjob,
            reward_mode="tail",
            preempt_epsilon=PREEMPT_EPSILON,
            preempt_shaping_coef=PREEMPT_SHAPING_COEF,
        )
        batch_steps.extend(steps)

        if ep % BATCH_SIZE == 0 or ep == PPO_EPISODES:
            if batch_steps:
                update_metrics = ppo_update(
                    policy, optimizer, batch_steps,
                    train_epochs=6, gamma=0.99, gae_lambda=0.95,
                    entropy_coef=ENTROPY_COEF, device=device,
                )
            batch_steps = []

        if ep % EVAL_INTERVAL == 0 or ep == PPO_EPISODES:
            eval_jct    = evaluate(policy, base_jobs, EVAL_K, device)
            eval_jct_m  = evaluate(policy, base_jobs, EVAL_K_MED, device)
            red_eval    = (1 - eval_jct   / sjf_jct_eval) * 100
            red_med     = (1 - eval_jct_m / sjf_jct_med)  * 100
            hit_target  = "  ✓ TARGET!" if eval_jct <= target_jct else ""

            print(
                f"[PPO ep {ep:4d}/{PPO_EPISODES}] k={k:.3f} | "
                f"k={EVAL_K}: {eval_jct:.0f}s ({red_eval:+.1f}%) | "
                f"k={EVAL_K_MED}: {eval_jct_m:.0f}s ({red_med:+.1f}%) | "
                f"loss={update_metrics.get('loss', 0):.4f}  "
                f"ent={update_metrics.get('entropy', 0):.3f}{hit_target}"
            )

            ckpt = {
                "model_state_dict": policy.state_dict(),
                "episode": ep,
                "eval_jct_eval_k": eval_jct,
                "eval_jct_med_k": eval_jct_m,
                "sjf_jct_eval": sjf_jct_eval,
                "sjf_jct_med": sjf_jct_med,
                "srpt_jct_eval": srpt_jct_eval,
                "feature_dim": FEATURE_DIM,
                "num_servers": NUM_SERVERS,
                "gpus_per_server": GPUS_PER_SERVER,
                "eval_k": EVAL_K,
            }
            torch.save(ckpt, model_dir / "philly_32gpu_latest.pt")

            if eval_jct < best_eval_jct:
                best_eval_jct = eval_jct
                torch.save(ckpt, model_dir / "philly_32gpu_best.pt")
                print(f"           >> New best at k={EVAL_K}: {eval_jct:.1f}s")

            if eval_jct <= target_jct:
                print(f"\n{'='*65}")
                print(f"  TARGET ACHIEVED at episode {ep}!")
                print(f"  RL: {eval_jct:.1f}s  SJF-BSBF: {sjf_jct_eval:.1f}s  "
                      f"SRPT: {srpt_jct_eval:.1f}s")
                print(f"  RL vs SJF-BSBF: {red_eval:.1f}%")
                print(f"{'='*65}")

        elif ep % 10 == 0:
            print(
                f"[PPO ep {ep:4d}/{PPO_EPISODES}] k={k:.3f}  "
                f"train_jct={summary['avg_jct']:.0f}s  "
                f"loss={update_metrics.get('loss', 0):.4f}  "
                f"ent={update_metrics.get('entropy', 0):.3f}"
            )

    # ── Final sweep across k values ───────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  Final Evaluation Across Load Factors  (32 GPUs)")
    print(f"  {'k':>6}  {'util%':>7}  {'RL':>8}  {'SJF-BSBF':>10}  {'SRPT':>8}  "
          f"{'ΔRL-SJF':>9}  {'ΔSRPT-SJF':>10}")
    print(f"  {'-'*65}")

    for k in [0.04, 0.0625, 0.08, 0.10, 0.125, 0.15, 0.20, 0.30, 0.50, 1.0]:
        rl_jct     = evaluate(policy, base_jobs, k, device)
        sjf_k, _, _  = cache.sjf(k)
        srpt_k, _, _ = cache.srpt(k)
        # approximate util
        span = base_jobs[-1].arrival_time * k + max(j.num_iters * j.t_iter_solo() for j in base_jobs)
        util = total_gpu_s / (TOTAL_GPUS * span) * 100
        d_rl   = (1 - rl_jct   / sjf_k) * 100
        d_srpt = (1 - srpt_k   / sjf_k) * 100
        flag   = "  ← eval target" if abs(k - EVAL_K) < 0.001 else ""
        print(f"  {k:>6.4f}  {util:>6.0f}%  {rl_jct:>8.0f}s  {sjf_k:>10.0f}s  "
              f"{srpt_k:>8.0f}s  {d_rl:>+8.1f}%  {d_srpt:>+9.1f}%{flag}")

    print(f"\nCheckpoints saved to {model_dir}/")
    print(f"  philly_32gpu_best.pt   — best policy at k={EVAL_K}")
    print(f"  philly_32gpu_latest.pt — most recent checkpoint")


if __name__ == "__main__":
    main()
