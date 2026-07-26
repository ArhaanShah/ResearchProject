"""
Run the exact c_lora_sim scheduling policies on real Qwen2.5-0.5B training.

Three schedulers — all using unmodified c_lora_sim code:

  round_robin   : always pick the first available placement candidate
  expert        : c_lora_sim expert.expert_action() — load-adaptive SRPT/FIFO
                  with non-clairvoyant EMA estimates and size segregation
  rl            : c_lora_sim RLBSBFControlPlane (bc_init.pt) — the trained
                  Transformer policy scoring each candidate via feature_matrix()

Usage:
    cd /home/devarsh/Work/ResearchProject
    .venv/bin/python -m real_clora.run_real_clora
    .venv/bin/python -m real_clora.run_real_clora --schedulers expert rl
    .venv/bin/python -m real_clora.run_real_clora --num-jobs 4 --short-steps 3 --long-steps 10
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict

import torch


# ── c_lora_sim imports (used unchanged) ─────────────────────────────────────
from c_lora_sim.control_plane import (
    CandidateGenerator, PendingJobQueue, feature_matrix,
)
from c_lora_sim.expert import expert_action
from c_lora_sim.data_plane import LoraJob


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--schedulers",   nargs="+",
                   default=["round_robin", "expert", "rl"],
                   choices=["round_robin", "expert", "rl"])
    p.add_argument("--num-jobs",     type=int,   default=6)
    p.add_argument("--short-steps",  type=int,   default=4)
    p.add_argument("--long-steps",   type=int,   default=12)
    p.add_argument("--num-gpus",     type=int,   default=4,
                   help="Logical GPU slots (all on one physical GPU)")
    p.add_argument("--max-adapters", type=int,   default=4)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--bc-model",     type=str,
                   default="c_lora_sim/models/bc_init.pt")
    p.add_argument("--out-dir",      type=str,   default="real_clora/results")
    p.add_argument("--stagger-delay", type=float, default=0.0,
                   help="Seconds delay before submitting short jobs (enables preemption test)")
    return p.parse_args()


# ── scheduler loops ──────────────────────────────────────────────────────────

def _dispatch(data_plane, c):
    """Execute one candidate action (place / migrate / evict / wait / advance)."""
    if c.mode == "wait":
        data_plane.advance()
    elif c.mode == "migrate":
        job = next((j for j in data_plane.running if j.job_id == c.job_id), None)
        if job is not None:
            data_plane.migrate(job, c.gpu_id)
        else:
            data_plane.advance()
    elif c.mode == "evict":
        job = next((j for j in data_plane.running if j.job_id == c.job_id), None)
        if job is not None:
            print(f"    [PREEMPT] Evicting Job {job.job_id} "
                  f"({job.steps_done}/{job.total_steps} steps done) "
                  f"to make room for shorter pending jobs")
            data_plane.evict(job)
        else:
            data_plane.advance()
    else:
        job = next((j for j in data_plane.pending if j.job_id == c.job_id), None)
        if job is not None:
            data_plane.place(job, c.gpu_id)
        else:
            data_plane.advance()


def run_round_robin(data_plane, max_steps: int = 50_000) -> Dict:
    """Baseline: always pick the first placement candidate, ignoring ordering."""
    queue = PendingJobQueue(data_plane)
    n = 0
    while not data_plane.done() and n < max_steps:
        data_plane._release_held_jobs()  # release any staggered jobs
        cands = CandidateGenerator.build_candidates(data_plane, queue)
        if not cands:
            data_plane.advance()
            n += 1
            continue
        # Pick first placement candidate; fall back to wait/migrate
        chosen = next(
            (i for i, c in enumerate(cands) if c.mode not in ("wait", "migrate", "evict")),
            None
        )
        if chosen is None:
            chosen = 0   # take whatever is available (wait or migrate)
        _dispatch(data_plane, cands[chosen])
        n += 1
    while (data_plane.running or data_plane._held_jobs) and n < max_steps:
        data_plane._release_held_jobs()
        data_plane.advance()
        n += 1
    return data_plane.metrics()


def run_expert_scheduler(data_plane, max_steps: int = 50_000) -> Dict:
    """
    c_lora_sim expert.expert_action() driving real Qwen training.
    Non-clairvoyant EMA, size segregation, load-adaptive SRPT/FIFO — unchanged.
    """
    queue = PendingJobQueue(data_plane)
    n = 0
    while not data_plane.done() and n < max_steps:
        data_plane._release_held_jobs()
        cands = CandidateGenerator.build_candidates(data_plane, queue)
        if not cands:
            data_plane.advance()
            n += 1
            continue
        idx = expert_action(data_plane, cands)
        _dispatch(data_plane, cands[idx])
        n += 1
    while (data_plane.running or data_plane._held_jobs) and n < max_steps:
        data_plane._release_held_jobs()
        data_plane.advance()
        n += 1
    return data_plane.metrics()


def run_rl_scheduler(data_plane, bc_model_path: str, device,
                     max_steps: int = 50_000) -> Dict:
    """
    Uses RLBSBFControlPlane (bc_init.pt) — the trained Transformer policy —
    to score each candidate via feature_matrix(). Exact c_lora_sim RL policy.
    """
    from c_lora_sim.ppo_clora import make_policy

    if not Path(bc_model_path).exists():
        print(f"  bc_init.pt not found at {bc_model_path} — falling back to expert")
        return run_expert_scheduler(data_plane, max_steps)

    ck = torch.load(bc_model_path, map_location=device, weights_only=False)
    control_plane = make_policy(hidden_dim=ck["hidden_dim"],
                                num_layers=ck["layers"], device=device)
    control_plane.load_state_dict(ck["model_state_dict"])
    control_plane.eval()

    queue = PendingJobQueue(data_plane)
    n = 0
    while not data_plane.done() and n < max_steps:
        data_plane._release_held_jobs()
        cands = CandidateGenerator.build_candidates(data_plane, queue)
        if not cands:
            data_plane.advance()
            n += 1
            continue

        # Use the RL policy to score candidates — exact same code as ppo_clora.py
        feats  = feature_matrix(data_plane, cands)
        feats_t = torch.as_tensor(feats, dtype=torch.float32, device=device)
        with torch.no_grad():
            action_t, _, _, _ = control_plane.policy.act(feats_t, deterministic=True)
        idx = int(action_t.item())
        _dispatch(data_plane, cands[idx])
        n += 1

    while (data_plane.running or data_plane._held_jobs) and n < max_steps:
        data_plane._release_held_jobs()
        data_plane.advance()
        n += 1
    return data_plane.metrics()


# ── workload generation ──────────────────────────────────────────────────────

def build_jobs_and_data(num_jobs, short_steps, long_steps, seed, stagger_delay=0.0):
    from real_clora.data_utils import make_heterogeneous_jobs
    jobs_data_list, steps = make_heterogeneous_jobs(
        num_jobs=num_jobs, short_steps=short_steps,
        long_steps=long_steps, seed=seed,
    )
    # Build c_lora_sim LoraJob objects (same class, real training underneath)
    jobs = []
    jobs_data = {}
    for i, (data, n_steps) in enumerate(zip(jobs_data_list, steps)):
        # Staggered arrivals: long jobs arrive at t=0, short jobs arrive after delay
        is_short = (n_steps == short_steps)
        arrival_offset = stagger_delay if (is_short and stagger_delay > 0.0) else 0.0
        job = LoraJob(
            job_id=i,
            base_model_id="qwen_0.5b",   # all share one base model
            total_steps=n_steps,
            arrival_time=arrival_offset,  # relative offset; real wall time set in DataPlane
        )
        jobs.append(job)
        jobs_data[i] = data
    return jobs, jobs_data, steps


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building workload: {args.num_jobs} jobs, "
          f"short={args.short_steps} steps, long={args.long_steps} steps"
          + (f" [staggered +{args.stagger_delay}s for short jobs]" if args.stagger_delay > 0 else ""))
    jobs_template, jobs_data_template, steps = build_jobs_and_data(
        args.num_jobs, args.short_steps, args.long_steps, args.seed,
        stagger_delay=args.stagger_delay,
    )
    print(f"Job lengths: {steps}")

    scheduler_fns = {
        "round_robin": lambda dp: run_round_robin(dp),
        "expert":      lambda dp: run_expert_scheduler(dp),
        "rl":          lambda dp: run_rl_scheduler(dp, args.bc_model, device),
    }

    all_results: Dict[str, dict] = {}
    for name in args.schedulers:
        print(f"\n{'='*55}")
        print(f"Scheduler: {name.upper()}")
        print(f"{'='*55}")

        # Fresh deep-copy of jobs for each scheduler run
        jobs      = copy.deepcopy(jobs_template)
        jobs_data = copy.deepcopy(jobs_data_template)

        from real_clora.real_data_plane import RealCLoraDataPlane
        dp = RealCLoraDataPlane(
            jobs=jobs,
            jobs_data=jobs_data,
            num_gpus=args.num_gpus,
            max_adapters=args.max_adapters,
            device=device,
        )

        t_start = time.time()
        metrics = scheduler_fns[name](dp)
        metrics["wall_time_total_s"] = time.time() - t_start
        all_results[name] = metrics

        print(f"\n  mean_jct={metrics['mean_jct']:.1f}s  "
              f"makespan={metrics['makespan']:.1f}s  "
              f"mean_reward={metrics.get('mean_reward', 0):.3f}")

        # Save events for Gantt charting
        with open(out_dir / f"events_{name}.json", "w") as f:
            json.dump(dp.events, f, indent=2)

    _print_summary(all_results)

    with open(out_dir / "real_clora_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved → {out_dir}/real_clora_results.json")

    _plot(all_results, out_dir)


def _print_summary(results: Dict[str, dict]):
    print("\n" + "=" * 60)
    print(f"{'Scheduler':15s}  {'mean_jct':>10s}  {'makespan':>10s}  {'reward':>8s}")
    print("-" * 60)
    rr_jct = results.get("round_robin", {}).get("mean_jct", None)
    for name, m in sorted(results.items(), key=lambda x: x[1].get("mean_jct", 9e9)):
        jct = m.get("mean_jct", 0)
        ms  = m.get("makespan", 0)
        rew = m.get("mean_reward", 0)
        imp = f"  ({100*(rr_jct-jct)/rr_jct:+.1f}% vs RR)" if rr_jct and name != "round_robin" else ""
        print(f"{name:15s}  {jct:10.1f}s  {ms:10.1f}s  {rew:8.3f}{imp}")
    print("=" * 60)


def _plot(results: Dict[str, dict], out_dir: Path):
    try:
        import matplotlib.pyplot as plt

        names = list(results.keys())
        jcts  = [results[n].get("mean_jct", 0) for n in names]
        rews  = [results[n].get("mean_reward", 0) for n in names]
        colors = {"round_robin": "#e74c3c", "expert": "#2ecc71", "rl": "#3498db"}

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.bar(names, jcts, color=[colors.get(n, "#95a5a6") for n in names])
        ax1.set_ylabel("Mean JCT (s)")
        ax1.set_title("Mean Job Completion Time (↓ better)")

        ax2.bar(names, rews, color=[colors.get(n, "#95a5a6") for n in names])
        ax2.set_ylabel("Mean reward (GSM8K)")
        ax2.set_title("Training performance (↑ better)")

        plt.tight_layout()
        plt.savefig(out_dir / "real_clora_comparison.png", dpi=120)
        print(f"Plot → {out_dir}/real_clora_comparison.png")
        plt.close()
    except Exception as e:
        print(f"Plotting skipped: {e}")


if __name__ == "__main__":
    main()
