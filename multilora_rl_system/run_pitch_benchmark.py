"""
Multi-seed staggered-arrival benchmark for the Trajectory pitch.

Question this answers (Trajectory C-LoRA field note, open problem #3 — "training
remains serialized across tenants"): when LoRA training is serialized across
tenants, does the ORDER you serve them reduce mean experiment time?

Setup (mirrors their serialized-training regime):
  * 8 LoRA tenants on one warm Qwen base model, ONE trains per step (serialized).
  * 4 LONG tenants (LONG_STEPS) start at step 0.
  * 4 SHORT tenants (SHORT_STEPS) arrive mid-flight (visible at SHORT_ARRIVE_STEP),
    while the long tenants are already training.

Schedulers:
  RoundRobin  — their implicit baseline (cycle tenants in order)
  FIFO        — non-preemptive, arrival order
  SJF         — non-preemptive, shortest total steps (finish current job first)
  SRPT        — PREEMPTIVE shortest-remaining (proposed): switch to a shorter
                tenant the moment it arrives, at the next step boundary

Metric vocabulary matches the field note:
  mean_jct  -> "mean experiment time"
  makespan  -> "final experiment time"
  short_mean/long_mean/first_jct -> per-tenant latency breakdown

Runs N seeds (different GSM8K slice + generation RNG per seed) so we can report
mean ± 95% CI. Real Qwen training throughout — no simulation.

Usage:
    cd /home/devarsh/Work/ResearchProject
    .venv/bin/python -m multilora_rl_system.run_pitch_benchmark --seeds 5
    .venv/bin/python -m multilora_rl_system.run_pitch_benchmark --fast   # smoke
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(_HERE, "..")))  # repo root (gpu_rl, etc.)
sys.path.append(_HERE)                                        # sibling modules

from datasets import load_dataset

from dataset_utils import extract_answer, create_job_batches
from reward_utils import compute_rewards
from model_utils import setup_multi_lora_model
from ppo_components import MultiLoraPPOManager

NUM_JOBS = 8


# ── seeded GSM8K loader ──────────────────────────────────────────────────────
def load_gsm8k_seeded(tokenizer, num_samples: int, seed: int):
    """GSM8K subset whose sample selection depends on `seed` (multi-seed CIs)."""
    ds = load_dataset("openai/gsm8k", "main", split="train")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    ds = ds.select(idx[:num_samples])

    def fmt(ex):
        ex["prompt"] = (f"Question: {ex['question']}\n"
                        f"Let's think step by step.\nAnswer: ")
        ex["true_answer"] = extract_answer(ex["answer"])
        return ex

    ds = ds.map(fmt)

    def tok(ex):
        ex["input_ids"] = tokenizer.encode(ex["prompt"])
        return ex

    ds = ds.map(tok)
    ds.set_format(type="torch", columns=["input_ids", "true_answer", "prompt"])
    return ds


# ── scheduler decision rules (single serialized slot) ────────────────────────
def pick_round_robin(avail, rr):
    rr["ptr"] = (rr["ptr"] + 1) % len(avail)
    return avail[rr["ptr"]]


def pick_fifo(avail, jobs, last):
    # non-preemptive: keep current job until it finishes, else earliest arrival
    if last is not None and last in avail:
        return last
    return min(avail, key=lambda i: (jobs[i]["arrival_step"], i))


def pick_sjf(avail, jobs, last):
    # non-preemptive: finish current, then smallest total_steps
    if last is not None and last in avail:
        return last
    return min(avail, key=lambda i: (jobs[i]["total_steps"], i))


def pick_srpt(avail, jobs):
    # PREEMPTIVE: always fewest remaining steps (re-decided every step boundary)
    return min(avail, key=lambda i: (jobs[i]["total_steps"] - jobs[i]["steps_done"], i))


def pick_solo(avail, jobs, last):
    # baseline: run jobs in order, finish one before picking next (no switching)
    if last is not None and last in avail:
        return last
    return min(avail)


# ── one scheduler run on a fresh workload ────────────────────────────────────
def make_jobs(steps_per_job, arrival_steps, batch_size, dataset):
    jobs, queues, offset = [], [], 0
    for i, (n, arr) in enumerate(zip(steps_per_job, arrival_steps)):
        n_samples = n * batch_size
        sl = dataset.select(range(offset, offset + n_samples))
        offset += n_samples
        queues.append(create_job_batches(sl, batch_size=batch_size))
        jobs.append({
            "id": i, "total_steps": n, "steps_done": 0, "completed": False,
            "arrival_step": arr, "arrival_time": None, "completion_time": None,
            "job_type": "long" if n == max(steps_per_job) else "short",
        })
    return jobs, queues


def run_scheduler(name, jobs, queues, ppo, tokenizer, device, want_events=False):
    t0 = time.time()
    for j in jobs:
        j["arrival_time"] = t0
    events = []
    gstep, last, rr = 0, None, {"ptr": -1}

    while True:
        avail = [j["id"] for j in jobs
                 if not j["completed"] and j["arrival_step"] <= gstep]
        if not avail:
            if all(j["completed"] for j in jobs):
                break
            avail = [j["id"] for j in jobs if not j["completed"]]  # short not visible yet
            if not avail:
                break

        if name == "round_robin":
            sel = pick_round_robin(avail, rr)
        elif name == "fifo":
            sel = pick_fifo(avail, jobs, last)
        elif name == "sjf":
            sel = pick_sjf(avail, jobs, last)
        elif name == "srpt":
            sel = pick_srpt(avail, jobs)
        elif name == "solo":
            sel = pick_solo(avail, jobs, last)
        else:
            raise ValueError(name)
        last = sel

        js = jobs[sel]
        batch = queues[sel][js["steps_done"]]
        prompts = [pt for pt in batch["input_ids"]]
        answers = batch["true_answer"]

        s = time.time()
        resp = ppo.run_rollout(sel, prompts)
        texts = [tokenizer.decode(r, skip_special_tokens=True) for r in resp]
        rewards = compute_rewards(texts, answers, device=device)
        ppo.run_train_step(sel, prompts, resp, rewards)
        e = time.time()
        if want_events:
            events.append({"job_id": sel, "job_type": js["job_type"],
                           "start": s - t0, "end": e - t0, "global_step": gstep})

        js["steps_done"] += 1
        js["_reward_sum"] = js.get("_reward_sum", 0.0) + float(sum(float(x) for x in rewards) / len(rewards))
        gstep += 1
        if js["steps_done"] >= js["total_steps"]:
            js["completed"] = True
            js["completion_time"] = time.time()

    jcts = [j["completion_time"] - j["arrival_time"] for j in jobs]
    short = [jcts[i] for i in range(NUM_JOBS) if jobs[i]["job_type"] == "short"]
    long_ = [jcts[i] for i in range(NUM_JOBS) if jobs[i]["job_type"] == "long"]
    rew = sum(j.get("_reward_sum", 0.0) / max(1, j["total_steps"]) for j in jobs) / NUM_JOBS
    return {
        "jcts": jcts,
        "mean_jct": sum(jcts) / len(jcts),
        "short_mean": sum(short) / len(short),
        "long_mean": sum(long_) / len(long_),
        "first_jct": min(jcts),
        "makespan": max(jcts),
        "mean_reward": rew,
    }, events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--long-steps", type=int, default=12)
    ap.add_argument("--short-steps", type=int, default=3)
    ap.add_argument("--short-arrive-step", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--schedulers", nargs="+",
                    default=["solo", "round_robin", "fifo", "sjf", "srpt"])
    ap.add_argument("--out", default="multilora_rl_system/pitch_results.json")
    ap.add_argument("--fast", action="store_true",
                    help="Smoke test: 1 seed, 2 schedulers, tiny steps")
    args = ap.parse_args()

    if args.fast:
        args.seeds, args.long_steps, args.short_steps = 1, 4, 2
        args.schedulers = ["round_robin", "srpt"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}  | seeds={args.seeds} schedulers={args.schedulers}")
    print(f"Workload: 4×long({args.long_steps}) + 4×short({args.short_steps}), "
          f"short visible at step {args.short_arrive_step}")

    steps_per_job = [args.long_steps] * 4 + [args.short_steps] * 4
    arrival_steps = [0] * 4 + [args.short_arrive_step] * 4
    total_samples = sum(steps_per_job) * args.batch_size

    print(f"\n--- Loading Qwen2.5-0.5B + {NUM_JOBS} adapters (once) ---")
    tokenizer, model, ref = setup_multi_lora_model(num_jobs=NUM_JOBS, device=device)
    ppo = MultiLoraPPOManager(model, ref, tokenizer, num_jobs=NUM_JOBS, device=device)

    results = {s: {k: [] for k in
                   ["mean_jct", "short_mean", "long_mean", "first_jct",
                    "makespan", "mean_reward"]} for s in args.schedulers}
    results["_raw"] = []

    for si in range(args.seeds):
        seed = 1000 + si
        torch.manual_seed(seed)
        random.seed(seed)
        print(f"\n{'='*60}\n SEED {seed}\n{'='*60}")
        dataset = load_gsm8k_seeded(tokenizer, total_samples, seed)

        # Randomize scheduler order within a seed so no scheduler is
        # systematically advantaged by progressive adapter training.
        order = list(args.schedulers)
        random.Random(seed).shuffle(order)

        for name in order:
            jobs, queues = make_jobs(steps_per_job, arrival_steps,
                                     args.batch_size, dataset)
            want_events = (si == 0 and name in ("round_robin", "srpt"))
            m, events = run_scheduler(name, jobs, queues, ppo, tokenizer,
                                      device, want_events=want_events)
            for k in results[name]:
                results[name][k].append(m[k])
            results["_raw"].append({"seed": seed, "scheduler": name,
                                    "jcts": m["jcts"], **{k: m[k] for k in
                                    ["mean_jct", "short_mean", "long_mean",
                                     "first_jct", "makespan", "mean_reward"]}})
            print(f"  [{name:11s}] mean_exp={m['mean_jct']:6.1f}s  "
                  f"short={m['short_mean']:6.1f}s  long={m['long_mean']:6.1f}s  "
                  f"final={m['makespan']:6.1f}s  reward={m['mean_reward']:+.3f}")
            if want_events:
                ev_path = Path(args.out).parent / f"pitch_events_{name}.json"
                with open(ev_path, "w") as f:
                    json.dump(events, f, indent=2)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {args.out}")


if __name__ == "__main__":
    main()
