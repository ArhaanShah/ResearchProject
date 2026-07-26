"""
Publication-quality graphs: RL-preemptive vs SJF-BSBF vs Pollux.

Generates 6 plots saved to results/graphs/:
  1. mean_jct_bar.png        — Mean avg JCT bar chart across all workloads
  2. jct_vs_load.png         — Avg JCT as load increases (compression axis)
  3. jct_cdf.png             — CDF of individual job JCTs
  4. improvement_box.png     — Per-workload JCT improvement distribution
  5. p90_bar.png             — P90 (tail) JCT bar chart
  6. makespan_bar.png        — Makespan bar chart

Usage:
    PYTHONPATH=. .venv/bin/python plot_comparison.py
"""
from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.env import TickEvent
from gpu_env.trace_loader import load_philly_trace
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_env.pollux import run_pollux_workload
from gpu_rl import FEATURE_DIM
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.rollout import run_episode

# ── aesthetics ──────────────────────────────────────────────────────────────
COLORS = {
    "SJF-BSBF":       "#4e79a7",
    "Pollux":         "#f28e2b",
    "RL-preemptive":  "#e15759",
    "SRPT":           "#76b7b2",
}
HATCHES = {"SJF-BSBF": "", "Pollux": "//", "RL-preemptive": "", "SRPT": ".."}

plt.rcParams.update({
    "font.family":  "DejaVu Sans",
    "font.size":    11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":    True,
    "grid.alpha":   0.35,
    "grid.linestyle": "--",
})

TRACE_PATH   = "trace-data/parsed_philly.csv"
NUM_SERVERS  = 4
GPUS         = 4
NUM_JOBS     = 40
SEEDS        = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
COMPRESSIONS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]


# ── workload helpers ─────────────────────────────────────────────────────────

def make_jobs(seed: int, comp: float) -> List:
    base = load_philly_trace(csv_path=TRACE_PATH, num_jobs=NUM_JOBS, seed=seed)
    jobs = copy.deepcopy(base)
    for j in jobs:
        j.arrival_time *= comp
    return jobs


def make_env_heuristic(jobs, sched_fn) -> Environment:
    env = Environment(
        num_servers=NUM_SERVERS, gpus_per_server=GPUS,
        scheduler=sched_fn,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
    )
    env.jobs = copy.deepcopy(jobs)
    for j in env.jobs:
        env.timeline.push(j.arrival_time, ("arrival", j.job_id))
    env.timeline.push(0.0, TickEvent())
    return env


def make_env_rl(jobs) -> Environment:
    env = Environment(
        num_servers=NUM_SERVERS, gpus_per_server=GPUS,
        scheduler=None,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
        auto_schedule_events=False,
    )
    env.jobs = copy.deepcopy(jobs)
    env.pending_jobs = []
    env.running_jobs = []
    env.finished_jobs = []
    env.wall_time = 0.0
    env.max_time = float("inf")
    env.timeline.reset()
    env.cluster.reset()
    for j in env.jobs:
        env.timeline.push(j.arrival_time, ("arrival", j.job_id))
    env.timeline.push(180.0, TickEvent())
    return env


# ── runners ──────────────────────────────────────────────────────────────────

def run_sjf(jobs) -> Tuple[List[float], float, float]:
    """Returns (per-job JCTs, makespan, avg_jct)."""
    env = make_env_heuristic(jobs, sjf_bsbf_schedule)
    done = False
    while not done:
        _, _, done = env.step()
    jcts = sorted(j.completion_time - j.arrival_time for j in env.finished_jobs)
    ms   = max(j.completion_time for j in env.finished_jobs)
    return jcts, ms, float(np.mean(jcts))


def run_pollux(jobs) -> Tuple[List[float], float, float]:
    result = run_pollux_workload(jobs, num_servers=NUM_SERVERS, gpus_per_server=GPUS)
    jcts = sorted(
        j.completion_time - j.arrival_time
        for j in result["env"].jobs if j.completion_time >= 0
    )
    ms = result["makespan"]
    return jcts, ms, float(np.mean(jcts))


def run_rl(jobs, policy, device) -> Tuple[List[float], float, float]:
    _, summary, env = run_episode(
        policy, make_env_rl(jobs),
        deterministic=True, collect=False, device=device,
    )
    jcts = sorted(j.completion_time - j.arrival_time for j in env.finished_jobs)
    ms   = summary["makespan"]
    return jcts, ms, summary["avg_jct"]


# ── data collection ──────────────────────────────────────────────────────────

def collect_all(policy, device) -> Dict:
    """
    Returns nested dict:
      data[scheduler][comp] = {
          "all_jcts": [...],   # every individual job JCT across all seeds
          "mean_jcts": [...],  # per-seed avg JCT
          "makespans": [...],
      }
    """
    schedulers = ["SJF-BSBF", "Pollux", "RL-preemptive"]
    data = {s: {c: {"all_jcts": [], "mean_jcts": [], "makespans": []}
                for c in COMPRESSIONS}
            for s in schedulers}

    total = len(SEEDS) * len(COMPRESSIONS)
    done_count = 0
    for seed in SEEDS:
        for comp in COMPRESSIONS:
            jobs = make_jobs(seed, comp)
            done_count += 1
            print(f"  [{done_count}/{total}] seed={seed} comp={comp:.2f}", end="  ", flush=True)

            jcts_s, ms_s, avg_s = run_sjf(jobs)
            data["SJF-BSBF"][comp]["all_jcts"].extend(jcts_s)
            data["SJF-BSBF"][comp]["mean_jcts"].append(avg_s)
            data["SJF-BSBF"][comp]["makespans"].append(ms_s)

            jcts_p, ms_p, avg_p = run_pollux(jobs)
            data["Pollux"][comp]["all_jcts"].extend(jcts_p)
            data["Pollux"][comp]["mean_jcts"].append(avg_p)
            data["Pollux"][comp]["makespans"].append(ms_p)

            jcts_r, ms_r, avg_r = run_rl(jobs, policy, device)
            data["RL-preemptive"][comp]["all_jcts"].extend(jcts_r)
            data["RL-preemptive"][comp]["mean_jcts"].append(avg_r)
            data["RL-preemptive"][comp]["makespans"].append(ms_r)

            print(f"SJF={avg_s:.0f}s  Pollux={avg_p:.0f}s  RL={avg_r:.0f}s")

    return data


# ── plots ─────────────────────────────────────────────────────────────────────

def _bar(ax, names, values, ylabel, title, baseline=None):
    x = np.arange(len(names))
    bars = ax.bar(x, values, color=[COLORS[n] for n in names],
                  hatch=[HATCHES[n] for n in names],
                  edgecolor="black", linewidth=0.7, width=0.55)
    if baseline is not None:
        ax.axhline(baseline, color="grey", linestyle="--", linewidth=1.0,
                   label="SJF-BSBF baseline")
    for bar, val in zip(bars, values):
        if baseline:
            d = (1 - val / baseline) * 100
            label = f"{d:+.1f}%"
        else:
            label = f"{val:.0f}"
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.015,
                label, ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.22)


def plot_mean_jct_bar(data, out_dir):
    names = ["SJF-BSBF", "Pollux", "RL-preemptive"]
    means = [np.mean([v for c in COMPRESSIONS for v in data[n][c]["mean_jcts"]])
             for n in names]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    _bar(ax, names, means, "Mean Avg JCT (s)",
         "Mean Average JCT — Contended Philly Workloads", baseline=means[0])
    patches = [mpatches.Patch(facecolor=COLORS[n], edgecolor="black",
               hatch=HATCHES[n], label=n) for n in names]
    ax.legend(handles=patches, fontsize=9, loc="upper left")
    plt.tight_layout()
    plt.savefig(out_dir / "mean_jct_bar.png", dpi=180)
    plt.close()
    print("  → mean_jct_bar.png")


def plot_p90_bar(data, out_dir):
    names = ["SJF-BSBF", "Pollux", "RL-preemptive"]
    p90s = [np.mean([np.percentile(data[n][c]["all_jcts"], 90)
                     for c in COMPRESSIONS])
            for n in names]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    _bar(ax, names, p90s, "Mean P90 JCT (s)",
         "P90 Tail Latency — Contended Philly Workloads", baseline=p90s[0])
    patches = [mpatches.Patch(facecolor=COLORS[n], edgecolor="black",
               hatch=HATCHES[n], label=n) for n in names]
    ax.legend(handles=patches, fontsize=9, loc="upper left")
    plt.tight_layout()
    plt.savefig(out_dir / "p90_bar.png", dpi=180)
    plt.close()
    print("  → p90_bar.png")


def plot_makespan_bar(data, out_dir):
    names = ["SJF-BSBF", "Pollux", "RL-preemptive"]
    ms = [np.mean([v for c in COMPRESSIONS for v in data[n][c]["makespans"]])
          for n in names]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    _bar(ax, names, ms, "Mean Makespan (s)",
         "Makespan — Contended Philly Workloads", baseline=ms[0])
    patches = [mpatches.Patch(facecolor=COLORS[n], edgecolor="black",
               hatch=HATCHES[n], label=n) for n in names]
    ax.legend(handles=patches, fontsize=9, loc="upper left")
    plt.tight_layout()
    plt.savefig(out_dir / "makespan_bar.png", dpi=180)
    plt.close()
    print("  → makespan_bar.png")


def plot_jct_vs_load(data, out_dir):
    names   = ["SJF-BSBF", "Pollux", "RL-preemptive"]
    # x-axis: load factor = 1/compression (higher = more contended)
    loads   = [1.0 / c for c in COMPRESSIONS]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in names:
        means  = [np.mean(data[name][c]["mean_jcts"]) for c in COMPRESSIONS]
        stds   = [np.std(data[name][c]["mean_jcts"])  for c in COMPRESSIONS]
        ax.plot(loads, means, marker="o", color=COLORS[name],
                linewidth=2, markersize=6, label=name)
        ax.fill_between(loads,
                        [m - s for m, s in zip(means, stds)],
                        [m + s for m, s in zip(means, stds)],
                        color=COLORS[name], alpha=0.12)

    ax.set_xlabel("Load Factor  (higher → more contended)", fontsize=11)
    ax.set_ylabel("Mean Avg JCT (s)", fontsize=11)
    ax.set_title("JCT vs Load Factor", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xlim(min(loads) * 0.95, max(loads) * 1.02)
    plt.tight_layout()
    plt.savefig(out_dir / "jct_vs_load.png", dpi=180)
    plt.close()
    print("  → jct_vs_load.png")


def plot_jct_cdf(data, out_dir):
    names = ["SJF-BSBF", "Pollux", "RL-preemptive"]
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for name in names:
        all_jcts = sorted([j for c in COMPRESSIONS for j in data[name][c]["all_jcts"]])
        cdf = np.arange(1, len(all_jcts) + 1) / len(all_jcts)
        ax.plot(all_jcts, cdf, color=COLORS[name], linewidth=2, label=name)
        # Mark median and P90
        p50 = np.percentile(all_jcts, 50)
        p90 = np.percentile(all_jcts, 90)
        ax.axvline(p90, color=COLORS[name], linestyle=":", linewidth=1.0, alpha=0.6)

    ax.axhline(0.90, color="grey", linestyle="--", linewidth=0.8, alpha=0.7, label="P90")
    ax.axhline(0.50, color="grey", linestyle=":",  linewidth=0.8, alpha=0.7, label="P50")
    ax.set_xlabel("Job Completion Time (s)", fontsize=11)
    ax.set_ylabel("CDF", fontsize=11)
    ax.set_title("CDF of Job Completion Times", fontsize=12, fontweight="bold")
    ax.set_xlim(0, np.percentile(
        [j for n in names for c in COMPRESSIONS for j in data[n][c]["all_jcts"]], 97))
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(out_dir / "jct_cdf.png", dpi=180)
    plt.close()
    print("  → jct_cdf.png")


def plot_improvement_box(data, out_dir):
    """Per-(seed,compression) JCT improvement vs SJF-BSBF, as box plots."""
    names = ["Pollux", "RL-preemptive"]
    deltas = {n: [] for n in names}

    for seed in SEEDS:
        for comp in COMPRESSIONS:
            sjf_jct = np.mean(data["SJF-BSBF"][comp]["mean_jcts"])
            for name in names:
                jct = data[name][comp]["mean_jcts"][SEEDS.index(seed)]
                deltas[name].append((1 - jct / sjf_jct) * 100)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    box_data = [deltas[n] for n in names]
    bp = ax.boxplot(box_data, tick_labels=names, patch_artist=True,
                    widths=0.45, medianprops=dict(color="black", linewidth=2))
    for patch, name in zip(bp["boxes"], names):
        patch.set_facecolor(COLORS[name])
        patch.set_alpha(0.75)
    ax.axhline(0, color="grey", linestyle="--", linewidth=1.0, label="SJF-BSBF")
    ax.set_ylabel("JCT improvement vs SJF-BSBF (%)", fontsize=11)
    ax.set_title("Per-workload JCT Improvement Distribution",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    # Annotate medians
    for i, name in enumerate(names, 1):
        med = np.median(deltas[name])
        ax.text(i, med + 1.0, f"{med:+.1f}%", ha="center",
                fontsize=9, fontweight="bold", color=COLORS[name])
    plt.tight_layout()
    plt.savefig(out_dir / "improvement_box.png", dpi=180)
    plt.close()
    print("  → improvement_box.png")


def plot_summary_grid(data, out_dir):
    """4-panel summary figure combining the key charts."""
    names = ["SJF-BSBF", "Pollux", "RL-preemptive"]
    loads = [1.0 / c for c in COMPRESSIONS]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("RL-preemptive vs SJF-BSBF vs Pollux\n"
                 "Contended Philly GPU Workloads",
                 fontsize=14, fontweight="bold", y=1.01)

    # ── top-left: mean JCT bar ──
    ax = axes[0, 0]
    means = [np.mean([v for c in COMPRESSIONS for v in data[n][c]["mean_jcts"]])
             for n in names]
    x = np.arange(len(names))
    bars = ax.bar(x, means, color=[COLORS[n] for n in names],
                  hatch=[HATCHES[n] for n in names],
                  edgecolor="black", linewidth=0.7, width=0.55)
    ax.axhline(means[0], color="grey", linestyle="--", linewidth=0.9)
    for bar, m, name in zip(bars, means, names):
        d = (1 - m / means[0]) * 100
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + means[0] * 0.02,
                f"{d:+.1f}%", ha="center", va="bottom",
                fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Mean Avg JCT (s)")
    ax.set_title("Mean Avg JCT", fontweight="bold")
    ax.set_ylim(0, max(means) * 1.25)

    # ── top-right: JCT vs load ──
    ax = axes[0, 1]
    for name in names:
        ys   = [np.mean(data[name][c]["mean_jcts"]) for c in COMPRESSIONS]
        stds = [np.std(data[name][c]["mean_jcts"])  for c in COMPRESSIONS]
        ax.plot(loads, ys, marker="o", color=COLORS[name],
                linewidth=2, markersize=5, label=name)
        ax.fill_between(loads, [y-s for y, s in zip(ys, stds)],
                        [y+s for y, s in zip(ys, stds)],
                        color=COLORS[name], alpha=0.12)
    ax.set_xlabel("Load Factor (higher = more contended)")
    ax.set_ylabel("Mean Avg JCT (s)")
    ax.set_title("JCT vs Load Factor", fontweight="bold")
    ax.legend(fontsize=9)

    # ── bottom-left: CDF ──
    ax = axes[1, 0]
    for name in names:
        jcts = sorted([j for c in COMPRESSIONS for j in data[name][c]["all_jcts"]])
        cdf  = np.arange(1, len(jcts) + 1) / len(jcts)
        ax.plot(jcts, cdf, color=COLORS[name], linewidth=2, label=name)
    ax.axhline(0.90, color="grey", linestyle="--", linewidth=0.8, alpha=0.7, label="P90")
    ax.axhline(0.50, color="grey", linestyle=":",  linewidth=0.8, alpha=0.7, label="P50")
    xlim = np.percentile(
        [j for n in names for c in COMPRESSIONS for j in data[n][c]["all_jcts"]], 97)
    ax.set_xlim(0, xlim)
    ax.set_xlabel("Job Completion Time (s)")
    ax.set_ylabel("CDF")
    ax.set_title("CDF of Job Completion Times", fontweight="bold")
    ax.legend(fontsize=9)

    # ── bottom-right: improvement boxplot ──
    ax = axes[1, 1]
    box_names = ["Pollux", "RL-preemptive"]
    box_data  = []
    for name in box_names:
        deltas = []
        for si, seed in enumerate(SEEDS):
            for comp in COMPRESSIONS:
                sjf_avg = data["SJF-BSBF"][comp]["mean_jcts"][si]
                n_avg   = data[name][comp]["mean_jcts"][si]
                deltas.append((1 - n_avg / sjf_avg) * 100)
        box_data.append(deltas)
    bp = ax.boxplot(box_data, tick_labels=box_names, patch_artist=True,
                    widths=0.45, medianprops=dict(color="black", linewidth=2))
    for patch, name in zip(bp["boxes"], box_names):
        patch.set_facecolor(COLORS[name]); patch.set_alpha(0.75)
    ax.axhline(0, color="grey", linestyle="--", linewidth=1.0, label="SJF-BSBF")
    ax.set_ylabel("JCT improvement vs SJF-BSBF (%)")
    ax.set_title("Per-workload Improvement Distribution", fontweight="bold")
    ax.legend(fontsize=9)
    for i, (name, bd) in enumerate(zip(box_names, box_data), 1):
        med = np.median(bd)
        ax.text(i, med + 0.8, f"{med:+.1f}%", ha="center",
                fontsize=9, fontweight="bold", color=COLORS[name])

    plt.tight_layout()
    plt.savefig(out_dir / "summary_grid.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("  → summary_grid.png")


# ── main ──────────────────────────────────────────────────────────────────────

def load_policy(device):
    for path in [
        "models/gpu_rl/srpt_preemptive_best.pt",
        "models/gpu_rl/philly_32gpu_best.pt",
        "models/gpu_rl/ppo_phase2_fixed_best.pt",
    ]:
        if not Path(path).exists():
            continue
        try:
            ckpt   = torch.load(path, map_location=device, weights_only=False)
            policy = CandidateActorCritic(
                feature_dim=FEATURE_DIM, hidden_dim=128,
                num_layers=4, dropout=0.0, architecture="residual",
            ).to(device)
            policy.load_state_dict(ckpt["model_state_dict"])
            policy.eval()
            print(f"RL policy: {path}")
            return policy
        except Exception as e:
            print(f"  skip {path}: {e}")
    raise RuntimeError("No valid RL checkpoint found.")


def main():
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("results/graphs")
    out_dir.mkdir(parents=True, exist_ok=True)

    policy = load_policy(device)

    print(f"\nCollecting data: {len(SEEDS)} seeds × {len(COMPRESSIONS)} compressions "
          f"× 3 schedulers = {len(SEEDS)*len(COMPRESSIONS)*3} runs\n")
    data = collect_all(policy, device)

    print("\nGenerating plots...")
    plot_mean_jct_bar(data, out_dir)
    plot_p90_bar(data, out_dir)
    plot_makespan_bar(data, out_dir)
    plot_jct_vs_load(data, out_dir)
    plot_jct_cdf(data, out_dir)
    plot_improvement_box(data, out_dir)
    plot_summary_grid(data, out_dir)

    # Print aggregate numbers
    names = ["SJF-BSBF", "Pollux", "RL-preemptive"]
    print("\n── Aggregate Results ──────────────────────────────────────────")
    print(f"{'Scheduler':<20} {'mean JCT':>10} {'vs SJF':>9} {'P90 JCT':>10} {'makespan':>10}")
    print("-" * 55)
    sjf_mean = np.mean([v for c in COMPRESSIONS for v in data["SJF-BSBF"][c]["mean_jcts"]])
    for name in names:
        m    = np.mean([v for c in COMPRESSIONS for v in data[name][c]["mean_jcts"]])
        p90  = np.mean([np.percentile(data[name][c]["all_jcts"], 90) for c in COMPRESSIONS])
        ms   = np.mean([v for c in COMPRESSIONS for v in data[name][c]["makespans"]])
        d    = (1 - m / sjf_mean) * 100
        print(f"  {name:<18} {m:>10.0f} {d:>+8.1f}% {p90:>10.0f} {ms:>10.0f}")
    print(f"\nAll plots saved to {out_dir}/")


if __name__ == "__main__":
    main()
