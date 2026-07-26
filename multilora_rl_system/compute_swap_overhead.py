"""
Computes and visualises the total preemption overhead metric for the
heterogeneous workload experiment.

Produces swap_overhead_analysis.png, saved to both:
  - multilora_rl_system/swap_overhead_analysis.png   (local)
  - multilora_rl_blog/swap_overhead_analysis.png     (blog assets)

Run from inside multilora_rl_system/:
  python compute_swap_overhead.py
"""
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

SWAP_COST_MS = 3.4463          # measured mean from swap_latency_results.json
SWAP_STD_MS  = 0.5170          # measured std

# ---------------------------------------------------------------------------
# 1. Compute metrics from event logs
# ---------------------------------------------------------------------------

def load_events(path):
    with open(path) as f:
        return json.load(f)

def compute_swap_metrics(events, scheduler_label):
    # Reconstruct step sequence (one entry per Rollout = one scheduling decision)
    steps = [e for e in events if e["phase"] == "Rollout"]
    steps.sort(key=lambda e: e["start"])

    job_sequence = [s["job_id"] for s in steps]

    # A swap occurs whenever consecutive steps have different job_id
    swap_indices = [i for i in range(1, len(job_sequence))
                    if job_sequence[i] != job_sequence[i - 1]]

    n_steps    = len(job_sequence)
    n_swaps    = len(swap_indices)
    makespan_s = max(e["end"] for e in events) - min(e["start"] for e in events)

    total_swap_ms  = n_swaps * SWAP_COST_MS
    swap_overhead_pct = (total_swap_ms / 1000.0) / makespan_s * 100.0

    # Per-job: how many times was this job interrupted (preempted away from)
    preemptions = {}
    for i in swap_indices:
        j = job_sequence[i - 1]
        preemptions[j] = preemptions.get(j, 0) + 1

    # Actual transitions (from_job, to_job)
    transitions = [(job_sequence[i - 1], job_sequence[i]) for i in swap_indices]

    return {
        "label":             scheduler_label,
        "n_steps":           n_steps,
        "n_swaps":           n_swaps,
        "makespan_s":        makespan_s,
        "total_swap_ms":     total_swap_ms,
        "swap_overhead_pct": swap_overhead_pct,
        "swaps_per_step":    n_swaps / n_steps,
        "preemptions":       preemptions,
        "transitions":       transitions,
        "job_sequence":      job_sequence,
    }

BASE = os.path.dirname(os.path.abspath(__file__))
rl_metrics = compute_swap_metrics(
    load_events(os.path.join(BASE, "events_rl_hetero.json")),
    "RL Preemptive"
)
rr_metrics = compute_swap_metrics(
    load_events(os.path.join(BASE, "events_round_robin_hetero.json")),
    "Round-Robin"
)

print("=== Preemption Overhead Analysis — Heterogeneous Workload ===")
for m in (rl_metrics, rr_metrics):
    print(f"\n{m['label']}:")
    print(f"  Total steps:          {m['n_steps']}")
    print(f"  Total adapter swaps:  {m['n_swaps']}")
    print(f"  Swaps per step:       {m['swaps_per_step']:.3f}")
    print(f"  Makespan:             {m['makespan_s']:.1f}s")
    print(f"  Total swap overhead:  {m['total_swap_ms']:.1f} ms  ({m['total_swap_ms']/1000:.4f}s)")
    print(f"  % GPU time swapping:  {m['swap_overhead_pct']:.4f}%")
    print(f"  Preemptions per job:  {dict(sorted(m['preemptions'].items()))}")
    print(f"  Transitions:          {m['transitions']}")

# ---------------------------------------------------------------------------
# 2. Plot
# ---------------------------------------------------------------------------

BLUE  = "#2563eb"
RED   = "#dc2626"
GRAY  = "#6b7280"
GREEN = "#16a34a"

fig = plt.figure(figsize=(16, 10))
fig.patch.set_facecolor("white")
gs = GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.38)

labels = ["Round-Robin", "RL Preemptive"]
colors = [RED, BLUE]

# --- Panel 1: Total adapter swaps ---
ax1 = fig.add_subplot(gs[0, 0])
bars = ax1.bar(labels, [rr_metrics["n_swaps"], rl_metrics["n_swaps"]],
               color=colors, width=0.5, edgecolor="white", linewidth=1.2)
for bar, val in zip(bars, [rr_metrics["n_swaps"], rl_metrics["n_swaps"]]):
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
             str(val), ha="center", va="bottom", fontsize=13, fontweight="bold")
ax1.set_title("Total Adapter Swaps", fontsize=12, fontweight="bold", pad=10)
ax1.set_ylabel("Number of swaps", fontsize=10)
ax1.set_ylim(0, 95)
ax1.spines[["top", "right"]].set_visible(False)
ax1.tick_params(labelsize=10)

reduction_pct = (1 - rl_metrics["n_swaps"] / rr_metrics["n_swaps"]) * 100
ax1.annotate(f"−{reduction_pct:.0f}%", xy=(1, rl_metrics["n_swaps"]),
             xytext=(1.18, rr_metrics["n_swaps"] / 2),
             fontsize=11, color=GREEN, fontweight="bold",
             arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.5))

# --- Panel 2: Total swap overhead (ms) ---
ax2 = fig.add_subplot(gs[0, 1])
overhead_vals = [rr_metrics["total_swap_ms"], rl_metrics["total_swap_ms"]]
bars2 = ax2.bar(labels, overhead_vals, color=colors, width=0.5,
                edgecolor="white", linewidth=1.2)
for bar, val in zip(bars2, overhead_vals):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
             f"{val:.1f} ms", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax2.set_title("Total Swap Overhead", fontsize=12, fontweight="bold", pad=10)
ax2.set_ylabel("Overhead (ms)", fontsize=10)
ax2.set_ylim(0, 310)
ax2.spines[["top", "right"]].set_visible(False)
ax2.tick_params(labelsize=10)

overhead_saving_ms = rr_metrics["total_swap_ms"] - rl_metrics["total_swap_ms"]
ax2.annotate(f"−{overhead_saving_ms:.0f} ms\nsaved",
             xy=(1, rl_metrics["total_swap_ms"]),
             xytext=(1.18, rr_metrics["total_swap_ms"] / 2),
             fontsize=10, color=GREEN, fontweight="bold", ha="left",
             arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.5))

# --- Panel 3: % GPU time spent swapping ---
ax3 = fig.add_subplot(gs[0, 2])
pct_vals = [rr_metrics["swap_overhead_pct"], rl_metrics["swap_overhead_pct"]]
bars3 = ax3.bar(labels, pct_vals, color=colors, width=0.5,
                edgecolor="white", linewidth=1.2)
for bar, val in zip(bars3, pct_vals):
    ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
             f"{val:.4f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax3.set_title("% GPU Time Spent Swapping", fontsize=12, fontweight="bold", pad=10)
ax3.set_ylabel("% of makespan", fontsize=10)
ax3.set_ylim(0, 0.28)
ax3.spines[["top", "right"]].set_visible(False)
ax3.tick_params(labelsize=10)
ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.3f}%"))

# --- Panel 4: Swaps per step (thrashing rate) ---
ax4 = fig.add_subplot(gs[0, 3])
sps_vals = [rr_metrics["swaps_per_step"], rl_metrics["swaps_per_step"]]
bars4 = ax4.bar(labels, sps_vals, color=colors, width=0.5,
                edgecolor="white", linewidth=1.2)
for bar, val in zip(bars4, sps_vals):
    ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
             f"{val:.3f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
ax4.axhline(1.0, color=GRAY, linestyle="--", linewidth=1, alpha=0.6, label="1 swap/step ceiling")
ax4.set_title("Swaps per Step\n(Thrashing Rate)", fontsize=12, fontweight="bold", pad=10)
ax4.set_ylabel("Swaps / step", fontsize=10)
ax4.set_ylim(0, 1.15)
ax4.spines[["top", "right"]].set_visible(False)
ax4.tick_params(labelsize=10)
ax4.legend(fontsize=8, loc="upper right")

# annotation: RL is 1 swap per 11.4 steps
ax4.annotate("1 swap\nper 11 steps", xy=(1, rl_metrics["swaps_per_step"]),
             xytext=(0.55, 0.35), fontsize=9, color=BLUE,
             arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.2))

# --- Panel 5: Stacked makespan breakdown (compute vs swap) ---
ax5 = fig.add_subplot(gs[1, :2])

schedulers = ["Round-Robin", "RL Preemptive"]
compute_s  = [rr_metrics["makespan_s"] - rr_metrics["total_swap_ms"] / 1000,
              rl_metrics["makespan_s"] - rl_metrics["total_swap_ms"] / 1000]
swap_s     = [rr_metrics["total_swap_ms"] / 1000,
              rl_metrics["total_swap_ms"] / 1000]

x = np.arange(len(schedulers))
width = 0.4
b1 = ax5.bar(x, compute_s, width, label="GPU Compute (Rollout + Train)",
             color=[RED, BLUE], alpha=0.85, edgecolor="white")
b2 = ax5.bar(x, swap_s, width, bottom=compute_s,
             label=f"Swap Overhead ({SWAP_COST_MS:.2f} ms × N swaps)",
             color=["#f97316", "#f97316"], alpha=0.9, edgecolor="white",
             hatch="///")

for i, (c, s, total) in enumerate(zip(compute_s, swap_s, [rr_metrics["makespan_s"], rl_metrics["makespan_s"]])):
    ax5.text(i, total + 1.5, f"{total:.1f}s total", ha="center", fontsize=11, fontweight="bold")
    ax5.text(i, c + s / 2, f"{s*1000:.1f} ms\n({s/total*100:.3f}%)",
             ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")

ax5.set_xticks(x)
ax5.set_xticklabels(schedulers, fontsize=11)
ax5.set_ylabel("Wall-clock time (s)", fontsize=10)
ax5.set_title("Makespan Breakdown: Compute vs Swap Overhead", fontsize=12, fontweight="bold", pad=10)
ax5.set_ylim(0, 140)
ax5.spines[["top", "right"]].set_visible(False)
ax5.legend(fontsize=9, loc="upper right")

# --- Panel 6: Transition map — RL has no thrashing ---
ax6 = fig.add_subplot(gs[1, 2:])
ax6.set_facecolor("#f8fafc")

rl_seq  = rl_metrics["job_sequence"]
rr_seq  = rr_metrics["job_sequence"]

job_colors = plt.cm.Set2(np.linspace(0, 1, 8))

# RL timeline (top strip)
y_rl = 0.7
for i, jid in enumerate(rl_seq):
    ax6.barh(y_rl, 1, left=i, height=0.25, color=job_colors[jid],
             edgecolor="white", linewidth=0.3)

# RR timeline (bottom strip)
y_rr = 0.25
for i, jid in enumerate(rr_seq):
    ax6.barh(y_rr, 1, left=i, height=0.25, color=job_colors[jid],
             edgecolor="white", linewidth=0.3)

# Mark swap points on RL strip
for idx in [i for i in range(1, len(rl_seq)) if rl_seq[i] != rl_seq[i-1]]:
    ax6.axvline(idx, ymin=0.57, ymax=0.86, color="black", linewidth=1.5, linestyle="--", alpha=0.7)
    ax6.text(idx, y_rl + 0.16, "↕", ha="center", fontsize=9, color="black")

# Mark swap points on RR strip
for idx in [i for i in range(1, len(rr_seq)) if rr_seq[i] != rr_seq[i-1]]:
    ax6.axvline(idx, ymin=0.13, ymax=0.43, color="black", linewidth=0.5, linestyle="-", alpha=0.25)

ax6.set_xlim(0, 80)
ax6.set_ylim(0, 1.0)
ax6.set_yticks([y_rr, y_rl])
ax6.set_yticklabels(["Round-Robin\n(78 swaps)", "RL Preemptive\n(7 swaps)"], fontsize=10)
ax6.set_xlabel("Global step index (0 → 79)", fontsize=10)
ax6.set_title("Job Execution Timeline  (color = adapter ID)", fontsize=12, fontweight="bold", pad=10)
ax6.spines[["top", "right"]].set_visible(False)

legend_patches = [mpatches.Patch(color=job_colors[j],
                                 label=f"Job {j} ({'short' if j < 4 else 'long'})")
                  for j in range(8)]
ax6.legend(handles=legend_patches, ncol=4, fontsize=8,
           loc="upper center", bbox_to_anchor=(0.5, -0.18))

# ---------------------------------------------------------------------------
# 3. Main title and save
# ---------------------------------------------------------------------------
fig.suptitle(
    "Total Preemption Overhead — Heterogeneous Workload\n"
    "Qwen/Qwen2.5-0.5B · 8 LoRA Adapters · RTX 3050 · "
    f"swap cost: {SWAP_COST_MS:.2f} ms ± {SWAP_STD_MS:.2f} ms (n=200)",
    fontsize=13, fontweight="bold", y=1.01
)

out_local = os.path.join(BASE, "swap_overhead_analysis.png")
fig.savefig(out_local, dpi=150, bbox_inches="tight", facecolor="white")
print(f"\nSaved → {out_local}")

blog_dir = os.path.join(BASE, "..", "multilora_rl_blog")
if os.path.isdir(blog_dir):
    out_blog = os.path.join(blog_dir, "swap_overhead_analysis.png")
    shutil.copy2(out_local, out_blog)
    print(f"Copied → {out_blog}")

plt.close(fig)
print("Done.")
