"""
Plots the staggered-arrival baseline comparison.

Uses actual decision sequences from policy_stag_*.json files,
replayed against the FIFO measured step time (1.282s, cleanest baseline)
for a fair, confound-free JCT comparison.

Saves staggered_comparison.png to multilora_rl_system/ and multilora_rl_blog/.
"""
import json, os, shutil, statistics
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

BASE = os.path.dirname(os.path.abspath(__file__))
BLOG = os.path.join(BASE, "..", "multilora_rl_blog")

# ---------------------------------------------------------------------------
# Measured step time from FIFO (first/cleanest run)
# ---------------------------------------------------------------------------
with open(os.path.join(BASE, "events_stag_fifo.json")) as f:
    fifo_events = json.load(f)
fifo_rollouts = [e["end"] - e["start"] for e in fifo_events if e["phase"] == "Rollout"]
STEP_T = statistics.mean(fifo_rollouts + [e["end"] - e["start"]
                                           for e in fifo_events if e["phase"] == "Train"])
print(f"Measured step time (FIFO, Rollout+Train mean): {STEP_T:.4f}s")

# ---------------------------------------------------------------------------
# Replay each scheduler's actual decision sequence against fixed step time
# ---------------------------------------------------------------------------
SCHEDULERS = ["fifo", "sjf", "srpt", "rl", "round_robin"]
LABELS     = ["FIFO", "SJF", "SRPT\n(optimal)", "RL Agent", "Round-Robin"]
JOB_TYPES  = ["long"]*4 + ["short"]*4   # J0-J3 long, J4-J7 short

def replay(policy_path, step_t=STEP_T):
    with open(policy_path) as f:
        log = json.load(f)
    seq = [p["selected_job"] for p in log]
    t = 0.0
    jcts = [None] * 8
    for job_id in seq:
        t += step_t
        # check completion: count how many times this job appears up to now
        steps_done = seq[:seq.index(job_id, seq.index(job_id)) + 1].count(job_id)
        # simpler: track counts
    # redo cleanly
    done_counts = [0]*8
    total_steps = [12]*4 + [3]*4
    t = 0.0
    jcts = [None]*8
    for jid in seq:
        t += step_t
        done_counts[jid] += 1
        if done_counts[jid] == total_steps[jid]:
            jcts[jid] = t
    return seq, jcts

results = {}
for sched in SCHEDULERS:
    path = os.path.join(BASE, f"policy_stag_{sched}.json")
    seq, jcts = replay(path)
    short_jcts = [jcts[i] for i in range(4, 8)]
    long_jcts  = [jcts[i] for i in range(4)]
    results[sched] = {
        "seq":   seq,
        "jcts":  jcts,
        "first": min(jcts),
        "mean":  sum(jcts) / 8,
        "short": sum(short_jcts) / 4,
        "long":  sum(long_jcts) / 4,
        "ms":    max(jcts),
        "swaps": sum(1 for i in range(1, len(seq)) if seq[i] != seq[i-1]),
    }
    print(f"{sched:15s}  first={results[sched]['first']:.1f}s  "
          f"mean={results[sched]['mean']:.1f}s  "
          f"short={results[sched]['short']:.1f}s  "
          f"long={results[sched]['long']:.1f}s  "
          f"swaps={results[sched]['swaps']}")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
SHORT_ARRIVE = 2   # step at which J4-J7 become visible

COLORS = {
    "fifo":        "#dc2626",   # red
    "sjf":         "#ea580c",   # orange
    "srpt":        "#16a34a",   # green
    "rl":          "#7c3aed",   # purple
    "round_robin": "#6b7280",   # gray
}
JOB_PAL = plt.cm.Set2(np.linspace(0, 1, 8))

fig = plt.figure(figsize=(18, 12), facecolor="white")
gs  = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# --- Panel 1: Short-job Mean JCT (the headline metric) ---
ax1 = fig.add_subplot(gs[0, 0])
short_means = [results[s]["short"] for s in SCHEDULERS]
bars = ax1.bar(LABELS, short_means,
               color=[COLORS[s] for s in SCHEDULERS],
               width=0.55, edgecolor="white", linewidth=1.2)
for bar, val in zip(bars, short_means):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
             f"{val:.1f}s", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax1.set_title("Short-Job Mean JCT\n(J4–J7, arrive at step 2)", fontsize=11, fontweight="bold")
ax1.set_ylabel("JCT (seconds)", fontsize=10)
ax1.set_ylim(0, max(short_means) * 1.2)
ax1.spines[["top","right"]].set_visible(False)
ax1.tick_params(labelsize=9)

# annotate SRPT vs RL gap
srpt_s = results["srpt"]["short"]; rl_s = results["rl"]["short"]
ax1.annotate(f"RL = FIFO\n({rl_s:.1f}s)\nvs SRPT\n({srpt_s:.1f}s)\n= {rl_s/srpt_s:.1f}× worse",
             xy=(LABELS.index("RL Agent"), rl_s),
             xytext=(LABELS.index("SRPT\n(optimal)") + 0.3, rl_s * 0.65),
             fontsize=8, color="#7c3aed",
             arrowprops=dict(arrowstyle="-|>", color="#7c3aed", lw=1.3))

# --- Panel 2: Mean JCT (all jobs) ---
ax2 = fig.add_subplot(gs[0, 1])
means = [results[s]["mean"] for s in SCHEDULERS]
bars2 = ax2.bar(LABELS, means,
                color=[COLORS[s] for s in SCHEDULERS],
                width=0.55, edgecolor="white", linewidth=1.2)
for bar, val in zip(bars2, means):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{val:.1f}s", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax2.set_title("Mean JCT (all 8 jobs)", fontsize=11, fontweight="bold")
ax2.set_ylabel("JCT (seconds)", fontsize=10)
ax2.set_ylim(0, max(means) * 1.2)
ax2.spines[["top","right"]].set_visible(False)
ax2.tick_params(labelsize=9)

# --- Panel 3: Per-job JCT breakdown ---
ax3 = fig.add_subplot(gs[0, 2])
x = np.arange(8)
width = 0.15
for i, sched in enumerate(SCHEDULERS):
    offset = (i - 2) * width
    jcts_vals = results[sched]["jcts"]
    bars_j = ax3.bar(x + offset, jcts_vals, width,
                     color=COLORS[sched], alpha=0.85, edgecolor="white", linewidth=0.5,
                     label=LABELS[i])
ax3.axvline(3.5, color="black", linestyle="--", linewidth=1, alpha=0.4)
ax3.text(1.5, max(max(r["jcts"]) for r in results.values()) * 1.02,
         "Long jobs (12 steps)", ha="center", fontsize=8, color="#555")
ax3.text(5.5, max(max(r["jcts"]) for r in results.values()) * 1.02,
         "Short jobs\n(3 steps, arrive step 2)", ha="center", fontsize=8, color="#555")
ax3.set_xticks(x)
ax3.set_xticklabels([f"J{i}" for i in range(8)], fontsize=9)
ax3.set_title("Per-Job JCT by Scheduler", fontsize=11, fontweight="bold")
ax3.set_ylabel("JCT (seconds)", fontsize=10)
ax3.spines[["top","right"]].set_visible(False)
ax3.legend(fontsize=7, ncol=2, loc="upper left")

# --- Panels 4-8: Execution timeline for each scheduler (Gantt-style) ---
ax4 = fig.add_subplot(gs[1, :])
n_sched = len(SCHEDULERS)
lane_h  = 0.7
lane_gap = 0.15
total_steps = 60

for row, sched in enumerate(SCHEDULERS):
    y_base = (n_sched - 1 - row) * (lane_h + lane_gap)
    seq    = results[sched]["seq"]

    # Draw each step as a colored bar
    for step_i, jid in enumerate(seq):
        color = JOB_PAL[jid]
        ax4.barh(y_base + lane_h/2, 1,
                 left=step_i, height=lane_h,
                 color=color, edgecolor="white", linewidth=0.2, alpha=0.9)

    # Mark adapter swaps
    swaps = [i for i in range(1, len(seq)) if seq[i] != seq[i-1]]
    for sw in swaps:
        ax4.axvline(sw, ymin=(y_base)/(n_sched*(lane_h+lane_gap)),
                    ymax=(y_base+lane_h)/(n_sched*(lane_h+lane_gap)),
                    color="black", linewidth=1.5, linestyle="--", alpha=0.7)

    # Label
    ax4.text(-1.5, y_base + lane_h/2,
             f"{LABELS[row].replace(chr(10),' ')}\n({results[sched]['swaps']} swaps)",
             ha="right", va="center", fontsize=9, fontweight="bold",
             color=list(COLORS.values())[row])

# Short-job arrival marker
ax4.axvline(SHORT_ARRIVE, color="#f59e0b", linewidth=2, linestyle=":", alpha=0.9,
            label="Short jobs become available (step 2)")
ax4.text(SHORT_ARRIVE + 0.3,
         (n_sched*(lane_h+lane_gap)) * 1.01,
         "↑ J4–J7 arrive", fontsize=8.5, color="#d97706", fontweight="bold")

ax4.set_xlim(-12, total_steps + 1)
ax4.set_ylim(-0.1, n_sched*(lane_h+lane_gap))
ax4.set_xlabel("Global step index (0 → 59)", fontsize=10)
ax4.set_yticks([])
ax4.set_title("Decision Timelines: What Each Scheduler Does When Short Jobs Arrive at Step 2",
              fontsize=11, fontweight="bold", pad=10)
ax4.spines[["top","right","left"]].set_visible(False)

legend_patches = [mpatches.Patch(color=JOB_PAL[j],
                                 label=f"J{j} ({'long 12-step' if j < 4 else 'short 3-step'})")
                  for j in range(8)]
ax4.legend(handles=legend_patches, ncol=4, fontsize=8,
           loc="lower right", bbox_to_anchor=(1.0, -0.22))

fig.suptitle(
    "Staggered-Arrival Baseline Comparison — Qwen/Qwen2.5-0.5B · 8 Adapters · RTX 3050\n"
    "Workload: J0–J3 long (12 steps, arrive step 0) · J4–J7 short (3 steps, arrive step 2)\n"
    f"JCTs computed analytically from actual decision sequences · step time = {STEP_T:.3f}s",
    fontsize=12, fontweight="bold", y=1.03
)

out = os.path.join(BASE, "staggered_comparison.png")
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print(f"\nSaved → {out}")
if os.path.isdir(BLOG):
    shutil.copy2(out, os.path.join(BLOG, "staggered_comparison.png"))
    print(f"Copied → multilora_rl_blog/staggered_comparison.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Print final comparison table
# ---------------------------------------------------------------------------
print("\n=== FINAL COMPARISON TABLE (simulation, step_t={:.3f}s) ===".format(STEP_T))
print(f"{'Scheduler':<18} {'First JCT':>10} {'Mean JCT':>10} {'Short Mean':>11} {'Long Mean':>10} {'Makespan':>10} {'Swaps':>7}")
print("-"*80)
for sched, label in zip(SCHEDULERS, LABELS):
    r = results[sched]
    print(f"{label.replace(chr(10),' '):<18} {r['first']:>10.1f} {r['mean']:>10.1f} "
          f"{r['short']:>11.1f} {r['long']:>10.1f} {r['ms']:>10.1f} {r['swaps']:>7}")
