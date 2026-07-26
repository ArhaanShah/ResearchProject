"""Generate all paper-quality plots from the Philly RL evaluation results."""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "lines.linewidth": 2.0,
    "lines.markersize": 7,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

OUT = Path("results/paper_plots")
OUT.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# Load evaluation data
# ──────────────────────────────────────────────────────────────────────────────
df = pd.read_csv("results/philly_final_results.csv")

# High-load subset (k <= 0.20, where scheduling decisions matter)
hl = df[df["k"] <= 0.20].copy()

SJF_COLOR  = "#6c757d"
SRPT_COLOR = "#2ca02c"
RL_COLOR   = "#1f77b4"

MARKERS = {"sjf": "s", "srpt": "^", "rl": "o"}

# ──────────────────────────────────────────────────────────────────────────────
# Plot 1: Mean JCT vs load factor k
# ──────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(df["k"], df["sjf_avg_jct"],  marker=MARKERS["sjf"],  color=SJF_COLOR,
        label="SJF-BSBF (baseline)", linestyle="--")
ax.plot(df["k"], df["srpt_avg_jct"], marker=MARKERS["srpt"], color=SRPT_COLOR,
        label="SRPT (clairvoyant oracle)", linestyle=":")
ax.plot(df["k"], df["rl_avg_jct"],   marker=MARKERS["rl"],   color=RL_COLOR,
        label="RL-PPO (ours)", linestyle="-")

# Annotate the target operating point
k08_row = df[df["k"] == 0.08].iloc[0]
ax.annotate(
    f"k=0.08\n+{k08_row['rl_gain_pct']:.1f}%",
    xy=(0.08, k08_row["rl_avg_jct"]),
    xytext=(0.12, k08_row["rl_avg_jct"] + 120),
    arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
    fontsize=9, ha="center",
)

ax.set_xscale("log")
ax.set_xlabel("Arrival compression factor $k$ (lower = more load)")
ax.set_ylabel("Mean JCT (s)")
ax.set_title("Mean Job Completion Time vs Cluster Load\n(Philly trace, 32 GPUs)")
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3, which="both")
ax.set_xlim(0.035, 1.1)

plt.tight_layout()
plt.savefig(OUT / "fig_jct_vs_k.pdf")
plt.savefig(OUT / "fig_jct_vs_k.png")
plt.close()
print("Saved fig_jct_vs_k")


# ──────────────────────────────────────────────────────────────────────────────
# Plot 2: JCT improvement over SJF-BSBF (%) vs k
# ──────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
ax.axhline(0,  color="black", linewidth=0.8, linestyle="-")
ax.axhline(15, color="red",   linewidth=1.2, linestyle="--", label="15% target")

ax.fill_between(df["k"], df["rl_gain_pct"], 0,
                where=(df["rl_gain_pct"] > 0), alpha=0.12, color=RL_COLOR)
ax.plot(df["k"], df["rl_gain_pct"],   marker=MARKERS["rl"],   color=RL_COLOR,
        label="RL-PPO vs SJF-BSBF", linestyle="-")
ax.plot(df["k"], df["srpt_gain_pct"], marker=MARKERS["srpt"], color=SRPT_COLOR,
        label="SRPT oracle vs SJF-BSBF", linestyle=":", alpha=0.8)

# Annotate peak
peak = df.loc[df["rl_gain_pct"].idxmax()]
ax.annotate(
    f"+{peak['rl_gain_pct']:.1f}%\n(k={peak['k']:.4f})",
    xy=(peak["k"], peak["rl_gain_pct"]),
    xytext=(peak["k"] * 1.8, peak["rl_gain_pct"] - 3),
    arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
    fontsize=9, ha="center",
)

ax.set_xscale("log")
ax.set_xlabel("Arrival compression factor $k$")
ax.set_ylabel("Mean JCT improvement over SJF-BSBF (%)")
ax.set_title("RL Gain vs Load Factor\n(Philly trace, 32 GPUs)")
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3, which="both")
ax.set_xlim(0.035, 1.1)
ax.set_ylim(-2, 34)

plt.tight_layout()
plt.savefig(OUT / "fig_gain_vs_k.pdf")
plt.savefig(OUT / "fig_gain_vs_k.png")
plt.close()
print("Saved fig_gain_vs_k")


# ──────────────────────────────────────────────────────────────────────────────
# Plot 3: Combined 2-panel (suitable as single paper figure)
# ──────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

ax = axes[0]
ax.plot(df["k"], df["sjf_avg_jct"],  marker=MARKERS["sjf"],  color=SJF_COLOR,
        label="SJF-BSBF", linestyle="--")
ax.plot(df["k"], df["srpt_avg_jct"], marker=MARKERS["srpt"], color=SRPT_COLOR,
        label="SRPT (oracle)", linestyle=":")
ax.plot(df["k"], df["rl_avg_jct"],   marker=MARKERS["rl"],   color=RL_COLOR,
        label="RL-PPO (ours)", linestyle="-")
ax.set_xscale("log")
ax.set_xlabel("Arrival compression factor $k$")
ax.set_ylabel("Mean JCT (s)")
ax.set_title("(a) Mean JCT vs Load")
ax.legend(loc="upper right", fontsize=9)
ax.grid(True, alpha=0.3, which="both")
ax.set_xlim(0.035, 1.1)

ax = axes[1]
ax.axhline(0,  color="black", linewidth=0.8)
ax.axhline(15, color="red",   linewidth=1.2, linestyle="--", label="15% target")
ax.fill_between(df["k"], df["rl_gain_pct"], 0,
                where=(df["rl_gain_pct"] > 0), alpha=0.12, color=RL_COLOR)
ax.plot(df["k"], df["rl_gain_pct"],   marker=MARKERS["rl"],   color=RL_COLOR,
        label="RL-PPO gain", linestyle="-")
ax.plot(df["k"], df["srpt_gain_pct"], marker=MARKERS["srpt"], color=SRPT_COLOR,
        label="SRPT gain", linestyle=":", alpha=0.8)
ax.set_xscale("log")
ax.set_xlabel("Arrival compression factor $k$")
ax.set_ylabel("JCT improvement vs SJF-BSBF (%)")
ax.set_title("(b) RL Gain vs Load")
ax.legend(loc="upper right", fontsize=9)
ax.grid(True, alpha=0.3, which="both")
ax.set_xlim(0.035, 1.1)
ax.set_ylim(-2, 34)

plt.tight_layout()
plt.savefig(OUT / "fig_philly_combined.pdf")
plt.savefig(OUT / "fig_philly_combined.png")
# Also write to root for tex inclusion
plt.savefig("results/philly_final_plot.png")
plt.close()
print("Saved fig_philly_combined (also updated results/philly_final_plot.png)")


# ──────────────────────────────────────────────────────────────────────────────
# Plot 4: Bar chart at key operating points
# ──────────────────────────────────────────────────────────────────────────────
bar_ks = [0.04, 0.0625, 0.08, 0.10, 0.125, 0.15, 0.20]
bar_df = df[df["k"].isin(bar_ks)].copy()

x = np.arange(len(bar_df))
w = 0.26

fig, ax = plt.subplots(figsize=(9, 4.5))
b1 = ax.bar(x - w,   bar_df["sjf_avg_jct"],  w, label="SJF-BSBF",      color=SJF_COLOR, alpha=0.85)
b2 = ax.bar(x,       bar_df["srpt_avg_jct"], w, label="SRPT (oracle)",  color=SRPT_COLOR, alpha=0.85)
b3 = ax.bar(x + w,   bar_df["rl_avg_jct"],   w, label="RL-PPO (ours)",  color=RL_COLOR, alpha=0.85)

# Gain labels on RL bars
for i, (_, row) in enumerate(bar_df.iterrows()):
    gain = row["rl_gain_pct"]
    ax.text(i + w, row["rl_avg_jct"] + 12,
            f"+{gain:.0f}%", ha="center", va="bottom", fontsize=8, color=RL_COLOR, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels([f"k={kv}" for kv in bar_df["k"]], rotation=15, ha="right")
ax.set_ylabel("Mean JCT (s)")
ax.set_title("Scheduler Comparison at Key Load Factors\n(Philly trace, 32 GPUs, 100 jobs)")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
ax.set_ylim(0, 1550)

plt.tight_layout()
plt.savefig(OUT / "fig_bar_comparison.pdf")
plt.savefig(OUT / "fig_bar_comparison.png")
plt.close()
print("Saved fig_bar_comparison")


# ──────────────────────────────────────────────────────────────────────────────
# Plot 5: P90 JCT tail latency comparison
# ──────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

ax = axes[0]
ax.plot(df["k"], df["sjf_p90_jct"],  marker=MARKERS["sjf"],  color=SJF_COLOR,
        label="SJF-BSBF", linestyle="--")
ax.plot(df["k"], df["srpt_p90_jct"], marker=MARKERS["srpt"], color=SRPT_COLOR,
        label="SRPT (oracle)", linestyle=":")
ax.plot(df["k"], df["rl_p90_jct"],   marker=MARKERS["rl"],   color=RL_COLOR,
        label="RL-PPO (ours)", linestyle="-")
ax.set_xscale("log")
ax.set_xlabel("Arrival compression factor $k$")
ax.set_ylabel("P90 JCT (s)")
ax.set_title("(a) P90 JCT vs Load (Tail Latency)")
ax.legend(loc="upper right", fontsize=9)
ax.grid(True, alpha=0.3, which="both")
ax.set_xlim(0.035, 1.1)

# P90 improvement
ax = axes[1]
rl_p90_gain   = (1 - df["rl_p90_jct"]   / df["sjf_p90_jct"]) * 100
srpt_p90_gain = (1 - df["srpt_p90_jct"] / df["sjf_p90_jct"]) * 100
ax.axhline(0, color="black", linewidth=0.8)
ax.plot(df["k"], rl_p90_gain,   marker=MARKERS["rl"],   color=RL_COLOR,
        label="RL-PPO gain", linestyle="-")
ax.plot(df["k"], srpt_p90_gain, marker=MARKERS["srpt"], color=SRPT_COLOR,
        label="SRPT gain", linestyle=":", alpha=0.8)
ax.set_xscale("log")
ax.set_xlabel("Arrival compression factor $k$")
ax.set_ylabel("P90 JCT improvement vs SJF-BSBF (%)")
ax.set_title("(b) Tail-Latency Gain vs Load")
ax.legend(loc="upper right", fontsize=9)
ax.grid(True, alpha=0.3, which="both")
ax.set_xlim(0.035, 1.1)

plt.tight_layout()
plt.savefig(OUT / "fig_p90_comparison.pdf")
plt.savefig(OUT / "fig_p90_comparison.png")
plt.close()
print("Saved fig_p90_comparison")


# ──────────────────────────────────────────────────────────────────────────────
# Plot 6: Training convergence (from run5 + run6 logs)
# ──────────────────────────────────────────────────────────────────────────────
import re

def parse_train_log(path):
    eps, jcts, gains, ents = [], [], [], []
    with open(path) as f:
        for line in f:
            m = re.search(r"\[PPO ep\s+(\d+)/\d+\].*k=0\.08: (\d+)s \(([+-][\d.]+)%\).*ent=([\d.]+)", line)
            if m:
                eps.append(int(m.group(1)))
                jcts.append(float(m.group(2)))
                gains.append(float(m.group(3)))
                ents.append(float(m.group(4)))
    return eps, jcts, gains, ents

eps5, jcts5, gains5, ents5 = parse_train_log("results/train_run5_backup.log")
eps6, jcts6, gains6, ents6 = parse_train_log("results/train_philly_run6.log") if Path("results/train_philly_run6.log").exists() else ([], [], [], [])

if eps5 or eps6:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    # Warm-start reference line
    ax.axhline(1084.8, color=SJF_COLOR, linestyle="--", linewidth=1.2, label="SJF-BSBF (1085 s)")
    ax.axhline(828.8,  color=SRPT_COLOR, linestyle=":",  linewidth=1.2, label="SRPT oracle (829 s)")

    if eps5:
        ax.plot(eps5, jcts5, marker=MARKERS["rl"], color=RL_COLOR, label="RL-PPO eval JCT (run 5)", linewidth=2)
    if eps6:
        ax.plot(eps6, jcts6, marker=MARKERS["rl"], color="darkorange", label="RL-PPO eval JCT (run 6, fine-tune)", linewidth=2)

    ax.set_xlabel("PPO episode")
    ax.set_ylabel("Mean JCT at k=0.08 (s)")
    ax.set_title("(a) Training Convergence — Mean JCT at k=0.08")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    if eps5:
        ax.plot(eps5, gains5, marker=MARKERS["rl"], color=RL_COLOR, label="Run 5", linewidth=2)
    if eps6:
        ax.plot(eps6, gains6, marker=MARKERS["rl"], color="darkorange", label="Run 6 (fine-tune)", linewidth=2)
    ax.axhline(15, color="red", linestyle="--", linewidth=1.2, label="15% target")
    ax.axhline(0,  color="black", linewidth=0.8)
    ax.set_xlabel("PPO episode")
    ax.set_ylabel("RL gain vs SJF-BSBF at k=0.08 (%)")
    ax.set_title("(b) Training Convergence — Gain over SJF-BSBF")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT / "fig_training_convergence.pdf")
    plt.savefig(OUT / "fig_training_convergence.png")
    plt.close()
    print("Saved fig_training_convergence")
else:
    print("No training log data available for convergence plot")


# ──────────────────────────────────────────────────────────────────────────────
# Plot 7: Makespan comparison
# ──────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(df["k"], df["sjf_makespan"] / 3600,  marker=MARKERS["sjf"],  color=SJF_COLOR,
        label="SJF-BSBF", linestyle="--")
ax.plot(df["k"], df["srpt_makespan"] / 3600, marker=MARKERS["srpt"], color=SRPT_COLOR,
        label="SRPT (oracle)", linestyle=":")
ax.plot(df["k"], df["rl_makespan"] / 3600,   marker=MARKERS["rl"],   color=RL_COLOR,
        label="RL-PPO (ours)", linestyle="-")
ax.set_xscale("log")
ax.set_xlabel("Arrival compression factor $k$")
ax.set_ylabel("Makespan (hours)")
ax.set_title("Makespan vs Load\n(Philly trace, 32 GPUs)")
ax.legend()
ax.grid(True, alpha=0.3, which="both")
ax.set_xlim(0.035, 1.1)

plt.tight_layout()
plt.savefig(OUT / "fig_makespan_vs_k.pdf")
plt.savefig(OUT / "fig_makespan_vs_k.png")
plt.close()
print("Saved fig_makespan_vs_k")


# ──────────────────────────────────────────────────────────────────────────────
# Plot 8: Heat map of RL gain across (k, metric)
# ──────────────────────────────────────────────────────────────────────────────
metrics = {
    "Avg JCT": df["rl_gain_pct"].values,
    "P90 JCT": ((1 - df["rl_p90_jct"] / df["sjf_p90_jct"]) * 100).values,
    "Makespan": ((1 - df["rl_makespan"] / df["sjf_makespan"]) * 100).values,
}
heat_data = np.array(list(metrics.values()))
k_labels = [f"k={kv}" for kv in df["k"]]

fig, ax = plt.subplots(figsize=(10, 2.5))
im = ax.imshow(heat_data, cmap="RdYlGn", aspect="auto",
               vmin=-5, vmax=25)
ax.set_xticks(range(len(k_labels)))
ax.set_xticklabels(k_labels, rotation=30, ha="right", fontsize=9)
ax.set_yticks(range(len(metrics)))
ax.set_yticklabels(list(metrics.keys()))
ax.set_title("RL-PPO Improvement over SJF-BSBF (%) — Philly trace, 32 GPUs")

# Annotate cells
for i in range(len(metrics)):
    for j in range(len(k_labels)):
        val = heat_data[i, j]
        ax.text(j, i, f"{val:.0f}%", ha="center", va="center",
                fontsize=8, color="black" if abs(val) < 15 else "white")

plt.colorbar(im, ax=ax, fraction=0.015, pad=0.01, label="% improvement")
plt.tight_layout()
plt.savefig(OUT / "fig_gain_heatmap.pdf")
plt.savefig(OUT / "fig_gain_heatmap.png")
plt.close()
print("Saved fig_gain_heatmap")

print(f"\nAll plots saved to {OUT}/")
print("Files generated:")
for f in sorted(OUT.glob("*.png")):
    print(f"  {f}")
