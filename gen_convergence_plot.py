"""Generate training convergence plot from all run logs."""
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 9,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})


def parse_log(path, label):
    """Parse PPO eval lines and per-episode entropy."""
    eval_eps, eval_jcts, eval_gains = [], [], []
    ep_eps, ep_ents = [], []

    with open(path) as f:
        for line in f:
            # Eval lines (every EVAL_INTERVAL episodes)
            m = re.search(
                r"\[PPO ep\s+(\d+)/\d+\].*k=0\.08: (\d+)s \(([+-][\d.]+)%\).*ent=([\d.]+)",
                line,
            )
            if m:
                eval_eps.append(int(m.group(1)))
                eval_jcts.append(float(m.group(2)))
                eval_gains.append(float(m.group(3)))
                ep_eps.append(int(m.group(1)))
                ep_ents.append(float(m.group(4)))
                continue

            # Non-eval episode lines (entropy but no k=0.08 result)
            m2 = re.search(
                r"\[PPO ep\s+(\d+)/\d+\] k=[\d.]+.*ent=([\d.]+)", line
            )
            if m2:
                ep_eps.append(int(m2.group(1)))
                ep_ents.append(float(m2.group(2)))

    return {
        "label": label,
        "eval_eps": eval_eps,
        "eval_jcts": eval_jcts,
        "eval_gains": eval_gains,
        "ep_eps": ep_eps,
        "ep_ents": ep_ents,
    }


runs = [
    ("results/train_run5_backup.log",   "Run 5 (ε=0.25, ent_c=0.005)"),
    ("results/train_philly_run8.log",   "Run 8 (ε=0.10, temp fix)"),
]

data = []
for path, label in runs:
    if Path(path).exists():
        d = parse_log(path, label)
        if d["eval_eps"]:
            data.append(d)

if not data:
    print("No data yet — rerun after training produces eval lines.")
    exit(0)

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# ── Left: eval JCT at k=0.08 ──
ax = axes[0]
ax.axhline(1084.8, color="gray",  linestyle="--", linewidth=1.2, label="SJF-BSBF (1085s)")
ax.axhline(828.8,  color="green", linestyle=":",  linewidth=1.2, label="SRPT oracle (829s)")
ax.axhline(922,    color="red",   linestyle="--", linewidth=1.0, label="15% target (922s)", alpha=0.7)

for i, d in enumerate(data):
    if d["eval_eps"]:
        ax.plot(d["eval_eps"], d["eval_jcts"],
                marker="o", color=COLORS[i], label=d["label"], linewidth=2)

ax.set_xlabel("PPO episode")
ax.set_ylabel("Mean JCT at k=0.08 (s)")
ax.set_title("(a) Eval JCT vs Episode")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
ax.set_ylim(750, 1130)

# ── Right: entropy ──
ax = axes[1]
for i, d in enumerate(data):
    if d["ep_ents"]:
        ax.plot(d["ep_eps"], d["ep_ents"],
                marker=".", color=COLORS[i], label=d["label"], linewidth=1.5, alpha=0.8)

ax.axhline(0, color="black", linewidth=0.6)
ax.set_xlabel("PPO episode")
ax.set_ylabel("Policy entropy (nats)")
ax.set_title("(b) Training Entropy vs Episode")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

plt.tight_layout()
out = Path("results/paper_plots/fig_training_convergence.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.savefig(str(out).replace(".png", ".pdf"), bbox_inches="tight")
plt.close()
print(f"Saved {out}")
