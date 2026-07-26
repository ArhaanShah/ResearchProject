"""
Generate the extra blog figures from the real multi-seed pitch benchmark.

Reads multilora_rl_system/pitch_results.json and writes, into this folder:
  delivery_over_time.png  — mean wall-clock to the k-th experiment completion
                            (the "users get results sooner" curve), all 4 schedulers
  per_seed_robustness.png — mean experiment time per seed, showing every seed
                            improves under SRPT (tight CIs / reproducibility)

Run:  ../.venv/bin/python gen_blog_figs.py
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = json.loads((HERE.parent / "multilora_rl_system" / "pitch_results.json").read_text())

ORDER = ["round_robin", "fifo", "sjf", "srpt"]
LABEL = {"round_robin": "RoundRobin (baseline)", "fifo": "FIFO",
         "sjf": "SJF (non-preempt)", "srpt": "SRPT (preemptive, ours)"}
COLOR = {"round_robin": "#e74c3c", "fifo": "#e67e22",
         "sjf": "#f1c40f", "srpt": "#2ecc71"}


def ci95(xs):
    xs = np.asarray(xs, float)
    return 1.96 * np.std(xs, ddof=1) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0


# ---- collect per-seed sorted completion times per scheduler ----------------
raw = RES["_raw"]
seeds = sorted({r["seed"] for r in raw})
sorted_jcts = {s: [] for s in ORDER}          # list (per seed) of sorted 8 jcts
mean_jct = {s: [] for s in ORDER}              # per-seed mean experiment time
for s in ORDER:
    for seed in seeds:
        rec = next(r for r in raw if r["scheduler"] == s and r["seed"] == seed)
        sorted_jcts[s].append(sorted(rec["jcts"]))
        mean_jct[s].append(rec["mean_jct"])

# ============================================================================
# Figure A: experiments delivered over wall-clock (mean k-th completion ± CI)
# ============================================================================
fig, ax = plt.subplots(figsize=(9.5, 5.2))
n_jobs = 8
for s in ORDER:
    arr = np.asarray(sorted_jcts[s])           # (n_seeds, 8)
    kth_mean = arr.mean(axis=0)                 # mean time to k-th completion
    kth_ci = np.array([ci95(arr[:, k]) for k in range(n_jobs)])
    # step function: x = completion time, y = count delivered (1..8)
    xs = np.concatenate([[0], kth_mean])
    ys = np.arange(0, n_jobs + 1)
    ax.step(xs, ys, where="post", color=COLOR[s], lw=2.4, label=LABEL[s])
    ax.errorbar(kth_mean, np.arange(1, n_jobs + 1), xerr=kth_ci, fmt="o",
                color=COLOR[s], ms=4, capsize=3, lw=1, alpha=0.9)

ax.set_xlabel("wall-clock seconds")
ax.set_ylabel("experiments delivered (cumulative)")
ax.set_title("How fast tenants get a finished adapter\n"
             "mean time to the k-th completion · real Qwen2.5-0.5B · 5 seeds, 95% CI")
ax.set_yticks(range(0, n_jobs + 1))
ax.set_ylim(0, n_jobs + 0.3)
ax.set_xlim(0, 105)
ax.grid(alpha=0.3)
ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
# annotate the headline gap at 4 deliveries
ax.axhline(4, color="#999", ls=":", lw=1)
ax.annotate("SRPT delivers 4 experiments\nby ~24s; RoundRobin needs ~52s",
            xy=(24, 4), xytext=(30, 2.3), fontsize=8.5, color="#333",
            arrowprops=dict(arrowstyle="->", color="#555", lw=1))
fig.tight_layout()
fig.savefig(HERE / "delivery_over_time.png", dpi=145)
plt.close(fig)

# ============================================================================
# Figure B: per-seed mean experiment time (robustness / reproducibility)
# ============================================================================
fig, ax = plt.subplots(figsize=(9.5, 5.0))
x = np.arange(len(seeds))
w = 0.2
for k, s in enumerate(ORDER):
    vals = mean_jct[s]
    ax.bar(x + (k - 1.5) * w, vals, w, color=COLOR[s], label=LABEL[s],
           edgecolor="white", linewidth=0.5)
# mean lines per scheduler
for s in ORDER:
    m = float(np.mean(mean_jct[s]))
    ax.axhline(m, color=COLOR[s], ls="--", lw=1, alpha=0.5)
ax.set_xticks(x)
ax.set_xticklabels([f"seed {sd}" for sd in seeds])
ax.set_ylabel("mean experiment time (s, lower is better)")
ax.set_title("Reproducible across seeds — every seed improves under SRPT\n"
             "dashed line = scheduler mean across all 5 seeds")
ax.legend(fontsize=8.5, ncol=2, loc="upper center")
ax.set_ylim(0, 88)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "per_seed_robustness.png", dpi=145)
plt.close(fig)

# ---- print the numbers used, so the blog tables match exactly --------------
print("seed   RR     FIFO   SJF    SRPT   SRPT_vs_RR")
rr = np.asarray(mean_jct["round_robin"]); sr = np.asarray(mean_jct["srpt"])
for i, sd in enumerate(seeds):
    imp = 100 * (rr[i] - sr[i]) / rr[i]
    print(f"{sd}  {mean_jct['round_robin'][i]:5.1f}  {mean_jct['fifo'][i]:5.1f}  "
          f"{mean_jct['sjf'][i]:5.1f}  {mean_jct['srpt'][i]:5.1f}   -{imp:.1f}%")
paired = 100 * (rr - sr) / rr
print(f"mean   {rr.mean():5.1f}  {np.mean(mean_jct['fifo']):5.1f}  "
      f"{np.mean(mean_jct['sjf']):5.1f}  {sr.mean():5.1f}   "
      f"-{paired.mean():.1f}% (±{ci95(paired):.1f})")

# per-tenant table for representative seed 1000
print("\nPer-tenant JCT, seed 1000 (T0-3 long, T4-7 short):")
rr0 = next(r for r in raw if r["scheduler"] == "round_robin" and r["seed"] == 1000)["jcts"]
sr0 = next(r for r in raw if r["scheduler"] == "srpt" and r["seed"] == 1000)["jcts"]
for t in range(8):
    typ = "long " if t < 4 else "short"
    d = 100 * (rr0[t] - sr0[t]) / rr0[t]
    print(f"  T{t} {typ}  RR={rr0[t]:5.1f}  SRPT={sr0[t]:5.1f}  {-d:+.0f}%")
print("\nFigures written:", HERE / "delivery_over_time.png", HERE / "per_seed_robustness.png")
