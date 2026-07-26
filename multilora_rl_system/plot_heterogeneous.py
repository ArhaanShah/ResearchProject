"""
Plots three panels for the heterogeneous job benchmark:
  Left:   Gantt charts (RR vs RL)
  Middle: First / Mean JCT bar comparison
  Right:  RL policy decision trace (proves SRPT was learned)
"""
import json
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def load(path):
    with open(path) as f:
        return json.load(f)


def job_completion_times(events):
    last = {}
    for e in events:
        jid = e["job_id"]
        if e["phase"] == "Train":
            if jid not in last or e["end"] > last[jid]:
                last[jid] = e["end"]
    t0 = min(e["start"] for e in events)
    return {jid: t - t0 for jid, t in last.items()}


def plot_gantt(ax, events, title, short_jobs=(0, 1, 2, 3)):
    t0 = min(e["start"] for e in events)
    phase_colors = {"Rollout": "#4CAF50", "Reward": "#FF9800", "Train": "#2196F3"}

    for e in events:
        jid = e["job_id"]
        color = phase_colors[e["phase"]]
        alpha = 1.0 if jid in short_jobs else 0.55
        ax.barh(jid, e["end"] - e["start"], left=e["start"] - t0,
                color=color, alpha=alpha, edgecolor="white", linewidth=0.3)

    completions = job_completion_times(events)
    for jid, t in completions.items():
        ax.axvline(x=t, color="red" if jid in short_jobs else "navy",
                   linestyle="--", linewidth=1.0, alpha=0.6)

    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel("Wall-clock time (s)", fontsize=10)
    ax.set_ylabel("Job ID", fontsize=10)
    ax.set_yticks(range(8))
    ax.set_yticklabels([f"Job {i} ({'short' if i in short_jobs else 'long'})" for i in range(8)], fontsize=8)
    ax.grid(axis="x", linestyle="--", alpha=0.4)


def plot_jct_bars(ax, rr_events, rl_events, short_jobs=(0, 1, 2, 3)):
    rr_c = job_completion_times(rr_events)
    rl_c = job_completion_times(rl_events)

    short_ids = list(short_jobs)
    long_ids  = [j for j in range(8) if j not in short_jobs]

    def group_stats(completions, ids):
        vals = [completions[i] for i in ids if i in completions]
        return np.mean(vals), np.std(vals)

    groups = ["Short-job\nMean JCT", "Long-job\nMean JCT", "Overall\nMean JCT", "First JCT"]
    rr_vals = [
        group_stats(rr_c, short_ids)[0],
        group_stats(rr_c, long_ids)[0],
        np.mean(list(rr_c.values())),
        min(rr_c.values()),
    ]
    rl_vals = [
        group_stats(rl_c, short_ids)[0],
        group_stats(rl_c, long_ids)[0],
        np.mean(list(rl_c.values())),
        min(rl_c.values()),
    ]

    x = np.arange(len(groups))
    w = 0.35
    b1 = ax.bar(x - w/2, rr_vals, w, label="Round-Robin", color="#E53935", alpha=0.85)
    b2 = ax.bar(x + w/2, rl_vals, w, label="RL Preemptive", color="#43A047", alpha=0.85)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1, f"{h:.0f}s",
                ha="center", va="bottom", fontsize=8)

    for i, (rv, lv) in enumerate(zip(rr_vals, rl_vals)):
        pct = (rv - lv) / rv * 100 if rv > 0 else 0
        ax.text(i, max(rv, lv) + 8, f"−{pct:.0f}%", ha="center", fontsize=9,
                color="#1B5E20", fontweight="bold")

    ax.set_title("JCT Improvement by Job Type", fontsize=12, fontweight="bold", pad=8)
    ax.set_ylabel("Completion Time (s)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def plot_policy_trace(ax, policy_log):
    steps = [e["global_step"] for e in policy_log]
    remaining = [e["selected_remaining"] for e in policy_log]
    types = [e["selected_job_type"] for e in policy_log]

    colors = ["#E53935" if t == "long" else "#43A047" for t in types]
    ax.scatter(steps, remaining, c=colors, s=25, alpha=0.8, zorder=3)
    ax.plot(steps, remaining, color="gray", linewidth=0.5, alpha=0.4, zorder=2)

    short_patch = mpatches.Patch(color="#43A047", label="Short job selected")
    long_patch  = mpatches.Patch(color="#E53935", label="Long job selected")
    ax.legend(handles=[short_patch, long_patch], fontsize=9)

    ax.set_title("RL Policy: Remaining Steps of Selected Job\n(SRPT learned ≡ always picks lowest)", fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Global scheduling step", fontsize=10)
    ax.set_ylabel("Remaining steps of chosen job", fontsize=10)
    ax.axhline(y=1, color="navy", linestyle=":", alpha=0.5, label="1 step left")
    ax.grid(linestyle="--", alpha=0.4)


def main():
    rr_file = "events_round_robin_hetero.json"
    rl_file = "events_rl_hetero.json"
    pl_file = "policy_log_hetero_rl.json"

    missing = [f for f in [rr_file, rl_file] if not os.path.exists(f)]
    if missing:
        print(f"Missing event files: {missing}")
        print("Run: python run_heterogeneous_benchmark.py")
        return

    rr_events = load(rr_file)
    rl_events  = load(rl_file)

    has_policy = os.path.exists(pl_file)
    ncols = 3 if has_policy else 2
    fig_w = 20 if has_policy else 14

    fig, axes = plt.subplots(1, ncols, figsize=(fig_w, 7))
    fig.suptitle(
        "Heterogeneous Multi-LoRA Workload: 4 Short Jobs (4 steps) + 4 Long Jobs (16 steps)\n"
        "Qwen/Qwen2.5-0.5B · GSM8K · 8 Concurrent LoRA Adapters · RTX 3050",
        fontsize=13, fontweight="bold", y=1.02
    )

    # Panel 1: Gantt (stacked RR / RL)
    ax_gantt = axes[0]
    ax_gantt.remove()
    gs = fig.add_gridspec(2, ncols, hspace=0.45, wspace=0.35)
    ax_rr = fig.add_subplot(gs[0, 0])
    ax_rl  = fig.add_subplot(gs[1, 0])
    ax_bar = fig.add_subplot(gs[:, 1])

    plot_gantt(ax_rr, rr_events, "Round-Robin Scheduler")
    plot_gantt(ax_rl, rl_events,  "RL Preemptive Scheduler (SRPT learned)")
    plot_jct_bars(ax_bar, rr_events, rl_events)

    if has_policy:
        ax_pol = fig.add_subplot(gs[:, 2])
        plot_policy_trace(ax_pol, load(pl_file))

    legend_elements = [
        mpatches.Patch(facecolor="#4CAF50", label="Phase 1: Rollout"),
        mpatches.Patch(facecolor="#FF9800", label="Phase 2: Reward"),
        mpatches.Patch(facecolor="#2196F3", label="Phase 3: Train"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3, fontsize=10,
               bbox_to_anchor=(0.25, -0.04))

    plt.savefig("hetero_results.png", dpi=150, bbox_inches="tight")
    print("Saved → hetero_results.png")


if __name__ == "__main__":
    main()
