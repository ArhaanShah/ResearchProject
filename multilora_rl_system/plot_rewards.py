"""
Plot per-job and aggregate reward curves for RL vs Round-Robin.
Reads reward_log_round_robin.json and reward_log_rl.json.
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def load(fname):
    if not os.path.exists(fname):
        return []
    with open(fname) as f:
        return json.load(f)


def smooth(vals, w=3):
    if len(vals) < w:
        return vals
    return np.convolve(vals, np.ones(w) / w, mode="valid").tolist()


def per_job_rewards(log, num_jobs=8):
    """Returns {job_id: [mean_reward per step in order]}."""
    by_job = {i: [] for i in range(num_jobs)}
    for entry in log:
        by_job[entry["job_id"]].append(entry["mean_reward"])
    return by_job


def cumulative_rewards(log):
    """Running mean reward over all steps."""
    vals = [e["mean_reward"] for e in log]
    if not vals:
        return [], []
    steps = list(range(len(vals)))
    running = np.cumsum(vals) / np.arange(1, len(vals) + 1)
    return steps, running.tolist()


def main():
    log_rr = load("reward_log_round_robin.json")
    log_rl = load("reward_log_rl.json")

    if not log_rr or not log_rl:
        print("ERROR: reward log files not found. Run run_reward_experiment.py first.")
        return

    num_jobs = 8
    job_colors = plt.cm.tab10(np.linspace(0, 0.9, num_jobs))

    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(
        "GSM8K Reward Curves — Qwen/Qwen2.5-0.5B, 8 LoRA Adapters, RTX 3050\n"
        "Simple Multi-LoRA (Round-Robin) vs Enhanced Multi-LoRA (RL Preemptive Scheduler)",
        fontsize=14, fontweight="bold", y=0.98,
    )

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.32)

    # ── Panel 1: per-job rewards, Round-Robin ──────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    rr_jobs = per_job_rewards(log_rr, num_jobs)
    for jid, vals in rr_jobs.items():
        if vals:
            ax1.plot(smooth(vals), color=job_colors[jid], linewidth=1.6,
                     label=f"Job {jid}", alpha=0.85)
    ax1.axhline(0, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)
    ax1.set_title("Round-Robin — Per-Job Reward", fontsize=12)
    ax1.set_xlabel("PPO Steps (per job)", fontsize=10)
    ax1.set_ylabel("Mean Reward (+1 correct / −1 wrong)", fontsize=10)
    ax1.set_ylim(-1.2, 1.2)
    ax1.legend(fontsize=7, ncol=2, loc="lower right")
    ax1.grid(True, linestyle="--", alpha=0.4)

    # ── Panel 2: per-job rewards, RL ──────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    rl_jobs = per_job_rewards(log_rl, num_jobs)
    for jid, vals in rl_jobs.items():
        if vals:
            ax2.plot(smooth(vals), color=job_colors[jid], linewidth=1.6,
                     label=f"Job {jid}", alpha=0.85)
    ax2.axhline(0, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)
    ax2.set_title("RL Preemptive — Per-Job Reward", fontsize=12)
    ax2.set_xlabel("PPO Steps (per job)", fontsize=10)
    ax2.set_ylabel("Mean Reward (+1 correct / −1 wrong)", fontsize=10)
    ax2.set_ylim(-1.2, 1.2)
    ax2.legend(fontsize=7, ncol=2, loc="lower right")
    ax2.grid(True, linestyle="--", alpha=0.4)

    # ── Panel 3: running mean reward over global steps ─────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    steps_rr, run_rr = cumulative_rewards(log_rr)
    steps_rl, run_rl = cumulative_rewards(log_rl)
    ax3.plot(steps_rr, run_rr, color="red",   linewidth=2.2, label="Round-Robin")
    ax3.plot(steps_rl, run_rl, color="green", linewidth=2.2, label="RL Preemptive")
    ax3.axhline(0, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)
    ax3.set_title("Running Average Reward (All Jobs)", fontsize=12)
    ax3.set_xlabel("Global PPO Step", fontsize=10)
    ax3.set_ylabel("Cumulative Mean Reward", fontsize=10)
    ax3.legend(fontsize=10)
    ax3.grid(True, linestyle="--", alpha=0.4)

    # ── Panel 4: step-by-step reward distribution (box plot) ──────────────
    ax4 = fig.add_subplot(gs[1, 1])
    rr_vals_all = [e["mean_reward"] for e in log_rr]
    rl_vals_all = [e["mean_reward"] for e in log_rl]

    bp = ax4.boxplot(
        [rr_vals_all, rl_vals_all],
        labels=["Round-Robin\n(Simple Multi-LoRA)", "RL Preemptive\n(Enhanced Multi-LoRA)"],
        patch_artist=True,
        widths=0.5,
        medianprops=dict(color="black", linewidth=2),
    )
    bp["boxes"][0].set_facecolor("#ff9999")
    bp["boxes"][1].set_facecolor("#99dd99")

    # Overlay individual points with jitter
    for i, vals in enumerate([rr_vals_all, rl_vals_all], 1):
        jitter = np.random.uniform(-0.12, 0.12, len(vals))
        ax4.scatter(np.full(len(vals), i) + jitter, vals,
                    alpha=0.35, s=14, color=["red", "green"][i - 1], zorder=3)

    means = [np.mean(rr_vals_all), np.mean(rl_vals_all)]
    for i, m in enumerate(means, 1):
        ax4.text(i, m + 0.06, f"μ={m:.3f}", ha="center", fontsize=10, fontweight="bold")

    ax4.axhline(0, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)
    ax4.set_title("Reward Distribution Across All Steps", fontsize=12)
    ax4.set_ylabel("Mean Reward per PPO Step", fontsize=10)
    ax4.set_ylim(-1.4, 1.4)
    ax4.grid(axis="y", linestyle="--", alpha=0.4)

    plt.savefig("reward_comparison.png", dpi=150, bbox_inches="tight")
    print("Saved reward_comparison.png")

    # Summary stats
    print("\n=== REWARD SUMMARY ===")
    print(f"Round-Robin  mean={np.mean(rr_vals_all):.4f}  std={np.std(rr_vals_all):.4f}  n={len(rr_vals_all)}")
    print(f"RL Preemptive mean={np.mean(rl_vals_all):.4f}  std={np.std(rl_vals_all):.4f}  n={len(rl_vals_all)}")


if __name__ == "__main__":
    main()
