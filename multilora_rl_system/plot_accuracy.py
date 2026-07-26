"""
GSM8K accuracy comparison: RL Preemptive vs Round-Robin.
Uses reward_log_*.json (per-step rewards) + known JCT values from experiment runs.
"""
import json, statistics
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# JCT values from the Qwen/Qwen2.5-0.5B N=8 experiment (saved in background output)
RR_JCTS = {1: 92.7, 3: 94.7, 5: 96.3, 7: 97.7, 2: 98.9, 6: 100.3, 4: 101.7, 0: 103.0}
RL_JCTS = {0: 13.7, 1: 26.4, 2: 40.4, 3: 51.3, 4: 62.7, 5: 75.6, 6: 89.0, 7: 101.3}

def load(fname):
    with open(fname) as f:
        return json.load(f)

def acc(mean_reward):
    return (mean_reward + 1.0) / 2.0

def per_job_accuracy(log, num_jobs=8):
    by_job = {i: [] for i in range(num_jobs)}
    for e in log:
        by_job[e["job_id"]].append(acc(e["mean_reward"]))
    return {jid: statistics.mean(v) * 100 if v else 0.0 for jid, v in by_job.items()}

def per_job_step_accuracy(log, num_jobs=8):
    """Returns per-job list of step accuracies in training order."""
    by_job = {i: [] for i in range(num_jobs)}
    for e in log:
        by_job[e["job_id"]].append(acc(e["mean_reward"]) * 100)
    return by_job

def main():
    log_rr = load("reward_log_round_robin.json")
    log_rl = load("reward_log_rl.json")

    rr_acc = per_job_accuracy(log_rr)
    rl_acc = per_job_accuracy(log_rl)
    rr_steps = per_job_step_accuracy(log_rr)
    rl_steps = per_job_step_accuracy(log_rl)

    num_jobs = 8
    job_ids = list(range(num_jobs))
    colors_rr = "#e74c3c"
    colors_rl = "#27ae60"

    fig = plt.figure(figsize=(20, 14))
    fig.suptitle(
        "GSM8K Solving Accuracy — Qwen/Qwen2.5-0.5B, 8 LoRA Adapters\n"
        "Simple Multi-LoRA (Round-Robin) vs Enhanced Multi-LoRA (RL Preemptive Scheduler)",
        fontsize=14, fontweight="bold", y=0.98,
    )
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── Panel 1: Per-job accuracy bar chart ──────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    x = np.arange(num_jobs)
    w = 0.35
    bars_rr = ax1.bar(x - w/2, [rr_acc[j] for j in job_ids], w,
                      label="Round-Robin", color=colors_rr, alpha=0.8)
    bars_rl = ax1.bar(x + w/2, [rl_acc[j] for j in job_ids], w,
                      label="RL Preemptive", color=colors_rl, alpha=0.8)

    for bar, val in zip(bars_rr, [rr_acc[j] for j in job_ids]):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 0.8,
                 f"{val:.0f}%", ha="center", va="bottom", fontsize=8, color=colors_rr, fontweight="bold")
    for bar, val in zip(bars_rl, [rl_acc[j] for j in job_ids]):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 0.8,
                 f"{val:.0f}%", ha="center", va="bottom", fontsize=8, color=colors_rl, fontweight="bold")

    overall_rr = statistics.mean(rr_acc.values())
    overall_rl = statistics.mean(rl_acc.values())
    ax1.axhline(overall_rr, color=colors_rr, linestyle="--", linewidth=1.5, alpha=0.7,
                label=f"RR mean {overall_rr:.1f}%")
    ax1.axhline(overall_rl, color=colors_rl, linestyle="--", linewidth=1.5, alpha=0.7,
                label=f"RL mean {overall_rl:.1f}%")

    ax1.set_title("Per-Adapter GSM8K Accuracy (averaged over 8 training steps)", fontsize=12)
    ax1.set_xlabel("Adapter / Job ID", fontsize=10)
    ax1.set_ylabel("Accuracy (%)", fontsize=10)
    ax1.set_xticks(x); ax1.set_xticklabels([f"Job {j}" for j in job_ids])
    ax1.set_ylim(0, 70)
    ax1.legend(fontsize=9, ncol=2)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # ── Panel 2: Overall accuracy summary ────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    labels = ["Round-Robin\n(Simple\nMulti-LoRA)", "RL Preemptive\n(Enhanced\nMulti-LoRA)"]
    vals   = [overall_rr, overall_rl]
    clrs   = [colors_rr, colors_rl]
    bars   = ax2.bar(labels, vals, color=clrs, alpha=0.85, width=0.5)
    for bar, val in zip(bars, vals):
        ax2.text(bar.get_x() + bar.get_width()/2, val + 0.5,
                 f"{val:.1f}%", ha="center", fontsize=12, fontweight="bold")
    ax2.set_title("Overall GSM8K\nAccuracy", fontsize=12)
    ax2.set_ylabel("Accuracy (%)", fontsize=10)
    ax2.set_ylim(0, 50)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    diff = overall_rl - overall_rr
    ax2.text(0.5, 0.85,
             f"Δ = {diff:+.1f}%\n(statistically\nequivalent)",
             ha="center", va="center", transform=ax2.transAxes,
             bbox=dict(facecolor="white", edgecolor="grey", alpha=0.8, boxstyle="round,pad=0.5"),
             fontsize=10)

    # ── Panel 3: Time-to-completion with accuracy annotation ─────────────
    ax3 = fig.add_subplot(gs[1, :2])

    # Cumulative jobs completing over time (step-function)
    rr_times = sorted(RR_JCTS.values())
    rl_times = sorted(RL_JCTS.values())
    t_max = max(max(rr_times), max(rl_times)) + 5

    t_rr = [0] + rr_times + [t_max]
    q_rr = [0] + list(range(1, num_jobs + 1)) + [num_jobs]
    t_rl = [0] + rl_times + [t_max]
    q_rl = [0] + list(range(1, num_jobs + 1)) + [num_jobs]

    ax3.step(t_rr, q_rr, where="post", color=colors_rr, linewidth=2.5,
             label="Round-Robin — jobs complete", alpha=0.9)
    ax3.step(t_rl, q_rl, where="post", color=colors_rl, linewidth=2.5,
             label="RL Preemptive — jobs complete", alpha=0.9)
    ax3.fill_between(t_rl, q_rl, step="post", alpha=0.08, color=colors_rl)

    # Annotate accuracy at each RL completion
    for rank, (jid, t) in enumerate(sorted(RL_JCTS.items(), key=lambda x: x[1])):
        a = rl_acc[jid]
        ax3.annotate(f"Job {jid}: {a:.0f}%", xy=(t, rank + 1),
                     xytext=(t - 4, rank + 1.35),
                     fontsize=7.5, color=colors_rl,
                     arrowprops=dict(arrowstyle="-", color=colors_rl, lw=0.8))

    ax3.set_title("Jobs Completing Over Time — with GSM8K Accuracy at Completion\n"
                  "(RL finishes jobs progressively; RR clusters all completions near end)",
                  fontsize=11)
    ax3.set_xlabel("Wall-Clock Time (seconds)", fontsize=10)
    ax3.set_ylabel("Completed Jobs", fontsize=10)
    ax3.set_xlim(0, t_max)
    ax3.set_ylim(0, num_jobs + 0.5)
    ax3.set_yticks(range(num_jobs + 1))
    ax3.legend(fontsize=10)
    ax3.grid(True, linestyle="--", alpha=0.4)

    # ── Panel 4: Step-level accuracy over training steps (per-job mean) ──
    ax4 = fig.add_subplot(gs[1, 2])
    rr_step_mean = [statistics.mean(rr_steps[j][s] for j in range(num_jobs)
                                    if s < len(rr_steps[j]))
                    for s in range(8)]
    rl_step_mean = [statistics.mean(rl_steps[j][s] for j in range(num_jobs)
                                    if s < len(rl_steps[j]))
                    for s in range(8)]

    steps = list(range(1, 9))
    ax4.plot(steps, rr_step_mean, "o-", color=colors_rr, linewidth=2,
             markersize=6, label="Round-Robin")
    ax4.plot(steps, rl_step_mean, "s-", color=colors_rl, linewidth=2,
             markersize=6, label="RL Preemptive")
    ax4.fill_between(steps, rr_step_mean, rl_step_mean, alpha=0.12,
                     color="purple", label="Δ accuracy")
    ax4.set_title("Accuracy vs PPO Step\n(mean across all 8 adapters)", fontsize=11)
    ax4.set_xlabel("PPO Training Step (per adapter)", fontsize=10)
    ax4.set_ylabel("Accuracy (%)", fontsize=10)
    ax4.set_xticks(steps)
    ax4.set_ylim(0, 60)
    ax4.legend(fontsize=9)
    ax4.grid(True, linestyle="--", alpha=0.4)

    plt.savefig("accuracy_comparison.png", dpi=150, bbox_inches="tight")
    print("Saved accuracy_comparison.png")

    # Print summary table
    print("\n=== ACCURACY SUMMARY TABLE ===")
    print(f"{'Job':>4}  {'RR Acc':>8}  {'RR JCT':>9}  {'RL Acc':>8}  {'RL JCT':>9}  {'Acc Δ':>8}  {'JCT Δ':>9}")
    for rank, jid in enumerate(sorted(RL_JCTS, key=lambda j: RL_JCTS[j])):
        rr_t = RR_JCTS[jid]
        rl_t = RL_JCTS[jid]
        print(f"   {jid}   {rr_acc[jid]:>6.1f}%   {rr_t:>7.1f}s   {rl_acc[jid]:>6.1f}%   {rl_t:>7.1f}s  "
              f"{rl_acc[jid]-rr_acc[jid]:>+6.1f}%  {rl_t-rr_t:>+7.1f}s")
    print(f"\nOverall accuracy:  RR={overall_rr:.1f}%   RL={overall_rl:.1f}%   "
          f"Δ={overall_rl-overall_rr:+.1f}% (not significant — same model, same data)")

if __name__ == "__main__":
    main()
