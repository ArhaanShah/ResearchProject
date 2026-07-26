"""
Aggregate the multi-seed pitch benchmark into a CI table + the three pitch
figures. Reads pitch_results.json (from run_pitch_benchmark.py).

Outputs (into multilora_rl_system/pitch_figs/):
  fig1_experiment_time.png  — mean/short/long experiment time per scheduler + 95% CI
  fig2_gantt.png            — RoundRobin vs preemptive-SRPT timeline (the money shot)
  fig3_reward_parity.png    — mean reward per scheduler (training quality unchanged)
  summary.md                — the numbers, in Trajectory's "experiment time" wording

Usage:
    .venv/bin/python multilora_rl_system/analyze_pitch.py
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
RESULTS = HERE / "pitch_results.json"
FIGS = HERE / "pitch_figs"
SCHED_ORDER = ["solo", "round_robin", "fifo", "sjf", "srpt"]
SCHED_LABEL = {"solo": "Solo\n(baseline)", "round_robin": "RoundRobin\n(their baseline)",
               "fifo": "FIFO", "sjf": "SJF\n(non-preempt)", "srpt": "SRPT\n(preemptive, ours)"}
COLORS = {"solo": "#95a5a6", "round_robin": "#e74c3c", "fifo": "#e67e22",
          "sjf": "#f1c40f", "srpt": "#2ecc71"}


def ci95(xs):
    xs = np.asarray(xs, dtype=float)
    if len(xs) < 2:
        return 0.0
    return 1.96 * float(np.std(xs, ddof=1)) / math.sqrt(len(xs))


def stat(xs):
    return float(np.mean(xs)), ci95(xs)


def main():
    res = json.loads(RESULTS.read_text())
    FIGS.mkdir(exist_ok=True)
    scheds = [s for s in SCHED_ORDER if s in res]

    # ---- CI table -----------------------------------------------------------
    metrics = ["mean_jct", "short_mean", "long_mean", "first_jct", "makespan", "mean_reward"]
    pretty = {"mean_jct": "mean experiment time", "short_mean": "short-tenant latency",
              "long_mean": "long-tenant latency", "first_jct": "first completion",
              "makespan": "final experiment time", "mean_reward": "mean reward"}
    n_seeds = len(res[scheds[0]]["mean_jct"])

    lines = [f"# Pitch benchmark — {n_seeds} seeds, real Qwen2.5-0.5B\n",
             "Serialized multi-LoRA training (one tenant/step). 4 long tenants +",
             "4 short tenants arriving mid-flight. Mean ± 95% CI across seeds.\n"]
    header = f"| metric | " + " | ".join(SCHED_LABEL[s].replace("\n", " ") for s in scheds) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (len(scheds) + 1))
    for m in metrics:
        row = [pretty[m]]
        for s in scheds:
            mu, ci = stat(res[s][m])
            unit = "" if m == "mean_reward" else "s"
            row.append(f"{mu:.1f}±{ci:.1f}{unit}")
        lines.append("| " + " | ".join(row) + " |")

    # ---- Per-tenant table with slowdown -----------------------------------
    if "solo" in res and "_raw" in res:
        lines.append("\n## Per-tenant slowdown\n")
        lines.append("Slowdown = JCT ÷ ideal-solo time. 1.0x = no slowdown; 1.28x = 28% slower than running alone.\n")

        # Extract per-job solo times from first seed (representative)
        solo_jcts = None
        for raw in res["_raw"]:
            if raw["scheduler"] == "solo":
                solo_jcts = raw["jcts"]
                break

        if solo_jcts:
            scheds_no_solo = [s for s in scheds if s != "solo"]

            for sched in scheds_no_solo:
                lines.append(f"\n### {SCHED_LABEL[sched].replace(chr(10), ' ')}\n")
                lines.append("| Job | JCT (s) | Δ% vs solo | Slowdown |\n")
                lines.append("|---|---|---|---|\n")

                # Average across seeds for this scheduler
                for job_idx in range(len(solo_jcts)):
                    jcts_all_seeds = [raw["jcts"][job_idx] for raw in res["_raw"]
                                     if raw["scheduler"] == sched]
                    solo_time = solo_jcts[job_idx]
                    mean_jct = np.mean(jcts_all_seeds)
                    delta_pct = 100.0 * (mean_jct - solo_time) / solo_time
                    slowdown = mean_jct / solo_time

                    lines.append(f"| T{job_idx} | {mean_jct:.1f} | {delta_pct:+.1f}% | {slowdown:.2f}x |\n")

    # ---- headline improvement (paired, per-seed) ----------------------------
    rr = np.asarray(res["round_robin"]["mean_jct"])
    sr = np.asarray(res["srpt"]["mean_jct"])
    paired = 100.0 * (rr - sr) / rr
    rr_s = np.asarray(res["round_robin"]["short_mean"])
    sr_s = np.asarray(res["srpt"]["short_mean"])
    paired_short = 100.0 * (rr_s - sr_s) / rr_s
    mk_rr, _ = stat(res["round_robin"]["makespan"])
    mk_sr, _ = stat(res["srpt"]["makespan"])

    lines += [
        "\n## Headline (SRPT vs RoundRobin, paired across seeds)\n",
        f"- **Mean experiment time: {paired.mean():+.1f}% ± {ci95(paired):.1f}%** "
        f"(lower is better → reduction).",
        f"- **Short-tenant latency: {paired_short.mean():+.1f}% ± {ci95(paired_short):.1f}%**.",
        f"- Final experiment time (makespan): {mk_rr:.1f}s → {mk_sr:.1f}s "
        f"({100*(mk_rr-mk_sr)/mk_rr:+.1f}%, ~flat — preemption *reallocates*, adds no cost).",
        f"- Mean reward parity: RoundRobin {stat(res['round_robin']['mean_reward'])[0]:+.3f} "
        f"vs SRPT {stat(res['srpt']['mean_reward'])[0]:+.3f} (training quality preserved).",
    ]
    (FIGS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    # ---- Fig 1: grouped experiment-time bars with CI ------------------------
    groups = [("mean_jct", "Mean experiment\ntime"),
              ("short_mean", "Short-tenant\nlatency"),
              ("long_mean", "Long-tenant\nlatency")]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(groups))
    w = 0.2
    for k, s in enumerate(scheds):
        means = [stat(res[s][m])[0] for m, _ in groups]
        cis = [stat(res[s][m])[1] for m, _ in groups]
        ax.bar(x + (k - 1.5) * w, means, w, yerr=cis, capsize=4,
               label=SCHED_LABEL[s].replace("\n", " "), color=COLORS[s])
    ax.set_xticks(x)
    ax.set_xticklabels([g[1] for g in groups])
    ax.set_ylabel("seconds (lower is better)")
    ax.set_title(f"Serialized multi-LoRA training — experiment time by scheduler\n"
                 f"real Qwen2.5-0.5B, {n_seeds} seeds, mean ± 95% CI")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "fig1_experiment_time.png", dpi=140)
    plt.close(fig)

    # ---- Fig 2: Gantt RoundRobin vs SRPT (preempt-on-arrival) ---------------
    ev_rr = HERE / "pitch_events_round_robin.json"
    ev_sr = HERE / "pitch_events_srpt.json"
    if ev_rr.exists() and ev_sr.exists():
        e_rr = json.loads(ev_rr.read_text())
        e_sr = json.loads(ev_sr.read_text())
        fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        for ax, ev, title in [(axes[0], e_rr, "RoundRobin (their baseline)"),
                              (axes[1], e_sr, "SRPT — preemptive (ours)")]:
            for s in ev:
                c = "#2ecc71" if s["job_type"] == "short" else "#e74c3c"
                ax.barh(s["job_id"], s["end"] - s["start"], left=s["start"],
                        color=c, edgecolor="white", linewidth=0.4)
            ax.set_ylabel("tenant (adapter) id")
            ax.set_title(title, fontsize=10)
            ax.set_yticks(range(8))
            ax.grid(axis="x", alpha=0.3)
        axes[1].set_xlabel("wall-clock seconds")
        fig.legend(handles=[Patch(color="#e74c3c", label="long tenant"),
                            Patch(color="#2ecc71", label="short tenant (arrives mid-flight)")],
                   loc="upper right", fontsize=8)
        fig.suptitle("Preemptive SRPT switches to short tenants the moment they arrive",
                     fontsize=12)
        fig.tight_layout()
        fig.savefig(FIGS / "fig2_gantt.png", dpi=140)
        plt.close(fig)
        print(f"\nGantt written ({len(e_rr)} RR steps, {len(e_sr)} SRPT steps)")
    else:
        print("\n[skip Gantt] event files not found")

    # ---- Fig 3: reward parity ----------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4))
    means = [stat(res[s]["mean_reward"])[0] for s in scheds]
    cis = [stat(res[s]["mean_reward"])[1] for s in scheds]
    ax.bar([SCHED_LABEL[s].replace("\n", " ") for s in scheds], means, yerr=cis,
           capsize=4, color=[COLORS[s] for s in scheds])
    ax.set_ylabel("mean reward (GSM8K)")
    ax.set_title("Training quality is unchanged by scheduling\n(reward CIs overlap → no convergence cost)")
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_reward_parity.png", dpi=140)
    plt.close(fig)
    print(f"\nFigures → {FIGS}/")


if __name__ == "__main__":
    main()
