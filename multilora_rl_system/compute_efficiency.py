"""
Compute Throughput & Hardware Efficiency metrics for both schedulers.
Uses hetero event logs (Qwen/Qwen2.5-0.5B, RTX 3050, 8 adapters).

Phases in event log:
  Rollout — model.generate()  → GPU-bound (~80% of step time)
  Reward  — Python string eval → CPU-only  (~2% of step time)
  Train   — PPO forward/back  → GPU-bound (~18% of step time)

Context-switch overhead: every adapter change costs 3.45 ms (measured).
"""
import json, itertools
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

SWAP_MS = 3.45          # measured PEFT set_adapter() latency (ms)
GPU_PHASES = {"Rollout", "Train"}
CPU_PHASES  = {"Reward"}


def load(fname):
    with open(fname) as f:
        return json.load(f)


def timeline(events):
    """Return (t0, makespan, sorted_events) with times relative to t0."""
    t0 = min(e["start"] for e in events)
    ev = sorted(events, key=lambda e: e["start"])
    return t0, max(e["end"] for e in events) - t0, ev


def phase_times(events, t0):
    """Sum durations by phase category."""
    gpu_time = sum(e["end"] - e["start"] for e in events if e["phase"] in GPU_PHASES)
    cpu_time = sum(e["end"] - e["start"] for e in events if e["phase"] in CPU_PHASES)
    return gpu_time, cpu_time


def gap_time(events, t0, makespan):
    """Time NOT covered by any phase event."""
    ev = sorted(events, key=lambda e: e["start"])
    covered = 0.0
    cursor = t0
    for e in ev:
        if e["start"] > cursor:
            covered += 0.0  # gap here — do not count
        cursor = max(cursor, e["end"])
    total_covered = sum(e["end"] - e["start"] for e in ev)
    return makespan - total_covered


def count_context_switches(events):
    """Count how many times the active job_id changes between consecutive events."""
    ev = sorted(events, key=lambda e: e["start"])
    switches = 0
    prev_job = None
    for e in ev:
        if e["phase"] == "Rollout":   # start of a new step — switch point
            if prev_job is not None and e["job_id"] != prev_job:
                switches += 1
            prev_job = e["job_id"]
    return switches


def per_job_throughput(events, t0):
    """Steps completed per second, per job."""
    by_job = {}
    for e in events:
        if e["phase"] == "Train":   # one train = one complete step
            jid = e["job_id"]
            by_job[jid] = by_job.get(jid, 0) + 1
    return by_job


def compute_all(events, label):
    t0, makespan, ev = timeline(events)
    gpu_t, cpu_t = phase_times(ev, t0)
    gap_t = gap_time(ev, t0, makespan)
    n_switches = count_context_switches(ev)
    switch_overhead_s = n_switches * SWAP_MS / 1000.0
    total_steps = sum(1 for e in ev if e["phase"] == "Train")

    utilization  = gpu_t / makespan * 100
    cpu_fraction = cpu_t / makespan * 100
    gap_fraction = gap_t / makespan * 100
    throughput_sps = total_steps / makespan   # steps/sec
    throughput_aph = (len(set(e["job_id"] for e in ev)) / makespan) * 3600  # adapters/hr

    jcts_map = {}
    for e in ev:
        jid = e["job_id"]
        if jid not in jcts_map or e["end"] > jcts_map[jid]:
            jcts_map[jid] = e["end"]
    jcts = sorted([(e - t0) for e in jcts_map.values()])

    print(f"\n{'='*55}")
    print(f" {label}")
    print(f"{'='*55}")
    print(f"  Makespan              : {makespan:.2f} s")
    print(f"  Total PPO steps       : {total_steps}")
    print(f"  Throughput            : {throughput_sps:.3f} steps/s  ({throughput_aph:.1f} adapters/hr)")
    print(f"  --- Time breakdown ---")
    print(f"  GPU compute (Rollout+Train) : {gpu_t:.2f}s ({utilization:.1f}%)")
    print(f"  CPU eval (Reward)           : {cpu_t:.2f}s ({cpu_fraction:.1f}%)")
    print(f"  Gaps / overhead             : {gap_t:.2f}s ({gap_fraction:.1f}%)")
    print(f"  Context switches            : {n_switches}  ({switch_overhead_s*1000:.1f} ms total swap overhead)")
    print(f"  Goodput (GPU%)              : {utilization:.1f}%")

    return dict(
        label=label, makespan=makespan, total_steps=total_steps,
        gpu_t=gpu_t, cpu_t=cpu_t, gap_t=gap_t,
        utilization=utilization, cpu_fraction=cpu_fraction, gap_fraction=gap_fraction,
        throughput_sps=throughput_sps, throughput_aph=throughput_aph,
        n_switches=n_switches, switch_overhead_ms=switch_overhead_s * 1000,
        jcts=jcts,
    )


def plot(rr, rl):
    fig = plt.figure(figsize=(20, 14))
    fig.suptitle(
        "Throughput & Hardware Efficiency — Qwen/Qwen2.5-0.5B, 8 LoRA Adapters, RTX 3050\n"
        "Heterogeneous Workload: 4 short jobs (4 steps) + 4 long jobs (16 steps)",
        fontsize=14, fontweight="bold", y=0.98,
    )
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38)

    C_RR = "#e74c3c"; C_RL = "#27ae60"
    labels = ["Round-Robin\n(Simple Multi-LoRA)", "RL Preemptive\n(Enhanced Multi-LoRA)"]

    # ── Panel 1: Time breakdown stacked bar ───────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    cats = ["GPU Compute\n(Rollout+Train)", "CPU Eval\n(Reward)", "Gap / Overhead"]
    for i, (m, color) in enumerate([(rr, C_RR), (rl, C_RL)]):
        vals = [m["gpu_t"], m["cpu_t"], m["gap_t"]]
        bottom = 0
        clrs = ["#2ecc71", "#f39c12", "#95a5a6"] if color == C_RL else ["#27ae60", "#e67e22", "#7f8c8d"]
        for v, c, cat in zip(vals, clrs, cats):
            bar = ax1.bar(i, v, bottom=bottom, color=c, alpha=0.85, width=0.5)
            if v > 2:
                ax1.text(i, bottom + v/2, f"{v:.1f}s\n({v/m['makespan']*100:.0f}%)",
                         ha="center", va="center", fontsize=8, color="white", fontweight="bold")
            bottom += v
        ax1.text(i, m["makespan"] + 2, f"Makespan\n{m['makespan']:.1f}s",
                 ha="center", fontsize=9, fontweight="bold")

    ax1.set_xticks([0, 1]); ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Wall-Clock Time (s)", fontsize=10)
    ax1.set_title("Time Breakdown by Category", fontsize=11)
    patches = [mpatches.Patch(color="#2ecc71", label="GPU Compute"),
               mpatches.Patch(color="#f39c12", label="CPU Eval (Reward)"),
               mpatches.Patch(color="#95a5a6", label="Gap / Overhead")]
    ax1.legend(handles=patches, fontsize=8, loc="upper right")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # ── Panel 2: GPU Utilization (Goodput) gauge bars ────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    util = [rr["utilization"], rl["utilization"]]
    bars = ax2.bar([0, 1], util, color=[C_RR, C_RL], alpha=0.85, width=0.5)
    for bar, v in zip(bars, util):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 0.5,
                 f"{v:.1f}%", ha="center", fontsize=13, fontweight="bold")
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("GPU Utilization (%)", fontsize=10)
    ax2.set_ylim(0, 105)
    ax2.set_title("GPU Goodput\n(GPU Compute ÷ Makespan)", fontsize=11)
    ax2.axhline(100, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    diff = rl["utilization"] - rr["utilization"]
    ax2.text(0.5, 0.88, f"Δ = {diff:+.1f}pp",
             ha="center", transform=ax2.transAxes,
             bbox=dict(facecolor="white", edgecolor="grey", alpha=0.8, boxstyle="round,pad=0.4"),
             fontsize=11, fontweight="bold")

    # ── Panel 3: Context switches & overhead ─────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    sw = [rr["n_switches"], rl["n_switches"]]
    bars3 = ax3.bar([0, 1], sw, color=[C_RR, C_RL], alpha=0.85, width=0.5)
    for bar, v, m in zip(bars3, sw, [rr, rl]):
        ax3.text(bar.get_x() + bar.get_width()/2, v + 0.3,
                 f"{v} switches\n({m['switch_overhead_ms']:.0f} ms)", ha="center", fontsize=10, fontweight="bold")
    ax3.set_xticks([0, 1]); ax3.set_xticklabels(labels, fontsize=9)
    ax3.set_ylabel("Adapter Context Switches", fontsize=10)
    ax3.set_title("LoRA Context Switch Count\n(3.45 ms each)", fontsize=11)
    ax3.grid(axis="y", linestyle="--", alpha=0.4)

    # ── Panel 4: Throughput comparison ───────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    metrics = ["Steps/second", "Adapters/hour"]
    rr_v = [rr["throughput_sps"], rr["throughput_aph"]]
    rl_v = [rl["throughput_sps"], rl["throughput_aph"]]
    x = np.arange(2); w = 0.35
    b1 = ax4.bar(x - w/2, rr_v, w, color=C_RR, alpha=0.8, label="Round-Robin")
    b2 = ax4.bar(x + w/2, rl_v, w, color=C_RL, alpha=0.8, label="RL Preemptive")
    for bar, v in zip(list(b1)+list(b2), rr_v+rl_v):
        ax4.text(bar.get_x()+bar.get_width()/2, v+0.2,
                 f"{v:.2f}" if v < 10 else f"{v:.0f}", ha="center", fontsize=9, fontweight="bold")
    ax4.set_xticks(x); ax4.set_xticklabels(metrics, fontsize=10)
    ax4.set_title("Throughput Metrics", fontsize=11)
    ax4.legend(fontsize=9)
    ax4.grid(axis="y", linestyle="--", alpha=0.4)

    # ── Panel 5: Makespan vs total useful work ───────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    items = ["Makespan", "GPU Compute", "CPU Eval", "Overhead"]
    rr_breakdown = [rr["makespan"], rr["gpu_t"], rr["cpu_t"], rr["gap_t"]]
    rl_breakdown = [rl["makespan"], rl["gpu_t"], rl["cpu_t"], rl["gap_t"]]
    x5 = np.arange(4); w5 = 0.35
    b5a = ax5.bar(x5 - w5/2, rr_breakdown, w5, color=C_RR, alpha=0.8, label="Round-Robin")
    b5b = ax5.bar(x5 + w5/2, rl_breakdown, w5, color=C_RL, alpha=0.8, label="RL Preemptive")
    for bar, v in zip(list(b5a)+list(b5b), rr_breakdown+rl_breakdown):
        ax5.text(bar.get_x()+bar.get_width()/2, v+0.5, f"{v:.1f}s",
                 ha="center", fontsize=8, fontweight="bold")
    ax5.set_xticks(x5); ax5.set_xticklabels(items, fontsize=9)
    ax5.set_title("Wall-Clock Time Accounting", fontsize=11)
    ax5.set_ylabel("Seconds", fontsize=10)
    ax5.legend(fontsize=9)
    ax5.grid(axis="y", linestyle="--", alpha=0.4)

    # ── Panel 6: Cumulative steps completed over time ────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    for ev_raw, color, lbl in [
        (load("events_round_robin_hetero.json"), C_RR, "Round-Robin"),
        (load("events_rl_hetero.json"),          C_RL, "RL Preemptive"),
    ]:
        t0_l = min(e["start"] for e in ev_raw)
        train_times = sorted(e["end"] - t0_l for e in ev_raw if e["phase"] == "Train")
        ax6.step(train_times, range(1, len(train_times)+1), where="post",
                 color=color, linewidth=2.2, label=lbl)
    ax6.set_xlabel("Wall-Clock Time (s)", fontsize=10)
    ax6.set_ylabel("Cumulative PPO Steps Completed", fontsize=10)
    ax6.set_title("Step Completion Rate Over Time\n(steeper = higher throughput)", fontsize=11)
    ax6.legend(fontsize=10)
    ax6.grid(True, linestyle="--", alpha=0.4)

    plt.savefig("efficiency_comparison.png", dpi=150, bbox_inches="tight")
    print("\nSaved efficiency_comparison.png")


if __name__ == "__main__":
    ev_rr = load("events_round_robin_hetero.json")
    ev_rl = load("events_rl_hetero.json")
    rr = compute_all(ev_rr, "Round-Robin (Simple Multi-LoRA)")
    rl = compute_all(ev_rl, "RL Preemptive (Enhanced Multi-LoRA)")

    print("\n=== RELATIVE COMPARISON ===")
    print(f"Throughput (steps/s): RR={rr['throughput_sps']:.4f}  RL={rl['throughput_sps']:.4f}  "
          f"Δ={((rl['throughput_sps']-rr['throughput_sps'])/rr['throughput_sps'])*100:+.1f}%")
    print(f"GPU Utilization:      RR={rr['utilization']:.1f}%   RL={rl['utilization']:.1f}%   "
          f"Δ={rl['utilization']-rr['utilization']:+.1f}pp")
    print(f"Context switches:     RR={rr['n_switches']}  RL={rl['n_switches']}  "
          f"RL saves {rr['n_switches']-rl['n_switches']} switches "
          f"({(rr['n_switches']-rl['n_switches'])*SWAP_MS:.1f} ms)")
    print(f"Makespan:             RR={rr['makespan']:.1f}s  RL={rl['makespan']:.1f}s  "
          f"Δ={(rl['makespan']-rr['makespan'])/rr['makespan']*100:+.1f}%")

    plot(rr, rl)
