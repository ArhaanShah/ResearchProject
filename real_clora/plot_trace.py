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

def plot_gantt(ax, events, title, short_jobs=(1, 2, 4, 6)):
    # Wait, the short jobs in my hetero run were: [16, 4, 4, 16, 4, 16, 4, 16]
    # So short jobs are 1, 2, 4, 6.
    t0 = min(e["start"] for e in events)
    
    for e in events:
        if e["phase"] != "Train": continue
        jid = e["job_id"]
        color = "#2196F3"
        alpha = 1.0 if jid in short_jobs else 0.4
        ax.barh(jid, e["end"] - e["start"], left=e["start"] - t0,
                color=color, alpha=alpha, edgecolor="white", linewidth=0.5)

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

def plot_queue_depth(ax, events, title, short_jobs=(1, 2, 4, 6)):
    t0 = min(e["start"] for e in events)
    t_end = max(e["end"] for e in events)
    completions = job_completion_times(events)
    
    times = [0]
    depths = [8]
    
    # Sort completions by time
    comp_times = sorted(list(completions.values()))
    
    current_depth = 8
    for ct in comp_times:
        times.append(ct)
        depths.append(current_depth)
        times.append(ct)
        current_depth -= 1
        depths.append(current_depth)
        
    times.append(t_end - t0)
    depths.append(0)
    
    ax.plot(times, depths, linewidth=2, color="#43A047")
    ax.fill_between(times, depths, alpha=0.2, color="#43A047")
    
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel("Wall-clock time (s)", fontsize=10)
    ax.set_ylabel("Active Jobs (Queue Depth)", fontsize=10)
    ax.set_ylim(0, 8.5)
    ax.grid(linestyle="--", alpha=0.4)

def main():
    rr_file = "real_clora/results/hetero_trace/events_round_robin.json"
    rl_file = "real_clora/results/hetero_trace/events_rl.json"

    if not os.path.exists(rr_file) or not os.path.exists(rl_file):
        print("Run benchmark first")
        return

    rr_events = load(rr_file)
    rl_events = load(rl_file)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "RealCLora Hardware Traces: 4 Short Jobs (4 steps) + 4 Long Jobs (16 steps)\n"
        "Qwen/Qwen2.5-0.5B · GSM8K · RTX 3050",
        fontsize=14, fontweight="bold", y=1.02
    )

    plot_gantt(axes[0, 0], rr_events, "Round-Robin: Gantt Chart")
    plot_gantt(axes[0, 1], rl_events,  "RL Policy: Gantt Chart (Serialization)")
    
    plot_queue_depth(axes[1, 0], rr_events, "Round-Robin: Queue Depth over Time")
    plot_queue_depth(axes[1, 1], rl_events, "RL Policy: Queue Depth over Time")

    plt.tight_layout()
    plt.savefig("real_clora/blog/trace_proof.png", dpi=150, bbox_inches="tight")
    print("Saved -> real_clora/blog/trace_proof.png")

if __name__ == "__main__":
    main()
