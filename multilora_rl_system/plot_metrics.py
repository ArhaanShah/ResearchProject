import json
import matplotlib.pyplot as plt
import numpy as np
import os

def load_events(filename):
    with open(filename, 'r') as f:
        return json.load(f)

def compute_metrics(events):
    # Find completion time for each job
    job_completion = {}
    for e in events:
        job_id = e["job_id"]
        if job_id not in job_completion or e["end"] > job_completion[job_id]:
            job_completion[job_id] = e["end"]
            
    min_time = min(e["start"] for e in events)
    jcts = [end - min_time for end in job_completion.values()]
    return np.mean(jcts), np.max(jcts), list(job_completion.values()), min_time

def plot_queue_length(ax, events_rr, events_rl):
    _, makespan_rr, completions_rr, min_rr = compute_metrics(events_rr)
    _, makespan_rl, completions_rl, min_rl = compute_metrics(events_rl)
    
    # Normalize times
    comp_rr = sorted([c - min_rr for c in completions_rr])
    comp_rl = sorted([c - min_rl for c in completions_rl])
    
    # Time points for plotting step functions
    t_max = max(makespan_rr, makespan_rl) + 5
    t_rr = [0] + comp_rr + [t_max]
    q_rr = [8] + [8 - i for i in range(1, 9)] + [0]
    
    t_rl = [0] + comp_rl + [t_max]
    q_rl = [8] + [8 - i for i in range(1, 9)] + [0]
    
    ax.step(t_rr, q_rr, where='post', label='Simple Multi-LoRA (Round-Robin)', color='red', linewidth=2)
    ax.step(t_rl, q_rl, where='post', label='Enhanced Multi-LoRA (RL Preemptive)', color='green', linewidth=2)
    
    ax.set_title("Active Jobs in System over Time (Queue Length)", fontsize=14, pad=10)
    ax.set_xlabel("Wall-Clock Time (seconds)", fontsize=12)
    ax.set_ylabel("Number of Active Jobs", fontsize=12)
    ax.set_ylim(0, 8.5)
    ax.legend(fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.7)

def plot_bar_comparison(ax, events_rr, events_rl):
    jct_rr, ms_rr, _, _ = compute_metrics(events_rr)
    jct_rl, ms_rl, _, _ = compute_metrics(events_rl)
    
    labels = ['Average JCT\n(Lower is Better)', 'Makespan\n(Total Time)']
    rr_vals = [jct_rr, ms_rr]
    rl_vals = [jct_rl, ms_rl]
    
    x = np.arange(len(labels))
    width = 0.35
    
    ax.bar(x - width/2, rr_vals, width, label='Simple Multi-LoRA (Round-Robin)', color='red', alpha=0.7)
    ax.bar(x + width/2, rl_vals, width, label='Enhanced Multi-LoRA (RL Preemptive)', color='green', alpha=0.7)
    
    ax.set_title("Performance Metrics Comparison", fontsize=14, pad=10)
    ax.set_ylabel("Time (seconds)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.legend(fontsize=12)
    
    # Add text labels on top of bars
    for i, v in enumerate(rr_vals):
        ax.text(i - width/2, v + 2, f"{v:.1f}s", ha='center', fontweight='bold')
    for i, v in enumerate(rl_vals):
        ax.text(i + width/2, v + 2, f"{v:.1f}s", ha='center', fontweight='bold')

def main():
    events_rr = load_events("events_round_robin_N8.json")
    events_rl = load_events("events_rl.json")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    plot_queue_length(ax1, events_rr, events_rl)
    plot_bar_comparison(ax2, events_rr, events_rl)
    
    plt.tight_layout(pad=3.0)
    plt.savefig("multi_lora_metrics.png", dpi=150)
    print("Saved plot to multi_lora_metrics.png")

if __name__ == "__main__":
    main()
