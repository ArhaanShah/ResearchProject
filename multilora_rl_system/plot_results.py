import json
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import os

def load_events(filename):
    if not os.path.exists(filename):
        return []
    with open(filename, 'r') as f:
        return json.load(f)

def plot_gantt(ax, events, title):
    # Colors for different phases
    colors = {
        "Rollout": "lightgreen",
        "Reward": "orange",
        "Train": "royalblue"
    }
    
    # Track the global start time to normalize X axis to 0
    min_time = min((e["start"] for e in events), default=0)
    max_time = max((e["end"] for e in events), default=0)
    
    for event in events:
        job_id = event["job_id"]
        phase = event["phase"]
        start = event["start"] - min_time
        duration = event["end"] - event["start"]
        
        # Plot a horizontal bar
        # Y is job_id, width is duration, left is start
        ax.barh(job_id, duration, left=start, color=colors[phase], edgecolor='black', linewidth=0.5)
        
    ax.set_title(title, fontsize=14, pad=10)
    ax.set_xlabel("Wall-Clock Time (seconds)", fontsize=12)
    ax.set_ylabel("Concurrent Multi-LoRA Jobs", fontsize=12)
    
    # Format Y axis to show job labels
    job_ids = sorted(list(set(e["job_id"] for e in events)))
    ax.set_yticks(job_ids)
    ax.set_yticklabels([f"Job {j}" for j in job_ids])
    
    # Limits and grid
    if events:
        ax.set_xlim(0, max_time - min_time + 5)
    ax.grid(axis='x', linestyle='--', alpha=0.7)

def main():
    events_rr = load_events("events_round_robin_N8.json")
    events_rl = load_events("events_rl.json")
    
    if not events_rr or not events_rl:
        print("Error: Event logs not found. Run orchestrator.py first.")
        return
        
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    
    plot_gantt(ax1, events_rr, "Simple Multi-LoRA (Round-Robin Time Slicing)")
    plot_gantt(ax2, events_rl, "Enhanced Multi-LoRA (RL Preemptive Scheduler)")
    
    # Custom legend
    legend_elements = [
        Patch(facecolor='lightgreen', edgecolor='black', label='Phase 1: Rollout (Sample)'),
        Patch(facecolor='orange', edgecolor='black', label='Phase 2: Reward Scoring'),
        Patch(facecolor='royalblue', edgecolor='black', label='Phase 3: Train (Forward/Backward)')
    ]
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 0.98), ncol=3, fontsize=12)
    
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("multi_lora_comparison.png", dpi=150)
    print("Saved plot to multi_lora_comparison.png")

if __name__ == "__main__":
    main()
