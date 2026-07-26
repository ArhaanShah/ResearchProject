import json
import matplotlib.pyplot as plt
import numpy as np
import os

def load_events(filename):
    with open(filename, 'r') as f:
        return json.load(f)

def plot_cumulative_wait_time(ax, events_rr, events_rl):
    # Calculate queue length over time
    def get_q_over_time(events):
        job_completion = {}
        for e in events:
            job_id = e["job_id"]
            if job_id not in job_completion or e["end"] > job_completion[job_id]:
                job_completion[job_id] = e["end"]
                
        min_time = min(e["start"] for e in events)
        completions = sorted([c - min_time for c in job_completion.values()])
        t = [0] + completions
        q = [8] + [8 - i for i in range(1, 9)]
        
        # Calculate cumulative wait time (integral of Q over time)
        cum_wait = [0]
        for i in range(1, len(t)):
            area = q[i-1] * (t[i] - t[i-1])
            cum_wait.append(cum_wait[-1] + area)
            
        return t, cum_wait

    t_rr, cw_rr = get_q_over_time(events_rr)
    t_rl, cw_rl = get_q_over_time(events_rl)

    ax.plot(t_rr, cw_rr, label='Simple Round-Robin', color='red', linewidth=3)
    ax.plot(t_rl, cw_rl, label='RL Preemptive Scheduler', color='green', linewidth=3)
    ax.fill_between(t_rl, cw_rr, cw_rl, color='green', alpha=0.1, label='Total GPU/User Hours Saved')

    ax.set_title("Cumulative User Wait Time (Area Under Queue Curve)", fontsize=14, pad=10)
    ax.set_xlabel("Wall-Clock Time (seconds)", fontsize=12)
    ax.set_ylabel("Cumulative Wait Time (Job-Seconds)", fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.7)

def plot_context_switch_overhead(ax):
    # Load real measured latency if available, otherwise fall back to estimates
    latency_source = "estimated"
    lora_ms, full_ms = 3.5, 240.0  # fallback estimates
    lora_std, full_std = 0.0, 0.0
    model_label = "~135M Parameters"

    if os.path.exists("swap_latency_results.json"):
        with open("swap_latency_results.json") as f:
            data = json.load(f)
        lora_ms  = data["lora_swap"]["mean_ms"]
        lora_std = data["lora_swap"]["std_ms"]
        full_ms  = data["full_reload"]["mean_ms"]
        full_std = data["full_reload"]["std_ms"]
        model_name = data.get("model", "Qwen/Qwen2.5-0.5B").split("/")[-1]
        param_mb = data["full_reload"].get("model_mb", 0)
        model_label = f"{model_name}  ({param_mb:.0f} MB)" if param_mb else model_name
        latency_source = "measured on RTX 3050"

    labels = [f'Full Model CPU→GPU Reload\n({model_label})',
              f'PEFT LoRA set_adapter()\n(8 adapters, r=8)']
    latency_ms = [full_ms, lora_ms]
    stds       = [full_std, lora_std]

    colors = ['#d9534f', '#5cb85c']
    bars = ax.bar(labels, latency_ms, color=colors, alpha=0.85, width=0.5,
                  yerr=stds, capsize=6, error_kw={"linewidth": 2})

    ax.set_title(f"Context-Switch Latency Overhead\n({latency_source})", fontsize=14, pad=10)
    ax.set_ylabel("Latency per Switch (ms)", fontsize=12)
    ax.set_yscale('log')

    for bar, val in zip(bars, latency_ms):
        fmt = f"{val:.1f} ms" if val >= 1 else f"{val*1000:.1f} µs"
        ax.text(bar.get_x() + bar.get_width()/2, val * 1.4,
                fmt, ha='center', va='bottom', fontweight='bold', fontsize=12)

    ratio = full_ms / lora_ms if lora_ms > 0 else 0
    ax.text(0.5, 0.88,
            f'LoRA swap is {ratio:.0f}× faster.\nPreemptive scheduling requires PEFT.',
            ha='center', va='center', transform=ax.transAxes,
            bbox=dict(facecolor='white', alpha=0.85, edgecolor='none', boxstyle='round,pad=0.8'),
            fontsize=11)

def main():
    events_rr = load_events("events_round_robin_N8.json")
    events_rl = load_events("events_rl.json")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    plot_cumulative_wait_time(ax1, events_rr, events_rl)
    plot_context_switch_overhead(ax2)
    
    plt.tight_layout(pad=3.0)
    plt.savefig("multi_lora_advanced.png", dpi=150)
    print("Saved plot to multi_lora_advanced.png")

if __name__ == "__main__":
    main()
