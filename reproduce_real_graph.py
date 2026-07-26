import copy
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.trace_loader import load_philly_trace
from tiresias import tiresias_schedule
from fifo import sjf_schedule_no_sharing
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_env.sjf_ffs import schedule as sjf_ffs_schedule
from gpu_env.pollux import run_pollux_workload
from train_highload import scale_trace_arrivals

def run_heuristic(jobs: List, scheduler_func) -> float:
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=scheduler_func,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
        tick_interval=30.0 if scheduler_func.__name__ == "tiresias_schedule" else None,
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    from gpu_env.env import TickEvent
    env.timeline.push(env.wall_time + 30.0, TickEvent())

    done = False
    while not done:
        _, _, done = env.step()

    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    return sum(jcts) / len(jcts) if jcts else 0.0

def run_pollux(jobs: List) -> float:
    out = run_pollux_workload(copy.deepcopy(jobs), num_servers=4, gpus_per_server=4)
    return out["avg_jct"]

def main():
    print("Loading base trace...")
    num_jobs = 500
    seeds = [42, 43, 44] # using 3 seeds for variance
    
    # Target relative loads from the real graph: 0.5x, 1.0x, 1.5x, 2.0x
    loads = [0.5, 1.0, 1.5, 2.0]
    
    # We will store results as dict of lists: results[scheduler][load_idx] = [jct_seed1, jct_seed2, ...]
    schedulers = ["SJF-BSBF", "SJF-FFS", "Tiresias", "SJF", "Pollux"]
    
    results = {s: {l: [] for l in loads} for s in schedulers}

    for seed in seeds:
        print(f"\n--- Evaluating Seed {seed} ---")
        base_jobs = load_philly_trace(csv_path="trace-data/parsed_philly.csv", num_jobs=num_jobs, seed=seed)
        
        for load in loads:
            # load factor L implies arrival rate is L times higher, so inter-arrival times are 1/L.
            k = 1.0 / load
            jobs = scale_trace_arrivals(base_jobs, k)
            
            # SJF-BSBF
            jct = run_heuristic(jobs, sjf_bsbf_schedule)
            results["SJF-BSBF"][load].append(jct / 3600.0) # convert to hours
            
            # SJF-FFS
            jct = run_heuristic(jobs, sjf_ffs_schedule)
            results["SJF-FFS"][load].append(jct / 3600.0)
            
            # Tiresias
            jct = run_heuristic(jobs, tiresias_schedule)
            results["Tiresias"][load].append(jct / 3600.0)
            
            # SJF (no sharing)
            jct = run_heuristic(jobs, sjf_schedule_no_sharing)
            results["SJF"][load].append(jct / 3600.0)
            
            # Pollux
            jct = run_pollux(jobs)
            results["Pollux"][load].append(jct / 3600.0)
            
            print(f"Load {load}x done.")

    # Now calculate mean and std
    means = {s: [] for s in schedulers}
    stds = {s: [] for s in schedulers}
    
    for s in schedulers:
        for load in loads:
            means[s].append(np.mean(results[s][load]))
            stds[s].append(np.std(results[s][load]))
            
    # Plotting
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 14,
        'axes.labelsize': 16,
        'axes.titlesize': 18,
        'legend.fontsize': 12,
        'axes.grid': True,
        'grid.alpha': 0.5,
        'axes.axisbelow': True
    })

    fig, ax = plt.subplots(figsize=(7, 6))

    # Matching the real graph colors/markers:
    # SJF-BSBF: blue, circle
    # SJF-FFS: orange, inverted triangle
    # Tiresias: green, cross
    # SJF: red, triangle
    # Pollux: purple, star
    
    styles = {
        "SJF-BSBF": {"color": "tab:blue", "marker": "o", "ls": "-"},
        "SJF-FFS": {"color": "tab:orange", "marker": "v", "ls": "--"},
        "Tiresias": {"color": "tab:green", "marker": "X", "ls": ":"},
        "SJF": {"color": "tab:red", "marker": "^", "ls": "-"},
        "Pollux": {"color": "tab:purple", "marker": "*", "ls": "-"}
    }
    
    for s in schedulers:
        m = np.array(means[s])
        sd = np.array(stds[s])
        
        ax.plot(loads, m, label=s, color=styles[s]["color"], 
                marker=styles[s]["marker"], linestyle=styles[s]["ls"], markersize=8, linewidth=2)
        ax.fill_between(loads, m - sd, m + sd, color=styles[s]["color"], alpha=0.15)

    ax.set_xticks(loads)
    ax.set_xticklabels([f"{l}x" for l in loads])
    ax.set_xlabel('Relative Job Load')
    ax.set_ylabel('Avg JCT (hours)')
    ax.set_title('(a) Varying the workloads.', y=-0.2)
    ax.legend(loc='upper left')

    plt.tight_layout()
    plt.savefig('reproduced_real_graph.png', dpi=300)
    print("Graph saved as reproduced_real_graph.png")

if __name__ == "__main__":
    main()
