import subprocess
import json
import os
import shutil

def extract_metrics(log_file):
    with open(log_file, 'r') as f:
        events = json.load(f)
        
    job_completion = {}
    for e in events:
        job_id = e["job_id"]
        if job_id not in job_completion or e["end"] > job_completion[job_id]:
            job_completion[job_id] = e["end"]
            
    min_time = min(e["start"] for e in events)
    completions = sorted([c - min_time for c in job_completion.values()])
    
    first = completions[0]
    final = completions[-1]
    mean = sum(completions) / len(completions)
    
    return {"first": first, "mean": mean, "final": final}

def run_experiment(num_jobs, scheduler):
    print(f"\n==============================================")
    print(f"Running Experiment: N={num_jobs}, Scheduler={scheduler}")
    print(f"==============================================\n")
    
    cmd = ["python", "orchestrator.py", "--num-jobs", str(num_jobs), "--scheduler", scheduler]
    subprocess.run(cmd, check=True)
    
    log_file = f"events_{scheduler}.json"
    metrics = extract_metrics(log_file)
    
    # Save a backup of the log so we don't overwrite it
    backup_file = f"events_{scheduler}_N{num_jobs}.json"
    shutil.copy(log_file, backup_file)
    
    print(f"\nRESULTS N={num_jobs} ({scheduler}):")
    print(f"First: {metrics['first']:.2f}s")
    print(f"Mean:  {metrics['mean']:.2f}s")
    print(f"Final: {metrics['final']:.2f}s")
    
    return metrics

def main():
    results = {}
    
    # 1. Serial Single Tenant (N=1)
    results["N1"] = run_experiment(1, "rl") # Doesn't matter which scheduler for N=1
    
    # 2. Concurrent Round Robin
    results["N2_RR"] = run_experiment(2, "round_robin")
    results["N4_RR"] = run_experiment(4, "round_robin")
    results["N8_RR"] = run_experiment(8, "round_robin")
    
    # 3. Concurrent RL
    results["N8_RL"] = run_experiment(8, "rl")
    
    print("\n\n================= FINAL BENCHMARKS =================")
    print(json.dumps(results, indent=2))
    
    with open("benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
