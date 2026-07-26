import subprocess
import json
import os
import shutil

def run_experiment(out_dir, num_jobs, short_steps, long_steps, schedulers):
    print(f"\n==============================================")
    print(f"Running Experiment: N={num_jobs}, short={short_steps}, long={long_steps}")
    print(f"Schedulers: {schedulers}")
    print(f"==============================================\n")
    
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        ".venv/bin/python", "-m", "real_clora.run_real_clora",
        "--num-jobs", str(num_jobs),
        "--short-steps", str(short_steps),
        "--long-steps", str(long_steps),
        "--out-dir", out_dir,
        "--schedulers"
    ] + schedulers
    
    subprocess.run(cmd, check=True)
    
    with open(os.path.join(out_dir, "real_clora_results.json"), "r") as f:
        return json.load(f)

def main():
    results = {}
    
    # 1. Serial Single Tenant (N=1)
    results["N1"] = run_experiment("real_clora/results/N1", 1, 8, 8, ["rl"])
    
    # 2. Concurrent Round Robin & RL (Uniform)
    results["N2"] = run_experiment("real_clora/results/N2", 2, 8, 8, ["round_robin", "rl"])
    results["N4"] = run_experiment("real_clora/results/N4", 4, 8, 8, ["round_robin", "rl"])
    results["N8"] = run_experiment("real_clora/results/N8", 8, 8, 8, ["round_robin", "rl"])
    
    # 3. Heterogeneous N=8 (short=4, long=16)
    results["Hetero"] = run_experiment("real_clora/results/hetero", 8, 4, 16, ["round_robin", "expert", "rl"])
    
    print("\n\n================= FINAL BENCHMARKS =================")
    print(json.dumps(results, indent=2))
    
    with open("real_clora/results/all_benchmarks.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
