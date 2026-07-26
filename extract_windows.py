import json
import random
import argparse
from pathlib import Path
from typing import List, Dict

from gpu_env.trace_loader import load_philly_trace
from gpu_env.job import DDLJob

def job_to_dict(job: DDLJob) -> dict:
    return {
        "job_id": job.job_id,
        "arrival_time": job.arrival_time,
        "num_gpus": job.num_gpus,
        "batch_size": job.batch_size,
        "num_iters": job.num_iters,
        "alpha_comp": job.alpha_comp,
        "beta_comp": job.beta_comp,
        "alpha_comm": job.alpha_comm,
        "beta_comm": job.beta_comm,
        "delta": job.delta,
        "msg_size": job.msg_size,
        "model_name": job.model_name,
    }

def generate_windows(num_windows: int, min_jobs: int, max_jobs: int, seed: int) -> List[List[dict]]:
    rng = random.Random(seed)
    windows = []
    
    # load a huge trace to sample from, or we can just rely on the trace_loader's own sampling
    for i in range(num_windows):
        n_jobs = rng.randint(min_jobs, max_jobs)
        # load_philly_trace shuffles and picks n_jobs from the CSV.
        # This matches the previous logic exactly, but we do it offline.
        jobs = load_philly_trace(csv_path="philly_trace.csv", num_jobs=n_jobs, seed=rng.randint(0, 1000000))
        windows.append([job_to_dict(j) for j in jobs])
        
        if (i + 1) % 500 == 0:
            print(f"Extracted {i + 1}/{num_windows} windows...")
            
    return windows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-windows", type=int, default=5000)
    parser.add_argument("--min-jobs", type=int, default=50)
    parser.add_argument("--max-jobs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="trace-data")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Extracting {args.num_windows} random job windows (size {args.min_jobs}-{args.max_jobs})...")
    windows = generate_windows(args.num_windows, args.min_jobs, args.max_jobs, args.seed)
    
    out_file = out_dir / f"philly_windows_{args.min_jobs}_{args.max_jobs}.json"
    with open(out_file, "w") as f:
        json.dump(windows, f)
    print(f"Saved to {out_file}")

    # Generate held-out 240, 480, 720 eval sets
    for size in [240, 480, 720]:
        print(f"Extracting fixed eval set of size {size}...")
        jobs = load_philly_trace(csv_path="philly_trace.csv", num_jobs=size, seed=999)
        with open(out_dir / f"philly_eval_{size}.json", "w") as f:
            json.dump([job_to_dict(j) for j in jobs], f)

if __name__ == "__main__":
    main()
