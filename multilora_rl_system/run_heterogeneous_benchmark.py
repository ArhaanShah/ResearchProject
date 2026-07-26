"""
Runs the heterogeneous job benchmark: 4 short jobs (4 steps) vs 4 long jobs (16 steps).
Compares Round-Robin vs RL Preemptive scheduler and saves results.
"""
import subprocess
import json
import shutil
import os


def extract_metrics(log_file):
    with open(log_file) as f:
        events = json.load(f)
    job_completion = {}
    for e in events:
        if e["phase"] == "Train":
            jid = e["job_id"]
            if jid not in job_completion or e["end"] > job_completion[jid]:
                job_completion[jid] = e["end"]
    min_time = min(e["start"] for e in events)
    completions = sorted([c - min_time for c in job_completion.values()])
    return {
        "first": completions[0],
        "mean": sum(completions) / len(completions),
        "final": completions[-1],
        "all": completions,
    }


def run(scheduler):
    print(f"\n{'='*55}")
    print(f"  scheduler={scheduler}  heterogeneous=True")
    print(f"{'='*55}")
    cmd = [
        "python", "orchestrator.py",
        "--num-jobs", "8",
        "--scheduler", scheduler,
        "--heterogeneous",
        "--log-policy",
    ]
    subprocess.run(cmd, check=True)

    # orchestrator already writes events_{scheduler}_hetero.json
    log_file = f"events_{scheduler}_hetero.json"
    if scheduler == "rl" and os.path.exists("policy_log.json"):
        shutil.copy("policy_log.json", "policy_log_hetero_rl.json")

    return extract_metrics(log_file)


def main():
    rr = run("round_robin")
    rl = run("rl")

    first_improvement = (rr["first"] - rl["first"]) / rr["first"] * 100
    mean_improvement  = (rr["mean"]  - rl["mean"])  / rr["mean"]  * 100

    print("\n\n" + "="*55)
    print("HETEROGENEOUS BENCHMARK RESULTS")
    print("="*55)
    print(f"{'Metric':<25} {'Round-Robin':>14} {'RL Preemptive':>14} {'Improvement':>12}")
    print("-"*65)
    print(f"{'First JCT (s)':<25} {rr['first']:>14.1f} {rl['first']:>14.1f} {first_improvement:>11.1f}%")
    print(f"{'Mean JCT (s)':<25} {rr['mean']:>14.1f} {rl['mean']:>14.1f} {mean_improvement:>11.1f}%")
    print(f"{'Makespan (s)':<25} {rr['final']:>14.1f} {rl['final']:>14.1f}")

    results = {
        "round_robin": rr,
        "rl_preemptive": rl,
        "improvement": {
            "first_jct_pct": round(first_improvement, 1),
            "mean_jct_pct":  round(mean_improvement, 1),
        },
    }
    with open("benchmark_results_hetero.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved → benchmark_results_hetero.json")


if __name__ == "__main__":
    main()
