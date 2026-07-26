import subprocess
import json

print("Running original heterogeneous workload...")
subprocess.run(["python", "orchestrator.py", "--scheduler", "rl", "--heterogeneous", "--log-policy"], check=True)
with open("policy_log.json") as f:
    orig_log = json.load(f)

print("Running swapped heterogeneous workload...")
subprocess.run(["python", "orchestrator.py", "--scheduler", "rl", "--heterogeneous", "--log-policy", "--swap-indices"], check=True)
with open("policy_log.json") as f:
    swap_log = json.load(f)

def print_first_n_picks(log, n=16):
    picks = []
    for entry in log:
        if len(picks) == 0 or entry['selected_job'] != picks[-1]:
            picks.append(entry['selected_job'])
    print(f"First {n} unique job picks:")
    print(picks[:n])

print("Original Picks (Short: 0-3, Long: 4-7):")
print_first_n_picks(orig_log)

print("Swapped Picks (Long: 0-3, Short: 4-7):")
print_first_n_picks(swap_log)
