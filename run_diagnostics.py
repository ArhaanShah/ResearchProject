# run_diagnostics.py
from fifo import run_fifo, run_sjf, run_sjf_bsbf

# deterministic seed used in reported runs
seed = 34
mean_arrival = 71.0

print("Running diagnostics (num_servers=4, gpus_per_server=4)...")
r = run_fifo(seed=seed, with_poisson_arrivals=False)
print("FIFO0:", r["jobs_finished"], "avg_jct", r["avg_jct"], "makespan", r["makespan"])

r = run_fifo(seed=seed, with_poisson_arrivals=True, mean_arrival=mean_arrival)
print("FIFO71:", r["jobs_finished"], "avg_jct", r["avg_jct"], "makespan", r["makespan"])

r = run_sjf(seed=seed, with_poisson_arrivals=False)
print("SJF0:", r["jobs_finished"], "avg_jct", r["avg_jct"], "makespan", r["makespan"])

r = run_sjf(seed=seed, with_poisson_arrivals=True, mean_arrival=mean_arrival)
print("SJF71:", r["jobs_finished"], "avg_jct", r["avg_jct"], "makespan", r["makespan"])

r = run_sjf_bsbf(seed=seed, with_poisson_arrivals=False)
print("BSBF0:", r["jobs_finished"], "avg_jct", r["avg_jct"], "makespan", r["makespan"])

r = run_sjf_bsbf(seed=seed, with_poisson_arrivals=True, mean_arrival=mean_arrival)
print("BSBF71:", r["jobs_finished"], "avg_jct", r["avg_jct"], "makespan", r["makespan"])