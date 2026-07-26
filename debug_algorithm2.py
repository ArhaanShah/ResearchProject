"""Understand algorithm2 better and check if policy can leverage sharing."""
from gpu_env.trace_loader import load_philly_trace
from gpu_env.theorem1 import algorithm2
from gpu_env import PaperMeasuredInterference
import random

random.seed(42)

jobs = load_philly_trace("philly_trace.csv", 50, 42)
interference = PaperMeasuredInterference()

print("Checking algorithm2 sharing opportunities...\n")
print(f"{'Job1':<6} {'Job2':<6} {'Model1':<15} {'Model2':<15} {'Share?':<8} {'J1Batch':<8} {'J2Batch':<8}")
print("="*80)

sample_jobs = jobs[:20]
sharing_count = 0

for i in range(len(sample_jobs)):
    for j in range(i+1, len(sample_jobs)):
        job1, job2 = sample_jobs[i], sample_jobs[j]
        should_share, batch1, batch2, jct = algorithm2(job1, job2, interference)
        if should_share:
            sharing_count += 1
            print(f"{job1.job_id:<6} {job2.job_id:<6} {job1.model_name:<15} {job2.model_name:<15} {'Yes':<8} {batch1:<8} {batch2:<8}")

print(f"\nSharing opportunities found: {sharing_count} out of {len(sample_jobs)*(len(sample_jobs)-1)//2}")

# Check what prevents sharing
print("\n" + "="*80)
print("Why doesn't algorithm2 recommend sharing for other pairs?")
job1, job2 = sample_jobs[0], sample_jobs[1]
should_share, batch1, batch2, jct = algorithm2(job1, job2, interference)
print(f"\nJob {job1.job_id} ({job1.model_name}) vs Job {job2.job_id} ({job2.model_name}):")
print(f"  should_share={should_share}, batch1={batch1}, batch2={batch2}, jct={jct}")
print(f"  Job1: {job1.num_gpus} GPUs, batch={job1.batch_size}")
print(f"  Job2: {job2.num_gpus} GPUs, batch={job2.batch_size}")
