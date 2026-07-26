"""
Parse the Microsoft Philly trace into a bimodal simulation-ready CSV.

The trace has two natural cohorts in October 2017:
  SHORT: 1-GPU jobs, 60–500 s  (p50 ≈ 78 s)   — many, from the dense period
  LONG:  2–8 GPU jobs, 600–3600 s (p50 ≈ 1028 s) — fewer, multi-GPU training runs

Combining 60% SHORT + 40% LONG creates the convoy-effect workload that
maximises scheduler differentiation: non-SJF schedulers block short jobs
behind long ones; SJF-BSBF and RL-BSBF avoid that.

Arrival times are normalised to a TARGET_SPAN that gives ≈70% cluster
utilisation at k=1.0 on a 16-GPU cluster.
"""

import csv
import json
import random
from datetime import datetime
from collections import defaultdict

# Trace design
N_SHORT = 60          # 1-GPU, 60–500 s
N_LONG  = 40          # 2–8 GPU, 600–3600 s
TARGET_SPAN_S = 30000 # ≈8.3 h  →  ~70% util at k=1.0  (236% at k=0.3)

MODEL_BY_GPU = {
    1: ["cifar10", "ncf", "imagenet"],
    2: ["imagenet", "bert"],
    4: ["bert", "yolov3", "imagenet"],
    8: ["bert", "deepspeech2", "yolov3"],
}

rng = random.Random(42)


def get_time(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")


def parse_duration(j: dict) -> float:
    best = 0.0
    for att in j.get("attempts", []):
        try:
            d = (get_time(att["end_time"]) - get_time(att["start_time"])).total_seconds()
            if d > best:
                best = d
        except Exception:
            pass
    return best


def parse_num_gpus(j: dict) -> int:
    attempts = j.get("attempts", [])
    if not attempts or "detail" not in attempts[-1]:
        return 1
    n = sum(len(d.get("gpus", [])) for d in attempts[-1]["detail"])
    return max(n, 1)


# ── load trace ─────────────────────────────────────────────────────────────
with open("trace-data/cluster_job_log") as f:
    all_jobs = json.load(f)

oct_start = get_time("2017-10-01 00:00:00")
oct_end   = get_time("2017-10-31 23:59:59")

short_pool: list[tuple] = []   # (datetime, ngpu, duration)
long_pool:  list[tuple] = []

for j in all_jobs:
    if j.get("status") != "Pass":
        continue
    if not j.get("attempts"):
        continue
    try:
        sub = get_time(j["submitted_time"])
    except Exception:
        continue
    if not (oct_start <= sub <= oct_end):
        continue

    dur  = parse_duration(j)
    if dur <= 0:
        continue
    ngpu = parse_num_gpus(j)

    if ngpu == 1 and 60 <= dur <= 500:
        short_pool.append((sub, ngpu, dur))
    elif 2 <= ngpu <= 8 and 600 <= dur <= 3600:
        long_pool.append((sub, ngpu, dur))

# ── sample ─────────────────────────────────────────────────────────────────
rng.shuffle(short_pool)
rng.shuffle(long_pool)

selected = short_pool[:N_SHORT] + long_pool[:N_LONG]
selected.sort(key=lambda x: x[0])   # chronological order

# ── normalise arrival times ─────────────────────────────────────────────────
raw_start = selected[0][0].timestamp()
raw_end   = selected[-1][0].timestamp()
raw_span  = max(raw_end - raw_start, 1.0)
scale     = TARGET_SPAN_S / raw_span

rows = []
for sub, ngpu, dur in selected:
    arr = (sub.timestamp() - raw_start) * scale
    rows.append({
        "model_name":      rng.choice(MODEL_BY_GPU[ngpu]),
        "submission_time": round(arr, 2),
        "num_gpus":        ngpu,
        "duration":        round(dur, 2),
    })

# ── write ───────────────────────────────────────────────────────────────────
csv_path = "trace-data/parsed_philly.csv"
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["model_name", "submission_time", "num_gpus", "duration"])
    writer.writeheader()
    writer.writerows(rows)

times     = [r["submission_time"] for r in rows]
durations = sorted(r["duration"] for r in rows)
n         = len(durations)
inter     = sorted(times[i+1] - times[i] for i in range(len(times)-1) if times[i+1] > times[i])
from collections import Counter
gpu_dist  = Counter(r["num_gpus"] for r in rows)

print(f"Saved {len(rows)} jobs  →  {csv_path}")
print(f"Arrival span : {times[-1]/3600:.1f} h   inter-arrival median={inter[len(inter)//2]:.0f}s")
print(f"Duration     : p10={durations[n//10]:.0f}s  p50={durations[n//2]:.0f}s  "
      f"p90={durations[9*n//10]:.0f}s  max={durations[-1]:.0f}s")
print(f"GPU counts   : {dict(sorted(gpu_dist.items()))}")
# approx utilisation at k=1.0
total_gpu_s = sum(r["num_gpus"] * r["duration"] for r in rows)
util_k1 = total_gpu_s / (16 * TARGET_SPAN_S)
print(f"Approx util at k=1.0 : {util_k1*100:.0f}%  "
      f"(k=1.5 → {util_k1/1.5*100:.0f}%,  k=0.3 → {util_k1/0.3*100:.0f}%)")
