"""
Trace loader for Oracle test.
Parses raw cluster_job_log JSON into simulation-ready job dicts.
"""

import json
import random
from datetime import datetime
from typing import Dict, List, Optional, Tuple


def _parse_time(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")


def _parse_duration(job: dict) -> float:
    """Return max duration across all attempts (in seconds)."""
    best = 0.0
    for att in job.get("attempts", []):
        try:
            start = _parse_time(att["start_time"])
            end = _parse_time(att["end_time"])
            d = (end - start).total_seconds()
            if d > best:
                best = d
        except Exception:
            pass
    return best


def _parse_num_gpus(job: dict) -> int:
    """Sum GPUs across all containers in the final attempt."""
    attempts = job.get("attempts", [])
    if not attempts or "detail" not in attempts[-1]:
        return 1
    n = sum(len(d.get("gpus", [])) for d in attempts[-1]["detail"])
    return max(n, 1)


def load_philly_trace(
    path: str,
    gpu_demand_filter: Optional[List[int]] = None,
    min_duration: float = 0.0,
    max_duration: Optional[float] = None,
    max_jobs: Optional[int] = None,
    seed: Optional[int] = 42,
    normalize_time: bool = True,
    target_span_s: float = 30000.0,
    short_long_mix: bool = False,
    n_short: int = 60,
    n_long: int = 40,
    arrival_scale: float = 1.0,
) -> List[Dict]:
    """
    Load and parse the Microsoft Philly cluster trace.

    Parameters
    ----------
    path : str
        Path to cluster_job_log JSON file.
    gpu_demand_filter : list of int, optional
        Only keep jobs with these GPU counts (e.g. [1, 4, 8]).
        None = keep all.
    min_duration : float
        Minimum job duration in seconds.
    max_duration : float, optional
        Maximum job duration in seconds.
    max_jobs : int, optional
        Maximum number of jobs to return (for development).
    seed : int, optional
        Random seed for shuffling.
    normalize_time : bool
        If True, scale arrivals so the trace spans target_span_s seconds.
    target_span_s : float
        Target time span in seconds when normalizing.
    short_long_mix : bool
        If True, create a bimodal mix:
        SHORT: 1-GPU, 60-500s jobs
        LONG:  2-8 GPU, 600-3600s jobs
        This gives ~60% short + ~40% long for meaningful contention.
    n_short : int
        Number of short jobs when short_long_mix=True.
    n_long : int
        Number of long jobs when short_long_mix=True.
    arrival_scale : float
        Scale factor for arrival times. > 1.0 compresses the trace
        (jobs arrive more frequently = higher contention).
        E.g. arrival_scale=8.0 makes jobs arrive 8x faster.
        Default 1.0 = original trace timing.
    """
    # ── Load raw JSON ──────────────────────────────────────────────────────
    with open(path) as f:
        all_jobs = json.load(f)

    if short_long_mix:
        # ── Bimodal sampling (original parse_trace.py logic) ────────────────
        short_pool: List[Tuple[datetime, dict]] = []
        long_pool: List[Tuple[datetime, dict]] = []

        for job in all_jobs:
            if job.get("status") != "Pass":
                continue
            if not job.get("attempts"):
                continue
            try:
                sub = _parse_time(job["submitted_time"])
            except Exception:
                continue

            dur = _parse_duration(job)
            if dur <= 0:
                continue

            ngpu = _parse_num_gpus(job)

            if ngpu == 1 and 60 <= dur <= 500:
                short_pool.append((sub, {"ngpu": ngpu, "dur": dur}))
            elif 2 <= ngpu <= 8 and 600 <= dur <= 3600:
                long_pool.append((sub, {"ngpu": ngpu, "dur": dur}))

        rng = random.Random(seed)
        rng.shuffle(short_pool)
        rng.shuffle(long_pool)

        selected = short_pool[:n_short] + long_pool[:n_long]
        selected.sort(key=lambda x: x[0])  # chronological order
    else:
        # ── General filtering ────────────────────────────────────────────────
        parsed_all: List[Tuple[datetime, dict]] = []

        for job in all_jobs:
            if job.get("status") != "Pass":
                continue
            if not job.get("attempts"):
                continue
            try:
                sub = _parse_time(job["submitted_time"])
            except Exception:
                continue

            dur = _parse_duration(job)
            if dur <= 0:
                continue

            ngpu = _parse_num_gpus(job)

            if gpu_demand_filter is not None and ngpu not in gpu_demand_filter:
                continue
            if dur < min_duration:
                continue
            if max_duration is not None and dur > max_duration:
                continue

            parsed_all.append((sub, {"ngpu": ngpu, "dur": dur}))

        if not parsed_all:
            return []

        rng = random.Random(seed)
        rng.shuffle(parsed_all)

        if max_jobs is not None and len(parsed_all) > max_jobs:
            parsed_all = parsed_all[:max_jobs]

        selected = sorted(parsed_all, key=lambda x: x[0])

    if not selected:
        return []

    # ── Normalize time span ─────────────────────────────────────────────────
    t_min = selected[0][0].timestamp()
    t_max = selected[-1][0].timestamp()
    raw_span = max(t_max - t_min, 1.0)
    scale = target_span_s / raw_span if normalize_time else 1.0

    # ── Build job dicts ────────────────────────────────────────────────────
    jobs: List[Dict] = []
    for job_id, (sub, info) in enumerate(selected):
        arr = (sub.timestamp() - t_min) * scale * arrival_scale
        jobs.append({
            "job_id": job_id,
            "arrival": round(arr, 2),
            "duration": round(info["dur"], 2),
            "gpu_demand": info["ngpu"],
        })

    return jobs


def make_synthetic_trace(
    n_jobs: int = 300,
    n_gpus: int = 32,
    target_util: float = 0.80,
    short_dur_range: tuple = (60.0, 300.0),
    long_dur_range: tuple = (600.0, 3000.0),
    short_gpu_range: tuple = (1, 2),
    long_gpu_range: tuple = (4, 8),
    frac_short: float = 0.60,
    seed: int = 42,
    inter_arrival_mean: float = 10.0,
) -> List[Dict]:
    """
    Generate a synthetic trace with controlled load and convoy potential.

    Key knobs that create scheduling differentiation:
    - Short jobs: few GPUs, short duration → SJF wants them first
    - Long jobs: many GPUs, long duration → FIFO puts them first
    - Tight inter_arrival_mean → queue builds up, convoy effect emerges

    Parameters
    ----------
    n_jobs : int
        Total number of jobs.
    n_gpus : int
        Cluster GPU count (used for initial capacity estimate).
    target_util : float
        Target time-averaged cluster utilization (0.0–1.0).
        0.80 = 80% → high queue buildup, strong convoy effect.
    short_dur_range : tuple
        Duration range for short jobs.
    long_dur_range : tuple
        Duration range for long jobs.
    short_gpu_range : tuple
        GPU demand range for short jobs.
    long_gpu_range : tuple
        GPU demand range for long jobs.
    frac_short : float
        Fraction of jobs that are "short" (1-GPU, short duration).
    seed : int
        Random seed.
    inter_arrival_mean : float
        Mean seconds between arrivals.
        Small values (5–20s) create dense arrival bursts.
    """
    rng = random.Random(seed)
    n_short = int(round(n_jobs * frac_short))
    n_long = n_jobs - n_short

    # Compute mean job size to calibrate makespan
    # E[duration * gpus] for short and long pools
    mean_short_gpu_dur = (
        rng.uniform(*short_gpu_range) * rng.uniform(*short_dur_range)
    )
    mean_long_gpu_dur = (
        rng.uniform(*long_gpu_range) * rng.uniform(*long_dur_range)
    )
    mean_gpu_dur = frac_short * mean_short_gpu_dur + (1 - frac_short) * mean_long_gpu_dur

    # Target makespan so that n_jobs * mean_gpu_dur / (n_gpus * makespan) = target_util
    # => makespan = n_jobs * mean_gpu_dur / (n_gpus * target_util)
    makespan_target = (n_jobs * mean_gpu_dur) / (n_gpus * target_util)

    # Build arrival times uniformly over [0, makespan_target]
    arrivals = sorted(rng.uniform(0, makespan_target) for _ in range(n_jobs))

    jobs = []
    job_id = 0

    for arr in arrivals[:n_short]:
        dur = rng.uniform(*short_dur_range)
        gpu = rng.randint(*short_gpu_range)
        jobs.append({"job_id": job_id, "arrival": round(arr, 2),
                     "duration": round(dur, 2), "gpu_demand": gpu})
        job_id += 1

    for arr in arrivals[n_short:]:
        dur = rng.uniform(*long_dur_range)
        gpu = rng.randint(*long_gpu_range)
        jobs.append({"job_id": job_id, "arrival": round(arr, 2),
                     "duration": round(dur, 2), "gpu_demand": gpu})
        job_id += 1

    # Re-sort by arrival (shuffling preserved sort order)
    jobs.sort(key=lambda j: j["arrival"])
    for i, j in enumerate(jobs):
        j["job_id"] = i

    return jobs


def make_bursty_trace(
    n_waves: int = 8,
    large_per_wave: int = 2,
    short_per_wave: int = 12,
    large_dur_range: tuple = (600.0, 1200.0),
    short_dur_range: tuple = (60.0, 200.0),
    large_gpu_range: tuple = (4, 6),
    short_gpu_range: tuple = (1, 2),
    wave_gap: float = 30.0,
    burst_gap: float = 5.0,
    seed: int = 42,
) -> List[Dict]:
    """
    Phased workload optimised to expose deferral/preemption headroom.

    Each wave:
      1. A few large multi-GPU jobs arrive (close together, spacing=burst_gap).
      2. After wave_gap seconds a burst of short 1-GPU jobs arrives.

    SJF-BSBF greedily fills large jobs → short-job burst must wait.
    A look-ahead deferral policy delays large jobs, clears shorts first.
    An SRPT policy preempts large jobs once shorts arrive.

    The inter-wave gap is set so the cluster is still busy when each new
    wave arrives, creating sustained contention.
    """
    rng = random.Random(seed)
    jobs: List[Dict] = []
    t = 0.0
    jid = 0

    for _ in range(n_waves):
        # Phase 1: large multi-GPU jobs
        for _ in range(large_per_wave):
            dur = rng.uniform(*large_dur_range)
            gpu = rng.randint(*large_gpu_range)
            jobs.append({"job_id": jid, "arrival": round(t, 2),
                         "duration": round(dur, 2), "gpu_demand": gpu})
            jid += 1
            t += burst_gap

        # Phase 2: short burst arrives wave_gap seconds after the large cluster
        t += wave_gap
        for _ in range(short_per_wave):
            dur = rng.uniform(*short_dur_range)
            gpu = rng.randint(*short_gpu_range)
            jobs.append({"job_id": jid, "arrival": round(t, 2),
                         "duration": round(dur, 2), "gpu_demand": gpu})
            jid += 1
            t += burst_gap

        # Start the next wave while large jobs from this wave are still running
        t += wave_gap

    jobs.sort(key=lambda j: j["arrival"])
    for i, j in enumerate(jobs):
        j["job_id"] = i
    return jobs


def print_trace_stats(jobs: List[Dict]) -> None:
    """Print summary statistics of a loaded trace."""
    if not jobs:
        print("Empty trace")
        return
    durations = sorted(j["duration"] for j in jobs)
    n = len(durations)
    inter = sorted(
        jobs[i + 1]["arrival"] - jobs[i]["arrival"]
        for i in range(len(jobs) - 1)
    )
    from collections import Counter
    gpu_dist = Counter(j["gpu_demand"] for j in jobs)

    total_gpu_s = sum(j["gpu_demand"] * j["duration"] for j in jobs)
    makespan = max(j["arrival"] + j["duration"] for j in jobs)

    print(f"\n--- Trace Summary ---")
    print(f"Jobs:       {n}")
    print(f"Arrival span: {jobs[-1]['arrival']/3600:.1f}h  "
          f"(inter-arrival median: {inter[len(inter)//2]:.0f}s)")
    print(f"Duration:   p10={durations[n//10]:.0f}s  "
          f"p50={durations[n//2]:.0f}s  "
          f"p90={durations[9*n//10]:.0f}s  "
          f"max={durations[-1]:.0f}s")
    print(f"GPU dist:   {dict(sorted(gpu_dist.items()))}")
    print(f"Total GPU*s: {total_gpu_s:.0f}  "
          f"Approx util @32 GPUs: {total_gpu_s/(32*jobs[-1]['arrival'])*100:.0f}%")