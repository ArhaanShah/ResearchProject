"""
Policy-driven discrete-event simulator for the capability ablation.

Unlike sim.simulator.run_simulation (which takes a pure sort_fn and *greedily*
allocates every fitting job), this engine hands full allocation control to a
``policy``. The policy may therefore:

  * leave GPUs idle on purpose      → enables look-ahead DEFERRAL / backfill (S4)
  * preempt a running job           → enables SRPT preemption (S1)

This is the structural difference that lets a scheduler beat SJF-BSBF: pure
reordering cannot (Oracle-V3 == SJF), but idling and preemption can.

Policy interface
----------------
    policy(queue, pool, current_time, full_trace) -> List[Action]

where each Action is a tuple:
    ("start",   job_dict)               # start/resume this queued job now
    ("preempt", running_job_object)     # evict this PreemptableRunningJob now

The policy is polled repeatedly at the same timestamp until it returns no
actions (so several placements/preemptions can happen at one instant), then the
clock advances to the next event.
"""

from typing import Callable, Dict, List, Tuple

import numpy as np

from sim.cluster import PreemptablePool, PreemptableRunningJob

Action = Tuple[str, object]
Policy = Callable[[List[Dict], PreemptablePool, float, List[Dict]], List[Action]]


def run_policy_sim(
    jobs: List[Dict],
    pool: PreemptablePool,
    policy: Policy,
    label: str = "",
    checkpoint_cost: float = 0.0,
) -> Dict:
    """
    Run a policy-driven simulation and return JCT metrics + makespan + #preempts.

    Parameters
    ----------
    jobs : list of dicts with keys job_id, arrival, duration, gpu_demand
    pool : PreemptablePool
    policy : see module docstring
    label : string for logging
    checkpoint_cost : seconds added back to a job's remaining work each time it
        is preempted (models checkpoint/restart overhead).

    Returns
    -------
    metrics dict: mean_JCT, median_JCT, p95_JCT, p99_JCT, max_JCT, std_JCT,
                  n_jobs, makespan, n_preempts, label.
    """
    pool.reset()
    # Work on copies so the caller's job dicts (and our scratch keys) stay clean.
    jobs = [dict(j) for j in sorted(jobs, key=lambda j: j["arrival"])]
    for j in jobs:
        j.pop("_remaining", None)
        j.pop("_preempt_count", None)
    full_trace = jobs

    n_jobs = len(jobs)
    job_ptr = 0
    queue: List[Dict] = []
    completions: Dict[int, float] = {}   # job_id -> completion time
    arrivals: Dict[int, float] = {j["job_id"]: j["arrival"] for j in jobs}
    n_preempts = 0
    current_time = 0.0

    # Safety valve against a misbehaving policy that loops at one timestamp.
    MAX_ACTIONS_PER_TICK = 100_000

    while job_ptr < n_jobs or queue or pool.running_jobs:
        # ── Next event: an arrival or the earliest running-job finish ──
        next_arrival = jobs[job_ptr]["arrival"] if job_ptr < n_jobs else float("inf")
        next_finish = (
            min(r.finish for r in pool.running_jobs)
            if pool.running_jobs
            else float("inf")
        )
        current_time = min(next_arrival, next_finish)
        if current_time == float("inf"):
            break  # nothing left to do (shouldn't happen given the while guard)

        # ── Release finished jobs ──
        for r in pool.release_finished(current_time):
            completions[r.job["job_id"]] = r.finish

        # ── Admit newly arrived jobs ──
        while job_ptr < n_jobs and jobs[job_ptr]["arrival"] <= current_time + 1e-9:
            queue.append(jobs[job_ptr])
            job_ptr += 1

        # ── Let the policy act until it has nothing more to do at this time ──
        for _ in range(MAX_ACTIONS_PER_TICK):
            actions = policy(queue, pool, current_time, full_trace)
            if not actions:
                break

            did_something = False
            for kind, target in actions:
                if kind == "preempt":
                    running: PreemptableRunningJob = target  # type: ignore[assignment]
                    if running not in pool.running_jobs:
                        continue
                    job = pool.preempt(running, current_time, checkpoint_cost)
                    n_preempts += 1
                    queue.append(job)
                    did_something = True
                elif kind == "start":
                    job: Dict = target  # type: ignore[assignment]
                    if job not in queue:
                        continue
                    if not pool.can_fit(job):
                        continue
                    remaining = job.get("_remaining", None)
                    pool.allocate(job, current_time, remaining=remaining)
                    queue.remove(job)
                    did_something = True
                else:
                    raise ValueError(f"Unknown action kind: {kind!r}")

            if not did_something:
                # Policy returned only no-op/invalid actions — avoid infinite loop.
                break

    return _metrics(completions, arrivals, label, n_preempts)


def _metrics(
    completions: Dict[int, float],
    arrivals: Dict[int, float],
    label: str,
    n_preempts: int,
) -> Dict:
    jcts = np.array([completions[jid] - arrivals[jid] for jid in completions])
    makespan = max(completions.values()) if completions else 0.0
    return {
        "label": label,
        "n_jobs": int(len(jcts)),
        "mean_JCT": float(np.mean(jcts)),
        "median_JCT": float(np.percentile(jcts, 50)),
        "p95_JCT": float(np.percentile(jcts, 95)),
        "p99_JCT": float(np.percentile(jcts, 99)),
        "max_JCT": float(np.max(jcts)),
        "std_JCT": float(np.std(jcts)),
        "makespan": float(makespan),
        "n_preempts": int(n_preempts),
    }
