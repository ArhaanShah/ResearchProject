"""
Capability-ablation scheduling policies for run_policy_sim (sim/ablation_sim.py).

The ablation ladder (each row a strict capability superset of the one above):

    SJF-BSBF            baseline: SJF by remaining time, greedy fill
    + Deferral (S4)     look-ahead reservation: idle GPUs to clear imminent shorts
    + Preemption (S1)   SRPT: evict longest-remaining running job for a shorter one
    + Both (S1+S4)      deferral + SRPT

Key facts this encodes:
  * Plain backfill (start a smaller job past a blocked head) is ALREADY in the
    baseline — the sim skips non-fitting jobs and starts the next. So S4 is NOT
    plain backfill; it is *deferral*: refusing to start a job that fits in order
    to reserve width for a strictly-shorter job arriving within window W.
  * At W == 0 the deferral policy is byte-for-byte SJF-BSBF (no arrival is
    strictly inside an empty window) — the clean ablation control.

Action tuples returned to the simulator: ("start", job) / ("preempt", running).
"""

from typing import Callable, Dict, List, Tuple

from sim.cluster import PreemptablePool, PreemptableRunningJob

Action = Tuple[str, object]


def _remaining(job: Dict) -> float:
    """Work left for a job: its resumed remaining if preempted, else full duration."""
    return job.get("_remaining", job["duration"])


# ── Shared building blocks ──────────────────────────────────────────────────

def _sjf_start_actions(
    queue: List[Dict],
    pool: PreemptablePool,
    full_trace: List[Dict],
    current_time: float,
    W: float,
) -> List[Action]:
    """
    Walk the queue in SJF (shortest-remaining-first) order and emit a "start"
    for every job that fits — EXCEPT a job that would block a strictly-shorter
    job arriving within the look-ahead window W (that job is deferred: its GPUs
    are held idle). W == 0 disables deferral and recovers pure SJF-BSBF.
    """
    ordered = sorted(queue, key=_remaining)
    virtual_free = pool.available_gpus
    actions: List[Action] = []

    for job in ordered:
        demand = job["gpu_demand"]
        if demand > virtual_free:
            continue  # doesn't fit now; a later, smaller job may still backfill

        if W > 0:
            jt = _remaining(job)
            free_after = virtual_free - demand
            # Strictly-shorter jobs arriving within (current_time, current_time+W].
            blocks_imminent_short = any(
                current_time < f["arrival"] <= current_time + W
                and f["duration"] < jt
                and free_after < f["gpu_demand"]
                for f in full_trace
            )
            if blocks_imminent_short:
                continue  # DEFER: reserve these GPUs for the imminent short job

        actions.append(("start", job))
        virtual_free -= demand

    return actions


def _srpt_preempt_actions(
    queue: List[Dict],
    pool: PreemptablePool,
    current_time: float,
    checkpoint_cost: float,
    max_preempts: int,
) -> List[Action]:
    """
    SRPT preemption: if the shortest waiting job cannot fit, preempt the
    longest-remaining running job(s) whose remaining time strictly exceeds the
    waiting job's remaining (so swapping reduces total flow), until enough GPUs
    are freed. Gated by per-job preempt budget to prevent thrashing.
    """
    waiting = sorted(
        (j for j in queue if j["gpu_demand"] > pool.available_gpus),
        key=_remaining,
    )
    if not waiting:
        return []

    k = waiting[0]
    k_rem = _remaining(k)

    # Running jobs longer than k that still have preempt budget — longest first.
    evictable = [
        r for r in pool.running_jobs
        if (r.finish - current_time) > k_rem + checkpoint_cost
        and r.preempt_count < max_preempts
    ]
    evictable.sort(key=lambda r: r.finish - current_time, reverse=True)

    freed = pool.available_gpus
    chosen: List[PreemptableRunningJob] = []
    for r in evictable:
        if freed >= k["gpu_demand"]:
            break
        chosen.append(r)
        freed += r.job["gpu_demand"]

    if freed >= k["gpu_demand"]:
        return [("preempt", r) for r in chosen]
    return []


# ── The four ablation policies ──────────────────────────────────────────────

def sjf_bsbf_policy(
    queue: List[Dict], pool: PreemptablePool, current_time: float,
    full_trace: List[Dict],
) -> List[Action]:
    """Baseline: SJF by remaining time, greedily start every fitting job."""
    return _sjf_start_actions(queue, pool, full_trace, current_time, W=0.0)


def make_deferral_policy(full_trace: List[Dict], W: float) -> Callable:
    """S4 — look-ahead deferral / reservation. W == 0 ⇒ identical to SJF-BSBF."""
    def policy(queue, pool, current_time, ft):
        return _sjf_start_actions(queue, pool, ft, current_time, W=W)
    return policy


def make_srpt_policy(checkpoint_cost: float = 0.0, max_preempts: int = 3) -> Callable:
    """S1 — SRPT preemption (no deferral)."""
    def policy(queue, pool, current_time, ft):
        starts = _sjf_start_actions(queue, pool, ft, current_time, W=0.0)
        if starts:
            return starts
        return _srpt_preempt_actions(queue, pool, current_time, checkpoint_cost, max_preempts)
    return policy


def make_srpt_backfill_policy(
    full_trace: List[Dict], W: float,
    checkpoint_cost: float = 0.0, max_preempts: int = 3,
) -> Callable:
    """S1 + S4 — deferral for starts, SRPT preemption when nothing can start."""
    def policy(queue, pool, current_time, ft):
        starts = _sjf_start_actions(queue, pool, ft, current_time, W=W)
        if starts:
            return starts
        return _srpt_preempt_actions(queue, pool, current_time, checkpoint_cost, max_preempts)
    return policy
