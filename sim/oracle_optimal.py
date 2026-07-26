"""
Offline optimal oracle — the rigorous upper bound on how much any scheduler can
beat SJF-BSBF on small instances.

``optimal_mean_jct`` computes the *exact* minimum mean JCT over all
non-preemptive schedules that may leave GPUs idle (i.e. deferral is allowed).
Deferral is exactly the capability SJF-BSBF lacks, so this oracle proves and
bounds the S4 headroom. It is a true optimum for the non-preemptive +
deferral class on a flat GPU pool with gang demands and release times.

Method: DFS over event times with cost-to-go memoization. At each event the
search enumerates every feasible subset of ready jobs to start — **including
the empty subset (defer all) and partial subsets (defer some)** — which is what
makes idling/deferral reachable. Tractable to ~8-9 jobs.

Scope note: this is the optimum over the NON-PREEMPTIVE class. It bounds the
non-preemptive levers (SJF-BSBF, Deferral) from below, but a *preemptive* policy
(SRPT) can legitimately go below it — preemption is a strictly larger capability
(RL_STRATEGY.md §2.2 calls it "the single largest lever at high load"). So the
ordering to expect is:
    optimal_nonpreemptive  ≤  Deferral, SJF-BSBF      (proven bound)
    SRPT                   ≤  SJF-BSBF                  (preemption helps)
    SRPT may be < optimal_nonpreemptive                (preemption > deferral)

For full traces (too large for exact search), ``offline_proxy_bound`` returns a
strong achievable heuristic (best SRPT+deferral over a small W grid), labelled
as a near-oracle per RL_STRATEGY.md §6 (not a proven bound).
"""

from functools import lru_cache
from typing import Dict, List, Optional

from sim.cluster import PreemptablePool
from sim.ablation_sim import run_policy_sim
from sim.ablation_policies import make_srpt_backfill_policy

_EPS = 1e-9


def optimal_mean_jct(
    jobs: List[Dict],
    total_gpus: int,
    max_exact_jobs: int = 9,
) -> Optional[float]:
    """
    Exact minimum mean JCT (non-preemptive, deferral-allowed) for a small
    instance. Returns None if the instance exceeds ``max_exact_jobs`` (use
    offline_proxy_bound instead).
    """
    n = len(jobs)
    if n == 0:
        return 0.0
    if n > max_exact_jobs:
        return None

    ids = [j["job_id"] for j in jobs]
    arrival = {j["job_id"]: float(j["arrival"]) for j in jobs}
    dur = {j["job_id"]: float(j["duration"]) for j in jobs}
    demand = {j["job_id"]: int(j["gpu_demand"]) for j in jobs}
    sum_arrivals = sum(arrival.values())

    def feasible_subsets(ready: List[int], free: int):
        """Yield every subset of `ready` whose total demand <= free (incl. empty)."""
        out = [()]
        for jid in ready:
            d = demand[jid]
            out += [s + (jid,) for s in out if _subset_demand(s, demand) + d <= free]
        return out

    # Memoize cost-to-go (min remaining sum of completion times) on the state
    # (t, running, done). Running finish times and t are absolute, so the state
    # fully determines the future.
    @lru_cache(maxsize=None)
    def future_finish_sum(t: float, running: tuple, done: frozenset) -> float:
        if len(done) == n:
            return 0.0

        started = set(done) | {jid for _, jid in running}
        ready = [jid for jid in ids if arrival[jid] <= t + _EPS and jid not in started]
        used = sum(demand[jid] for _, jid in running)
        free = total_gpus - used

        next_arrival = min(
            (arrival[jid] for jid in ids if arrival[jid] > t + _EPS),
            default=float("inf"),
        )

        best = float("inf")
        for subset in feasible_subsets(ready, free):
            new_running = list(running)
            for jid in subset:
                new_running.append((t + dur[jid], jid))
            new_running.sort()
            nr = tuple(new_running)

            next_finish = nr[0][0] if nr else float("inf")
            t_next = min(next_arrival, next_finish)
            if t_next == float("inf"):
                # No future event: idling here is a dead end. Only legal if we
                # actually started something (which creates a finish event).
                continue

            cost_here = 0.0
            new_done = set(done)
            rem = []
            for (f, jid) in nr:
                if f <= t_next + _EPS:
                    cost_here += f
                    new_done.add(jid)
                else:
                    rem.append((f, jid))

            total = cost_here + future_finish_sum(
                t_next, tuple(sorted(rem)), frozenset(new_done)
            )
            if total < best:
                best = total

        return best

    total_finish = future_finish_sum(0.0, (), frozenset())
    # mean JCT = mean(finish - arrival) = (Σ finish − Σ arrival) / n
    return (total_finish - sum_arrivals) / n


def _subset_demand(subset: tuple, demand: Dict[int, int]) -> int:
    return sum(demand[jid] for jid in subset)


def offline_proxy_bound(
    jobs: List[Dict],
    total_gpus: int,
    w_grid: Optional[List[float]] = None,
    checkpoint_cost: float = 0.0,
    max_preempts: int = 3,
) -> Optional[Dict]:
    """
    Strong *achievable* near-oracle for full traces: the best SRPT+deferral
    result over a small look-ahead-window grid. Not a proven lower bound on
    mean JCT — an empirical strong heuristic (RL_STRATEGY.md §6).

    Returns the best metrics dict (by mean_JCT).
    """
    if w_grid is None:
        w_grid = [0.0, 60.0, 300.0, 900.0, 1800.0]

    best = None
    for W in w_grid:
        policy = make_srpt_backfill_policy(
            jobs, W=W, checkpoint_cost=checkpoint_cost, max_preempts=max_preempts
        )
        m = run_policy_sim(
            jobs, PreemptablePool(total_gpus), policy,
            label=f"proxy-W{int(W)}", checkpoint_cost=checkpoint_cost,
        )
        if best is None or m["mean_JCT"] < best["mean_JCT"]:
            best = m
    return best
