"""
Queue sorting strategies for scheduling:
  - SJF-BSBF  : Shortest Job First (baseline)
  - FIFO      : First-In-First-Out (to show convoy effect)
  - Oracle V1 : Naive — same as SJF (sanity check)
  - Oracle V2 : Lookahead — penalize jobs blocking future high-pressure windows
  - Oracle V3 : Brute-force — optimal ordering for small queues
"""

from itertools import permutations
from typing import Callable, Dict, List


# ── FIFO ─────────────────────────────────────────────────────────────────────

def fifo_sort(queue: List[Dict], current_time: float, full_trace: List[Dict] = None) -> List[Dict]:
    """First-In-First-Out: jobs that arrived earlier go first."""
    return sorted(queue, key=lambda j: j["arrival"])


# ── SJF-BSBF ────────────────────────────────────────────────────────────────

def sjf_sort(queue: List[Dict], current_time: float, full_trace: List[Dict] = None) -> List[Dict]:
    """Sort pending jobs by duration ascending (SJF)."""
    return sorted(queue, key=lambda j: j["duration"])


# ── Oracle V1: Naive (sanity check) ───────────────────────────────────────

def oracle_v1_naive(queue: List[Dict], current_time: float, full_trace: List[Dict] = None) -> List[Dict]:
    """Same as SJF — confirms sim correctness. V1 == SJF means no bugs."""
    return sorted(queue, key=lambda j: j["duration"])


# ── Shared helpers ───────────────────────────────────────────────────────────

def _future_in_window(current_time: float, full_trace: List[Dict], window: float) -> List[Dict]:
    """All jobs arriving within the lookahead window."""
    return [j for j in full_trace
            if current_time < j["arrival"] <= current_time + window]


# ── Oracle V2: Lookahead ───────────────────────────────────────────────────

def make_oracle_v2(
    full_trace: List[Dict],
    lookahead_window: float = 300.0,
    alpha: float = 0.01,
) -> Callable:
    """
    Deprioritize jobs that hold many GPUs when future demand is high.

    alpha: blocking penalty weight (0.001 weak → 0.1 strong).
           The paper uses alpha as a tunable hyperparameter.
    """
    def sort_fn(queue: List[Dict], current_time: float) -> List[Dict]:
        future = _future_in_window(current_time, full_trace, lookahead_window)
        future_gpu_pressure = sum(j["gpu_demand"] for j in future)

        def priority(job: Dict) -> float:
            sjf_term = job["duration"]
            blocking_term = job["gpu_demand"] * future_gpu_pressure
            return sjf_term + alpha * blocking_term

        return sorted(queue, key=priority)

    return sort_fn


# ── Oracle V3: Brute-force (true upper bound) ───────────────────────────────

def make_oracle_v3_bruteforce(
    full_trace: List[Dict],
    max_brute_size: int = 8,
) -> Callable:
    """
    For queue size <= max_brute_size: enumerate all permutations,
    pick the one minimizing estimated weighted JCT.
    Falls back to V2 for larger queues.
    """
    oracle_v2 = make_oracle_v2(full_trace, lookahead_window=300.0, alpha=0.01)

    def _score_ordering(ordered_queue: List[Dict], current_time: float) -> float:
        """
        Sequential simulation: jobs run one after another on a single resource.
        Returns sum of JCTs (lower = better).
        """
        t = current_time
        total_jct = 0.0
        for job in ordered_queue:
            t += job["duration"]
            total_jct += t - job["arrival"]
        return total_jct

    def sort_fn(queue: List[Dict], current_time: float) -> List[Dict]:
        if len(queue) <= max_brute_size:
            best_order = queue
            best_score = float("inf")
            for perm in permutations(queue):
                perm_list = list(perm)
                s = _score_ordering(perm_list, current_time)
                if s < best_score:
                    best_score = s
                    best_order = perm_list
            return best_order
        else:
            return oracle_v2(queue, current_time)

    return sort_fn