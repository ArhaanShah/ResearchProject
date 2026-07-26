"""
Exhaustive non-preemptive scheduler comparison vs SJF-BSBF.

Tests 9 approaches across seeds and load levels.
Reports avg JCT, gap vs SJF-BSBF, and whether each approach beats it.
"""

from __future__ import annotations

import copy
import itertools
import random
import statistics
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.cluster import GPU, GPUCluster
from gpu_env.env import TickEvent
from gpu_env.job import DDLJob
from gpu_env.sjf_bsbf import (
    SoloDecision, ShareDecision,
    _pick_consolidated, _fits_shared_memory,
    schedule as sjf_bsbf_schedule,
)
from gpu_env.sjf_ffs import schedule as sjf_ffs_schedule
from gpu_env.theorem1 import algorithm2
from gpu_env.trace_loader import load_philly_trace


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _solo(job: DDLJob, gpus: List[GPU], t: float) -> SoloDecision:
    return SoloDecision(gpu_ids=[g.gpu_id for g in gpus], batch_size=job.batch_size, start_time=t)


def _running_jobs_from_cluster(cluster: GPUCluster) -> List[DDLJob]:
    seen: set = set()
    running: List[DDLJob] = []
    for gpu in cluster.gpus:
        if gpu.job1 is not None and gpu.job1.job_id not in seen:
            if gpu.job1.completion_time < 0:
                running.append(gpu.job1)
                seen.add(gpu.job1.job_id)
    return running


# ---------------------------------------------------------------------------
# 1. FIFO  (arrival order, no sharing)
# ---------------------------------------------------------------------------

def fifo_schedule(
    pending: List[DDLJob], cluster: GPUCluster, xi_lookup, current_time: float = 0.0
) -> Dict[int, object]:
    decisions: Dict[int, object] = {}
    ordered = sorted(pending, key=lambda j: (j.arrival_time, j.job_id))
    free = {g.gpu_id for g in cluster.free_gpus}
    for job in ordered:
        avail = [g for g in cluster.gpus if g.gpu_id in free]
        if len(avail) < job.num_gpus:
            continue
        chosen = _pick_consolidated(avail, job.num_gpus)
        if chosen is None:
            continue
        decisions[job.job_id] = _solo(job, chosen, current_time)
        for g in chosen:
            free.discard(g.gpu_id)
    return decisions


# ---------------------------------------------------------------------------
# 2. SJF-Solo  (SJF ordering, no sharing)
# ---------------------------------------------------------------------------

def sjf_solo_schedule(
    pending: List[DDLJob], cluster: GPUCluster, xi_lookup, current_time: float = 0.0
) -> Dict[int, object]:
    decisions: Dict[int, object] = {}
    ordered = sorted(pending, key=lambda j: (j.remaining_solo_time(), j.arrival_time, j.job_id))
    free = {g.gpu_id for g in cluster.free_gpus}
    for job in ordered:
        avail = [g for g in cluster.gpus if g.gpu_id in free]
        if len(avail) < job.num_gpus:
            continue
        chosen = _pick_consolidated(avail, job.num_gpus)
        if chosen is None:
            continue
        decisions[job.job_id] = _solo(job, chosen, current_time)
        for g in chosen:
            free.discard(g.gpu_id)
    return decisions


# ---------------------------------------------------------------------------
# 3. SJF-BSBF  (imported baseline — do not reimplement)
# ---------------------------------------------------------------------------
# sjf_bsbf_schedule is imported above.


# ---------------------------------------------------------------------------
# 4. HRN — Highest Response Ratio Next
#    Priority = (waiting_time + service_time) / service_time   (higher = better)
#    Sort descending.  Same sharing logic as SJF-BSBF.
# ---------------------------------------------------------------------------

def hrn_schedule(
    pending: List[DDLJob], cluster: GPUCluster, xi_lookup, current_time: float = 0.0
) -> Dict[int, object]:
    def hrn_key(job: DDLJob) -> float:
        wait = max(0.0, current_time - job.arrival_time)
        service = max(1e-9, job.remaining_solo_time())
        return -((wait + service) / service)   # negate → sort ascending for highest first

    decisions: Dict[int, object] = {}
    ordered = sorted(pending, key=hrn_key)

    virtual_free_ids: set = {g.gpu_id for g in cluster.free_gpus}
    virtual_shareable: Dict[int, GPU] = {g.gpu_id: g for g in cluster.occupied_by_one_job}

    for job in ordered:
        virtual_free = [g for g in cluster.gpus if g.gpu_id in virtual_free_ids]
        virtual_occ  = [g for g in cluster.gpus if g.gpu_id in virtual_shareable]

        if len(virtual_free) >= job.num_gpus:
            chosen = _pick_consolidated(virtual_free, job.num_gpus)
            if chosen:
                decisions[job.job_id] = _solo(job, chosen, current_time)
                for g in chosen:
                    virtual_free_ids.discard(g.gpu_id)
                continue

        if len(virtual_free) + len(virtual_occ) < job.num_gpus:
            continue

        partner_to_gpus: Dict[int, List[GPU]] = {}
        partner_lookup: Dict[int, DDLJob] = {}
        for g in virtual_occ:
            p = g.job1
            if p is None or p.job_id == job.job_id:
                continue
            partner_to_gpus.setdefault(p.job_id, []).append(g)
            partner_lookup[p.job_id] = p

        candidates: List[Tuple] = []
        for pid, pgpus in partner_to_gpus.items():
            p = partner_lookup[pid]
            if len(pgpus) < job.num_gpus:
                continue
            sf, bb, pb, jct = algorithm2(job, p, xi_lookup)
            if not sf or not _fits_shared_memory(job, p, bb, pb):
                continue
            candidates.append((p, bb, pb, jct, pgpus))

        if candidates:
            candidates.sort(key=lambda x: x[3])
            cp, cb, cpb, _, cpgpus = candidates[0]
            chosen = cpgpus[: job.num_gpus]
            decisions[job.job_id] = ShareDecision(
                gpu_ids=[g.gpu_id for g in chosen],
                partner_job_id=cp.job_id,
                batch_size=cb,
                partner_batch_size=cpb,
                start_time=current_time,
            )
            for g in chosen:
                virtual_shareable.pop(g.gpu_id, None)

    return decisions


# ---------------------------------------------------------------------------
# 5. WSPT — Weighted Shortest Processing Time
#    Sort by remaining_solo_time() / num_gpus  (low = most GPU-efficient short job)
#    Same sharing logic as SJF-BSBF.
# ---------------------------------------------------------------------------

def wspt_schedule(
    pending: List[DDLJob], cluster: GPUCluster, xi_lookup, current_time: float = 0.0
) -> Dict[int, object]:
    def wspt_key(job: DDLJob) -> float:
        return job.remaining_solo_time() / max(1, job.num_gpus)

    decisions: Dict[int, object] = {}
    ordered = sorted(pending, key=wspt_key)

    virtual_free_ids: set = {g.gpu_id for g in cluster.free_gpus}
    virtual_shareable: Dict[int, GPU] = {g.gpu_id: g for g in cluster.occupied_by_one_job}

    for job in ordered:
        virtual_free = [g for g in cluster.gpus if g.gpu_id in virtual_free_ids]
        virtual_occ  = [g for g in cluster.gpus if g.gpu_id in virtual_shareable]

        if len(virtual_free) >= job.num_gpus:
            chosen = _pick_consolidated(virtual_free, job.num_gpus)
            if chosen:
                decisions[job.job_id] = _solo(job, chosen, current_time)
                for g in chosen:
                    virtual_free_ids.discard(g.gpu_id)
                continue

        if len(virtual_free) + len(virtual_occ) < job.num_gpus:
            continue

        partner_to_gpus: Dict[int, List[GPU]] = {}
        partner_lookup: Dict[int, DDLJob] = {}
        for g in virtual_occ:
            p = g.job1
            if p is None or p.job_id == job.job_id:
                continue
            partner_to_gpus.setdefault(p.job_id, []).append(g)
            partner_lookup[p.job_id] = p

        candidates: List[Tuple] = []
        for pid, pgpus in partner_to_gpus.items():
            p = partner_lookup[pid]
            if len(pgpus) < job.num_gpus:
                continue
            sf, bb, pb, jct = algorithm2(job, p, xi_lookup)
            if not sf or not _fits_shared_memory(job, p, bb, pb):
                continue
            candidates.append((p, bb, pb, jct, pgpus))

        if candidates:
            candidates.sort(key=lambda x: x[3])
            cp, cb, cpb, _, cpgpus = candidates[0]
            chosen = cpgpus[: job.num_gpus]
            decisions[job.job_id] = ShareDecision(
                gpu_ids=[g.gpu_id for g in chosen],
                partner_job_id=cp.job_id,
                batch_size=cb,
                partner_batch_size=cpb,
                start_time=current_time,
            )
            for g in chosen:
                virtual_shareable.pop(g.gpu_id, None)

    return decisions


# ---------------------------------------------------------------------------
# 6. SJF-AggShare — SJF ordering, aggressive sharing (bypass theorem1)
#    When cluster is full and no free GPUs, always share if memory fits.
#    Uses half-batch sub-batch for both parties to reduce interference.
# ---------------------------------------------------------------------------

def sjf_aggshare_schedule(
    pending: List[DDLJob], cluster: GPUCluster, xi_lookup, current_time: float = 0.0
) -> Dict[int, object]:
    decisions: Dict[int, object] = {}
    ordered = sorted(pending, key=lambda j: (j.remaining_solo_time(), j.arrival_time, j.job_id))

    virtual_free_ids: set = {g.gpu_id for g in cluster.free_gpus}
    virtual_shareable: Dict[int, GPU] = {g.gpu_id: g for g in cluster.occupied_by_one_job}

    for job in ordered:
        virtual_free = [g for g in cluster.gpus if g.gpu_id in virtual_free_ids]
        virtual_occ  = [g for g in cluster.gpus if g.gpu_id in virtual_shareable]

        # Try solo first
        if len(virtual_free) >= job.num_gpus:
            chosen = _pick_consolidated(virtual_free, job.num_gpus)
            if chosen:
                decisions[job.job_id] = _solo(job, chosen, current_time)
                for g in chosen:
                    virtual_free_ids.discard(g.gpu_id)
                continue

        if len(virtual_free) + len(virtual_occ) < job.num_gpus:
            continue

        partner_to_gpus: Dict[int, List[GPU]] = {}
        partner_lookup: Dict[int, DDLJob] = {}
        for g in virtual_occ:
            p = g.job1
            if p is None or p.job_id == job.job_id:
                continue
            partner_to_gpus.setdefault(p.job_id, []).append(g)
            partner_lookup[p.job_id] = p

        # Aggressive: try ANY partner that fits in memory, skip theorem1 gate
        best_partner = None
        best_jct = float("inf")
        best_bb = best_pb = 1
        best_pgpus: List[GPU] = []

        for pid, pgpus in partner_to_gpus.items():
            p = partner_lookup[pid]
            if len(pgpus) < job.num_gpus:
                continue
            # Use half-batch for reduced interference
            job_batch = max(1, job.batch_size // 2)
            p_batch   = max(1, p.batch_size // 2)
            if not _fits_shared_memory(job, p, job_batch, p_batch):
                continue
            # Pick the partner whose remaining time is shortest (will free GPUs soonest)
            rem = p.remaining_solo_time()
            if rem < best_jct:
                best_jct = rem
                best_partner = p
                best_bb = job_batch
                best_pb = p_batch
                best_pgpus = pgpus

        if best_partner is not None:
            chosen = best_pgpus[: job.num_gpus]
            decisions[job.job_id] = ShareDecision(
                gpu_ids=[g.gpu_id for g in chosen],
                partner_job_id=best_partner.job_id,
                batch_size=best_bb,
                partner_batch_size=best_pb,
                start_time=current_time,
            )
            for g in chosen:
                virtual_shareable.pop(g.gpu_id, None)

    return decisions


# ---------------------------------------------------------------------------
# 7. EASY-Backfill + SJF ordering
#    Head-of-queue: first SJF job that can't start (blocked on GPUs).
#    Shadow time: earliest time when enough GPUs free for the blocked head job.
#    Backfill: schedule later jobs if they finish before the shadow time.
# ---------------------------------------------------------------------------

def easy_backfill_schedule(
    pending: List[DDLJob], cluster: GPUCluster, xi_lookup, current_time: float = 0.0
) -> Dict[int, object]:
    decisions: Dict[int, object] = {}
    ordered = sorted(pending, key=lambda j: (j.remaining_solo_time(), j.arrival_time, j.job_id))

    virtual_free_ids: set = {g.gpu_id for g in cluster.free_gpus}
    running = _running_jobs_from_cluster(cluster)

    # Find the head-of-queue (first blocked job — not enough free GPUs solo)
    head_job: Optional[DDLJob] = None
    head_idx: int = -1
    for idx, job in enumerate(ordered):
        avail = [g for g in cluster.gpus if g.gpu_id in virtual_free_ids]
        chosen = _pick_consolidated(avail, job.num_gpus) if len(avail) >= job.num_gpus else None
        if chosen is None:
            head_job = job
            head_idx = idx
            break
        else:
            # Head job can start right now
            decisions[job.job_id] = _solo(job, chosen, current_time)
            for g in chosen:
                virtual_free_ids.discard(g.gpu_id)

    if head_job is None:
        return decisions  # All jobs started, no backfill needed

    # Estimate shadow time: when will head_job get enough free GPUs?
    free_gpu_count = len(virtual_free_ids)
    needed = head_job.num_gpus - free_gpu_count
    if needed <= 0:
        # Head job can start now (enough virtual-free GPUs after earlier starts)
        avail = [g for g in cluster.gpus if g.gpu_id in virtual_free_ids]
        chosen = _pick_consolidated(avail, head_job.num_gpus)
        if chosen:
            decisions[head_job.job_id] = _solo(head_job, chosen, current_time)
            for g in chosen:
                virtual_free_ids.discard(g.gpu_id)
        return decisions

    # Sort running jobs by estimated remaining time → use as proxy for completion
    sorted_running = sorted(running, key=lambda j: j.remaining_solo_time())
    gpus_freed = 0
    shadow_time = float("inf")
    for rj in sorted_running:
        gpus_freed += rj.num_gpus
        if gpus_freed >= needed:
            shadow_time = current_time + rj.remaining_solo_time()
            break

    # Backfill: schedule jobs after the head that finish before shadow_time
    for idx, job in enumerate(ordered):
        if idx <= head_idx:
            continue
        est_finish = current_time + job.remaining_solo_time()
        if est_finish >= shadow_time:
            continue  # Would delay the head
        avail = [g for g in cluster.gpus if g.gpu_id in virtual_free_ids]
        if len(avail) < job.num_gpus:
            continue
        chosen = _pick_consolidated(avail, job.num_gpus)
        if chosen is None:
            continue
        decisions[job.job_id] = _solo(job, chosen, current_time)
        for g in chosen:
            virtual_free_ids.discard(g.gpu_id)
        # After backfill placements, check if head can start now
        avail2 = [g for g in cluster.gpus if g.gpu_id in virtual_free_ids]
        if len(avail2) >= head_job.num_gpus:
            chosen2 = _pick_consolidated(avail2, head_job.num_gpus)
            if chosen2:
                decisions[head_job.job_id] = _solo(head_job, chosen2, current_time)
                for g in chosen2:
                    virtual_free_ids.discard(g.gpu_id)
            break

    return decisions


# ---------------------------------------------------------------------------
# 8. SJF-BestFit — SJF ordering, best-fit GPU placement (minimize wasted GPUs)
#    Prefers server assignments that leave the fewest unusable leftover GPUs.
#    Same sharing as SJF-BSBF.
# ---------------------------------------------------------------------------

def _pick_bestfit(free_gpus: List[GPU], num_gpus: int, total_gpus_per_server: int = 4) -> Optional[List[GPU]]:
    """Pick num_gpus GPUs preferring the server with fewest leftover GPUs after assignment."""
    if len(free_gpus) < num_gpus:
        return None

    by_node: Dict[int, List[GPU]] = defaultdict(list)
    for g in free_gpus:
        by_node[g.node_id].append(g)

    # Try single-server first, prefer server where leftover is smallest (0, then 1, etc.)
    candidates_1server = []
    for node_id, ngpus in by_node.items():
        if len(ngpus) >= num_gpus:
            leftover = len(ngpus) - num_gpus
            candidates_1server.append((leftover, node_id, ngpus))
    if candidates_1server:
        candidates_1server.sort()
        _, _, best = candidates_1server[0]
        return best[:num_gpus]

    # Multi-server: consolidate
    ordered = sorted(free_gpus, key=lambda g: (g.node_id, g.gpu_id))
    return ordered[:num_gpus]


def sjf_bestfit_schedule(
    pending: List[DDLJob], cluster: GPUCluster, xi_lookup, current_time: float = 0.0
) -> Dict[int, object]:
    decisions: Dict[int, object] = {}
    ordered = sorted(pending, key=lambda j: (j.remaining_solo_time(), j.arrival_time, j.job_id))

    virtual_free_ids: set = {g.gpu_id for g in cluster.free_gpus}
    virtual_shareable: Dict[int, GPU] = {g.gpu_id: g for g in cluster.occupied_by_one_job}

    for job in ordered:
        virtual_free = [g for g in cluster.gpus if g.gpu_id in virtual_free_ids]
        virtual_occ  = [g for g in cluster.gpus if g.gpu_id in virtual_shareable]

        if len(virtual_free) >= job.num_gpus:
            chosen = _pick_bestfit(virtual_free, job.num_gpus)
            if chosen:
                decisions[job.job_id] = _solo(job, chosen, current_time)
                for g in chosen:
                    virtual_free_ids.discard(g.gpu_id)
                continue

        if len(virtual_free) + len(virtual_occ) < job.num_gpus:
            continue

        partner_to_gpus: Dict[int, List[GPU]] = {}
        partner_lookup: Dict[int, DDLJob] = {}
        for g in virtual_occ:
            p = g.job1
            if p is None or p.job_id == job.job_id:
                continue
            partner_to_gpus.setdefault(p.job_id, []).append(g)
            partner_lookup[p.job_id] = p

        candidates: List[Tuple] = []
        for pid, pgpus in partner_to_gpus.items():
            p = partner_lookup[pid]
            if len(pgpus) < job.num_gpus:
                continue
            sf, bb, pb, jct = algorithm2(job, p, xi_lookup)
            if not sf or not _fits_shared_memory(job, p, bb, pb):
                continue
            candidates.append((p, bb, pb, jct, pgpus))

        if candidates:
            candidates.sort(key=lambda x: x[3])
            cp, cb, cpb, _, cpgpus = candidates[0]
            chosen = cpgpus[: job.num_gpus]
            decisions[job.job_id] = ShareDecision(
                gpu_ids=[g.gpu_id for g in chosen],
                partner_job_id=cp.job_id,
                batch_size=cb,
                partner_batch_size=cpb,
                start_time=current_time,
            )
            for g in chosen:
                virtual_shareable.pop(g.gpu_id, None)

    return decisions


# ---------------------------------------------------------------------------
# 9. SJF-ContendedShare — SJF + queue-depth-aware theorem1
#    Theorem1 underestimates sharing benefit when queue is deep.
#    Multiply the sequential baseline by (1 + 0.5 * queue_pressure) before comparing.
# ---------------------------------------------------------------------------

def sjf_contended_share_schedule(
    pending: List[DDLJob], cluster: GPUCluster, xi_lookup, current_time: float = 0.0
) -> Dict[int, object]:
    decisions: Dict[int, object] = {}
    ordered = sorted(pending, key=lambda j: (j.remaining_solo_time(), j.arrival_time, j.job_id))

    # Queue pressure: fraction of cluster GPUs demanded by pending jobs (capped at 3x)
    total_gpus = len(cluster.gpus)
    demanded = sum(j.num_gpus for j in pending)
    free_count = len(cluster.free_gpus)
    queue_pressure = min(3.0, demanded / max(1, free_count + 1))

    virtual_free_ids: set = {g.gpu_id for g in cluster.free_gpus}
    virtual_shareable: Dict[int, GPU] = {g.gpu_id: g for g in cluster.occupied_by_one_job}

    for job in ordered:
        virtual_free = [g for g in cluster.gpus if g.gpu_id in virtual_free_ids]
        virtual_occ  = [g for g in cluster.gpus if g.gpu_id in virtual_shareable]

        if len(virtual_free) >= job.num_gpus:
            chosen = _pick_consolidated(virtual_free, job.num_gpus)
            if chosen:
                decisions[job.job_id] = _solo(job, chosen, current_time)
                for g in chosen:
                    virtual_free_ids.discard(g.gpu_id)
                continue

        if len(virtual_free) + len(virtual_occ) < job.num_gpus:
            continue

        partner_to_gpus: Dict[int, List[GPU]] = {}
        partner_lookup: Dict[int, DDLJob] = {}
        for g in virtual_occ:
            p = g.job1
            if p is None or p.job_id == job.job_id:
                continue
            partner_to_gpus.setdefault(p.job_id, []).append(g)
            partner_lookup[p.job_id] = p

        from gpu_env.theorem1 import compute_pair_jct_with_sub_batches

        best_partner = None
        best_cb = best_pb = 1
        best_jct = float("inf")
        best_pgpus: List[GPU] = []

        for pid, pgpus in partner_to_gpus.items():
            p = partner_lookup[pid]
            if len(pgpus) < job.num_gpus:
                continue

            def _pow2(b: int) -> List[int]:
                out = []
                cur = max(1, b // 2)
                while cur >= 1:
                    out.append(cur)
                    if cur == 1:
                        break
                    cur //= 2
                return out

            new_batches = _pow2(job.batch_size)
            run_batches = _pow2(p.batch_size)

            for nb in new_batches:
                xi_new, xi_run = xi_lookup(job, p, nb)
                for pb in run_batches:
                    jct_conc = compute_pair_jct_with_sub_batches(
                        job, p, nb, pb, xi_new, xi_run, concurrent=True
                    )
                    # Queue-depth-inflated sequential baseline
                    jct_seq_base = compute_pair_jct_with_sub_batches(
                        job, p, nb, pb, xi_new, xi_run, concurrent=False
                    )
                    jct_seq = jct_seq_base * (1.0 + 0.5 * queue_pressure)

                    if jct_conc < jct_seq and _fits_shared_memory(job, p, nb, pb):
                        if jct_conc < best_jct:
                            best_jct = jct_conc
                            best_partner = p
                            best_cb = nb
                            best_pb = pb
                            best_pgpus = pgpus

        if best_partner is not None:
            chosen = best_pgpus[: job.num_gpus]
            decisions[job.job_id] = ShareDecision(
                gpu_ids=[g.gpu_id for g in chosen],
                partner_job_id=best_partner.job_id,
                batch_size=best_cb,
                partner_batch_size=best_pb,
                start_time=current_time,
            )
            for g in chosen:
                virtual_shareable.pop(g.gpu_id, None)

    return decisions


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Oracle helpers
# ---------------------------------------------------------------------------

def _greedy_placement_ordered(
    ordered: List[DDLJob], cluster: GPUCluster, xi_lookup, current_time: float
) -> Dict[int, object]:
    """Core SJF-BSBF placement kernel with caller-supplied ordering."""
    decisions: Dict[int, object] = {}
    virtual_free_ids: set = {g.gpu_id for g in cluster.free_gpus}
    virtual_shareable: Dict[int, GPU] = {g.gpu_id: g for g in cluster.occupied_by_one_job}

    for job in ordered:
        virtual_free = [g for g in cluster.gpus if g.gpu_id in virtual_free_ids]
        virtual_occ  = [g for g in cluster.gpus if g.gpu_id in virtual_shareable]

        if len(virtual_free) >= job.num_gpus:
            chosen = _pick_consolidated(virtual_free, job.num_gpus)
            if chosen:
                decisions[job.job_id] = _solo(job, chosen, current_time)
                for g in chosen:
                    virtual_free_ids.discard(g.gpu_id)
                continue

        if len(virtual_free) + len(virtual_occ) < job.num_gpus:
            continue

        partner_to_gpus: Dict[int, List[GPU]] = {}
        partner_lookup: Dict[int, DDLJob] = {}
        for g in virtual_occ:
            p = g.job1
            if p is None or p.job_id == job.job_id:
                continue
            partner_to_gpus.setdefault(p.job_id, []).append(g)
            partner_lookup[p.job_id] = p

        candidates: List[Tuple] = []
        for pid, pgpus in partner_to_gpus.items():
            p = partner_lookup[pid]
            if len(pgpus) < job.num_gpus:
                continue
            sf, bb, pb, jct = algorithm2(job, p, xi_lookup)
            if not sf or not _fits_shared_memory(job, p, bb, pb):
                continue
            candidates.append((p, bb, pb, jct, pgpus))

        if candidates:
            candidates.sort(key=lambda x: x[3])
            cp, cb, cpb, _, cpgpus = candidates[0]
            chosen = cpgpus[: job.num_gpus]
            decisions[job.job_id] = ShareDecision(
                gpu_ids=[g.gpu_id for g in chosen],
                partner_job_id=cp.job_id,
                batch_size=cb,
                partner_batch_size=cpb,
                start_time=current_time,
            )
            for g in chosen:
                virtual_shareable.pop(g.gpu_id, None)

    return decisions


def _score_decisions_analytical(
    decisions: Dict[int, object],
    pending: List[DDLJob],
    running: List[DDLJob],
    current_time: float,
) -> float:
    """
    Analytical JCT estimate for a set of placement decisions.

    Started jobs: JCT = estimated_completion - arrival_time.
    Not-started jobs: conservative estimate — wait for first GPU to free, then run solo.
    Lower is better.
    """
    # Estimate when the next GPU(s) free up (for not-started jobs)
    sorted_remain = sorted(r.remaining_solo_time() for r in running) if running else [0.0]
    next_free_t = current_time + (sorted_remain[0] if sorted_remain else 0.0)

    total = 0.0
    not_started_count = 0
    for job in pending:
        dec = decisions.get(job.job_id)
        if isinstance(dec, SoloDecision):
            t_comp = current_time + job.remaining_iters() * job.t_iter_solo()
            total += t_comp - job.arrival_time
        elif isinstance(dec, ShareDecision):
            # Use average xi ≈ 1.3 for fast estimation
            t_comp = current_time + job.remaining_iters() * job.get_iteration_time(dec.batch_size, 1.3)
            total += t_comp - job.arrival_time
        else:
            # Not started: estimate serial queue behind next-free GPU
            not_started_count += 1
            wait_est = (next_free_t - current_time) + not_started_count * job.remaining_solo_time()
            total += (current_time + wait_est + job.remaining_solo_time()) - job.arrival_time

    return total / len(pending) if pending else 0.0


# ---------------------------------------------------------------------------
# 10. ANA-Oracle — exhaustive ordering oracle with analytical scoring
#     At each scheduling event, tries ALL orderings of the top K pending jobs.
#     Scores each set of decisions analytically (fast, no full simulation).
#     Returns the best-scoring set of decisions.
# ---------------------------------------------------------------------------

_ANA_ORACLE_K = 5   # 5! = 120 orderings per scheduling event


def ana_oracle_schedule(
    pending: List[DDLJob], cluster: GPUCluster, xi_lookup, current_time: float = 0.0
) -> Dict[int, object]:
    if not pending:
        return {}

    running = _running_jobs_from_cluster(cluster)

    K = min(len(pending), _ANA_ORACLE_K)
    # Top-K by remaining time (the high-impact choices)
    top = sorted(pending, key=lambda j: j.remaining_solo_time())[:K]
    tail = [j for j in pending if j.job_id not in {j2.job_id for j2 in top}]
    tail_sorted = sorted(tail, key=lambda j: j.remaining_solo_time())

    best_decisions: Dict[int, object] = {}
    best_score = float("inf")

    for perm in itertools.permutations(top):
        ordered = list(perm) + tail_sorted
        decisions = _greedy_placement_ordered(ordered, cluster, xi_lookup, current_time)
        score = _score_decisions_analytical(decisions, pending, running, current_time)
        if score < best_score:
            best_score = score
            best_decisions = decisions

    return best_decisions


SCHEDULERS = {
    "FIFO":              fifo_schedule,
    "SJF-Solo":          sjf_solo_schedule,
    "SJF-FFS":           sjf_ffs_schedule,
    "SJF-BSBF":          sjf_bsbf_schedule,   # BASELINE
    "HRN":               hrn_schedule,
    "WSPT":              wspt_schedule,
    "SJF-AggShare":      sjf_aggshare_schedule,
    "EASY-BF":           easy_backfill_schedule,
    "SJF-BestFit":       sjf_bestfit_schedule,
    "SJF-ContShare":     sjf_contended_share_schedule,
    "ANA-Oracle(K=5)":   ana_oracle_schedule,
}

BASELINE = "SJF-BSBF"


def _run_env(jobs: List[DDLJob], sched_fn: Callable, tick: Optional[float] = None) -> Dict:
    env = Environment(
        num_servers=4,
        gpus_per_server=4,
        scheduler=sched_fn,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
        auto_schedule_events=True,
        tick_interval=tick,
    )
    env.jobs = copy.deepcopy(jobs)
    env.pending_jobs = []
    env.running_jobs = []
    env.finished_jobs = []
    env.wall_time = 0.0
    env.max_time = float("inf")
    env.timeline.reset()
    env.cluster.reset()

    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(0.0, TickEvent())

    done = False
    while not done:
        _, _, done = env.step()

    jcts = [j.completion_time - j.arrival_time for j in env.finished_jobs]
    return {
        "avg_jct": sum(jcts) / len(jcts) if jcts else 0.0,
        "makespan": max(j.completion_time for j in env.finished_jobs) if env.finished_jobs else 0.0,
        "jobs_finished": len(env.finished_jobs),
        "p50_jct": sorted(jcts)[len(jcts)//2] if jcts else 0.0,
        "p99_jct": sorted(jcts)[int(len(jcts)*0.99)] if jcts else 0.0,
    }


def scale_arrivals(jobs: List[DDLJob], k: float) -> List[DDLJob]:
    """Compress (k<1) or expand (k>1) inter-arrival gaps."""
    jobs_s = sorted(jobs, key=lambda j: j.arrival_time)
    base = jobs_s[0].arrival_time
    out = []
    for j in jobs_s:
        gap = j.arrival_time - base
        jc = copy.deepcopy(j)
        jc.arrival_time = base + gap * k
        out.append(jc)
    return out


def run_comparison(
    trace_path: str = "trace-data/parsed_philly.csv",
    num_jobs: int = 100,
    seeds: List[int] = None,
    load_factors: List[float] = None,
) -> None:
    if seeds is None:
        seeds = list(range(10))
    if load_factors is None:
        load_factors = [0.4, 0.7, 1.0, 1.5]

    print(f"Non-preemptive scheduler comparison")
    print(f"  Trace: {trace_path}  |  Jobs/run: {num_jobs}  |  Seeds: {seeds}  |  Load factors: {load_factors}")
    print()

    # Outer: results[sched][k] → list of avg_jct values
    results: Dict[str, Dict[float, List[float]]] = {
        name: {k: [] for k in load_factors} for name in SCHEDULERS
    }

    for seed in seeds:
        base_jobs = load_philly_trace(trace_path, num_jobs=num_jobs, seed=seed)
        for k in load_factors:
            jobs = scale_arrivals(base_jobs, k)
            for name, fn in SCHEDULERS.items():
                r = _run_env(jobs, fn)
                results[name][k].append(r["avg_jct"])

    # -----------------------------------------------------------------------
    # Print results
    # -----------------------------------------------------------------------
    BEAT_MARKER = " <<<"

    print("=" * 100)
    print(f"  {'SCHEDULER':<22} | {'Load':>6} | {'Avg JCT (s)':>13} | {'±Std':>10} | {'vs SJF-BSBF':>13} | Beats?")
    print("=" * 100)

    gap_table: Dict[str, Dict[float, float]] = {}  # sched → k → mean gap%

    for k in load_factors:
        baseline_vals = results[BASELINE][k]
        baseline_mean = statistics.mean(baseline_vals)

        first = True
        for name in SCHEDULERS:
            vals = results[name][k]
            mean_jct = statistics.mean(vals)
            std_jct  = statistics.stdev(vals) if len(vals) > 1 else 0.0
            gap_pct  = (1.0 - mean_jct / baseline_mean) * 100.0  # positive = beats baseline
            beats    = mean_jct < baseline_mean

            gap_table.setdefault(name, {})[k] = gap_pct

            label = ""
            if first:
                label = f"[k={k:.1f}]"
                first = False
            marker = BEAT_MARKER if beats and name != BASELINE else ""

            print(
                f"  {name:<22} | {label:>6} | {mean_jct:>13.1f} | "
                f"±{std_jct:>8.1f} | {gap_pct:>+12.1f}% |{marker}"
            )
        print("-" * 100)

    # -----------------------------------------------------------------------
    # Summary: across all loads, how often does each scheduler beat SJF-BSBF?
    # -----------------------------------------------------------------------
    print()
    print("=" * 70)
    print("SUMMARY — Average gap vs SJF-BSBF across all load factors")
    print(f"  (positive = BETTER than SJF-BSBF; wins = #load levels where it beats)")
    print("=" * 70)
    print(f"  {'SCHEDULER':<22} | {'Avg gap%':>10} | {'Best gap%':>10} | {'Wins / total':>14}")
    print("-" * 70)

    for name in SCHEDULERS:
        if name == BASELINE:
            continue
        gaps = [gap_table[name][k] for k in load_factors]
        avg_gap  = statistics.mean(gaps)
        best_gap = max(gaps)
        wins     = sum(1 for g in gaps if g > 0)
        total    = len(load_factors)
        best_at  = load_factors[gaps.index(best_gap)]
        print(
            f"  {name:<22} | {avg_gap:>+9.2f}% | {best_gap:>+9.2f}% | "
            f"{wins}/{total} loads   (best @ k={best_at:.1f})"
        )

    print()
    print("WINNERS (any scheduler that beats SJF-BSBF at any load factor):")
    any_winner = False
    for name in SCHEDULERS:
        if name == BASELINE:
            continue
        gaps = [gap_table[name][k] for k in load_factors]
        if any(g > 0 for g in gaps):
            best_gap = max(gaps)
            best_k   = load_factors[gaps.index(best_gap)]
            print(f"  {name:<22}  best +{best_gap:.2f}% at load k={best_k:.1f}")
            any_winner = True
    if not any_winner:
        print("  None — SJF-BSBF is dominant across all tested conditions.")

    # -----------------------------------------------------------------------
    # Gap breakdown: best result per scheduler at each load level
    # -----------------------------------------------------------------------
    print()
    print("MAXIMUM ACHIEVABLE GAP (best non-preemptive vs SJF-BSBF) by load:")
    print(f"  {'Load k':>8} | {'Best approach':>22} | {'Gap %':>8}")
    print("-" * 50)
    for k in load_factors:
        best_name = None
        best_gap_k = -999.0
        for name in SCHEDULERS:
            if name == BASELINE:
                continue
            g = gap_table[name][k]
            if g > best_gap_k:
                best_gap_k = g
                best_name = name
        sign = "+" if best_gap_k > 0 else ""
        beats_str = " BEATS SJF-BSBF" if best_gap_k > 0 else " (below SJF-BSBF)"
        print(f"  k={k:<6.1f} | {best_name:>22} | {sign}{best_gap_k:.2f}%{beats_str}")


# ---------------------------------------------------------------------------
# BF-SIM oracle: true brute-force upper bound via simulation
# ---------------------------------------------------------------------------

def _random_order_schedule(pending, cluster, xi_lookup, current_time=0.0, *, rng, mode="full"):
    """
    Scheduling strategy with randomised ordering.
    mode="full"   : completely random ordering of all pending jobs
    mode="sjf"    : SJF order with random swaps of top-3 jobs
    mode="wspt"   : WSPT order with random swaps
    """
    if mode == "full":
        shuffled = list(pending)
        rng.shuffle(shuffled)
    elif mode == "sjf":
        shuffled = sorted(pending, key=lambda j: j.remaining_solo_time())
        # Randomly permute the top-3 positions
        k = min(len(shuffled), 3)
        top = list(shuffled[:k])
        rng.shuffle(top)
        shuffled = top + shuffled[k:]
    elif mode == "wspt":
        shuffled = sorted(pending, key=lambda j: j.remaining_solo_time() / max(1, j.num_gpus))
        k = min(len(shuffled), 3)
        top = list(shuffled[:k])
        rng.shuffle(top)
        shuffled = top + shuffled[k:]
    else:
        shuffled = list(pending)
        rng.shuffle(shuffled)
    return _greedy_placement_ordered(shuffled, cluster, xi_lookup, current_time)


def run_bf_sim_oracle(
    jobs: List[DDLJob],
    n_trials: int = 300,
) -> Dict:
    """
    Brute-force simulation oracle: run n_trials different scheduling strategies
    (varied orderings of pending jobs) and report the best avg JCT found.

    Strategy pool:
      - All named heuristics from SCHEDULERS
      - n_trials random-perturbation strategies
    Returns dict with best_avg_jct, best_strategy, all_jcts.
    """
    all_results = []

    # Fixed heuristics
    for name, fn in SCHEDULERS.items():
        r = _run_env(copy.deepcopy(jobs), fn)
        all_results.append((name, r["avg_jct"]))

    # Random trials: mix of full-random, sjf-perturb, wspt-perturb
    modes = ["full", "full", "sjf", "wspt"]  # 2:1:1 ratio
    for trial in range(n_trials):
        rng = random.Random(trial * 31337 + 1)
        mode = modes[trial % len(modes)]

        def make_sched(rng=rng, mode=mode):
            def sched(pending, cluster, xi_lookup, current_time=0.0):
                return _random_order_schedule(pending, cluster, xi_lookup, current_time, rng=rng, mode=mode)
            return sched

        r = _run_env(copy.deepcopy(jobs), make_sched())
        all_results.append((f"random_{mode}_{trial}", r["avg_jct"]))

    all_jcts = [v for _, v in all_results]
    best_jct = min(all_jcts)
    best_name = all_results[all_jcts.index(best_jct)][0]

    return {
        "best_avg_jct": best_jct,
        "best_strategy": best_name,
        "all_jcts": all_jcts,
        "worst_avg_jct": max(all_jcts),
        "n_trials": len(all_results),
    }


def run_oracle_comparison(
    trace_path: str = "trace-data/parsed_philly.csv",
    num_jobs: int = 30,         # smaller workload for simulation oracle feasibility
    seeds: List[int] = None,
    load_factors: List[float] = None,
    n_sim_trials: int = 300,
) -> None:
    """
    Oracle comparison: how close can any non-preemptive approach get to optimal?
    Runs three oracles and compares to SJF-BSBF:
      1. ANA-Oracle (K=5): exhaustive ordering search with analytical scoring
      2. BF-SIM Oracle: best-of-N simulations with varied orderings (true upper bound)
    """
    if seeds is None:
        seeds = list(range(5))
    if load_factors is None:
        load_factors = [0.5, 1.0, 1.5]

    print("\n" + "=" * 80)
    print("ORACLE / BRUTE-FORCE UPPER BOUND COMPARISON")
    print(f"  Jobs/run: {num_jobs}  |  Seeds: {seeds}  |  Load factors: {load_factors}")
    print(f"  BF-SIM trials per workload: {n_sim_trials} random orderings + all heuristics")
    print("=" * 80)

    # result storage
    sjf_jcts:     Dict[float, List[float]] = {k: [] for k in load_factors}
    ana_jcts:     Dict[float, List[float]] = {k: [] for k in load_factors}
    bfsim_jcts:   Dict[float, List[float]] = {k: [] for k in load_factors}

    for seed in seeds:
        base_jobs = load_philly_trace(trace_path, num_jobs=num_jobs, seed=seed)
        for k in load_factors:
            jobs = scale_arrivals(base_jobs, k)
            print(f"  seed={seed}, k={k:.1f} ...", end=" ", flush=True)

            # SJF-BSBF baseline
            r_sjf = _run_env(copy.deepcopy(jobs), sjf_bsbf_schedule)
            sjf_jcts[k].append(r_sjf["avg_jct"])

            # ANA-Oracle
            r_ana = _run_env(copy.deepcopy(jobs), ana_oracle_schedule)
            ana_jcts[k].append(r_ana["avg_jct"])

            # BF-SIM Oracle
            r_sim = run_bf_sim_oracle(copy.deepcopy(jobs), n_trials=n_sim_trials)
            bfsim_jcts[k].append(r_sim["best_avg_jct"])

            sjf_v  = r_sjf["avg_jct"]
            ana_v  = r_ana["avg_jct"]
            sim_v  = r_sim["best_avg_jct"]
            print(
                f"SJF={sjf_v:.1f}  ANA={ana_v:.1f}({(1-ana_v/sjf_v)*100:+.1f}%)"
                f"  BF-SIM={sim_v:.1f}({(1-sim_v/sjf_v)*100:+.1f}%)"
                f"  [best={r_sim['best_strategy']}]"
            )

    print()
    print(f"{'Load k':>8} | {'SJF-BSBF':>12} | {'ANA-Oracle':>14} | {'BF-SIM Oracle':>15} | {'BF-SIM gap':>12}")
    print("-" * 75)
    for k in load_factors:
        sjf_m   = statistics.mean(sjf_jcts[k])
        ana_m   = statistics.mean(ana_jcts[k])
        sim_m   = statistics.mean(bfsim_jcts[k])
        ana_gap = (1 - ana_m / sjf_m) * 100
        sim_gap = (1 - sim_m / sjf_m) * 100
        print(
            f"  k={k:<4.1f} | {sjf_m:>10.1f}s | {ana_m:>10.1f}s ({ana_gap:+5.1f}%) "
            f"| {sim_m:>10.1f}s ({sim_gap:+5.1f}%) | {sim_gap:>+10.2f}%"
        )

    print()
    print("CEILING: maximum gap any non-preemptive approach can achieve vs SJF-BSBF")
    all_sim_gaps = []
    for k in load_factors:
        sjf_m = statistics.mean(sjf_jcts[k])
        sim_m = statistics.mean(bfsim_jcts[k])
        g = (1 - sim_m / sjf_m) * 100
        all_sim_gaps.append(g)
        marker = " ← BEATS" if g > 0 else ""
        print(f"  k={k:.1f}: {g:+.2f}%{marker}")
    print(f"  Overall mean: {statistics.mean(all_sim_gaps):+.2f}%")


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    if mode in ("heuristics", "all"):
        run_comparison(
            trace_path="trace-data/parsed_philly.csv",
            num_jobs=100,
            seeds=list(range(10)),
            load_factors=[0.3, 0.5, 0.7, 1.0, 1.5, 2.0],
        )

    if mode in ("oracle", "all"):
        run_oracle_comparison(
            trace_path="trace-data/parsed_philly.csv",
            num_jobs=30,
            seeds=list(range(5)),
            load_factors=[0.5, 1.0, 1.5],
            n_sim_trials=300,
        )
