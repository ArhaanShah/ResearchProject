from __future__ import annotations

from typing import Callable, Tuple

from gpu_env.job import DDLJob


def _remaining_iterations(job: DDLJob) -> float:
    return max(0.0, job.num_iters - job.iters_completed)


def compute_pair_jct_with_sub_batches(
    job_a: DDLJob,
    job_b: DDLJob,
    sub_batch_a: int,
    sub_batch_b: int,
    xi_a: float,
    xi_b: float,
    concurrent: bool,
) -> float:
    """
    Average JCT for a two-job pair.

    concurrent=True  : both run simultaneously at their shared iteration rates.
    concurrent=False : sequential baseline — running_job (b) finishes first, then
                       new_job (a) runs solo.  This is the correct counterfactual
                       because b is already executing when a arrives.
    """
    rem_a = _remaining_iterations(job_a)
    rem_b = _remaining_iterations(job_b)

    if concurrent:
        comp_a = rem_a * job_a.get_iteration_time(sub_batch_a, xi_a)
        comp_b = rem_b * job_b.get_iteration_time(sub_batch_b, xi_b)
    else:
        # Sequential: b runs solo to completion, then a runs solo.
        comp_b = rem_b * job_b.t_iter_solo()
        comp_a = comp_b + rem_a * job_a.t_iter_solo()

    return (comp_a + comp_b) / 2.0


def theorem1_with_sub_batches(
    new_job: DDLJob,
    running_job: DDLJob,
    sub_batch_new: int,
    sub_batch_running: int,
    xi_new: float,
    xi_running: float,
) -> Tuple[bool, float]:
    """
    Return (should_share, best_avg_jct).

    Sharing is preferred when the concurrent pair JCT is lower than the
    sequential baseline (wait for running_job to finish, then start new_job).
    """
    jct_concurrent = compute_pair_jct_with_sub_batches(
        new_job, running_job, sub_batch_new, sub_batch_running,
        xi_new, xi_running, concurrent=True,
    )
    jct_sequential = compute_pair_jct_with_sub_batches(
        new_job, running_job, sub_batch_new, sub_batch_running,
        xi_new, xi_running, concurrent=False,
    )
    should_share = jct_concurrent < jct_sequential
    return should_share, min(jct_concurrent, jct_sequential)


def algorithm2(new_job: DDLJob, running_job: DDLJob, xi_lookup: Callable) -> Tuple[bool, int, int, float]:
    """
    Joint search over (new_job sub-batch, running_job sub-batch) in powers of two.
    Returns (should_share, best_new_batch, best_running_batch, best_avg_jct).

    xi is looked up per new_job sub-batch (interference depends on compute
    pressure of the incoming job, not the partner's batch).
    """
    def _pow2_candidates(batch_size: int):
        candidates = []
        b = max(1, int(batch_size) // 2)
        while b >= 1:
            candidates.append(b)
            if b == 1:
                break
            b //= 2
        return candidates

    new_batches     = _pow2_candidates(new_job.batch_size)
    partner_batches = _pow2_candidates(running_job.batch_size)

    best_sf       = False
    best_b        = new_batches[0]
    best_partner_b = partner_batches[0]
    best_jct      = float("inf")

    for nb in new_batches:
        xi_new, xi_running = xi_lookup(new_job, running_job, nb)
        for pb in partner_batches:
            sf, jct = theorem1_with_sub_batches(
                new_job, running_job, nb, pb, xi_new, xi_running,
            )
            if jct < best_jct:
                best_sf        = sf
                best_b         = nb
                best_partner_b = pb
                best_jct       = jct

    return best_sf, best_b, best_partner_b, best_jct
