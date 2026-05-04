from __future__ import annotations

import math
from typing import Callable, Tuple

from gpu_env.job import DDLJob


def _remaining_iterations(job: DDLJob) -> float:
    return max(0.0, job.num_iters - job.iters_completed)


def compute_pair_jct(job_a: DDLJob, job_b: DDLJob, xi_a: float, xi_b: float, kappa: float) -> float:
    """Compute the average JCT for a two-job pair under a candidate start offset."""
    solo_a = job_a.t_iter_solo()
    solo_b = job_b.t_iter_solo()
    rem_a = _remaining_iterations(job_a)
    rem_b = _remaining_iterations(job_b)

    if kappa <= 0:
        comp_a = rem_a * solo_a * xi_a
        comp_b = rem_b * solo_b * xi_b
        return (comp_a + comp_b) / 2.0

    sequential_a = rem_a * solo_a
    sequential_b = rem_b * solo_b
    comp_b = sequential_b
    comp_a = comp_b + sequential_a
    return (comp_a + comp_b) / 2.0


def compute_pair_jct_with_sub_batches(
    job_a: DDLJob,
    job_b: DDLJob,
    sub_batch_a: int,
    sub_batch_b: int,
    xi_a: float,
    xi_b: float,
    kappa: float,
) -> float:
    rem_a = _remaining_iterations(job_a)
    rem_b = _remaining_iterations(job_b)

    if kappa <= 0:
        comp_a = rem_a * job_a.get_iteration_time(sub_batch_a, xi_a)
        comp_b = rem_b * job_b.get_iteration_time(sub_batch_b, xi_b)
        return (comp_a + comp_b) / 2.0

    sequential_a = rem_a * job_a.t_iter_solo()
    sequential_b = rem_b * job_b.t_iter_solo()
    comp_b = sequential_b
    comp_a = comp_b + sequential_a
    return (comp_a + comp_b) / 2.0


def theorem1(job_a: DDLJob, job_b: DDLJob, xi_a: float, xi_b: float) -> Tuple[bool, float]:
    """Return whether sharing is better than sequential execution for a job pair."""
    jct_concurrent = compute_pair_jct(job_a, job_b, xi_a, xi_b, kappa=0.0)
    jct_sequential = compute_pair_jct(
        job_a,
        job_b,
        xi_a,
        xi_b,
        kappa=job_a.t_iter_solo() * job_a.num_iters,
    )
    return (jct_concurrent <= jct_sequential, min(jct_concurrent, jct_sequential))


def theorem1_with_sub_batches(
    job_a: DDLJob,
    job_b: DDLJob,
    sub_batch_a: int,
    sub_batch_b: int,
    xi_a: float,
    xi_b: float,
) -> Tuple[bool, float]:
    jct_concurrent = compute_pair_jct_with_sub_batches(
        job_a,
        job_b,
        sub_batch_a=sub_batch_a,
        sub_batch_b=sub_batch_b,
        xi_a=xi_a,
        xi_b=xi_b,
        kappa=0.0,
    )
    jct_sequential = compute_pair_jct_with_sub_batches(
        job_a,
        job_b,
        sub_batch_a=sub_batch_a,
        sub_batch_b=sub_batch_b,
        xi_a=xi_a,
        xi_b=xi_b,
        kappa=job_a.t_iter_solo() * job_a.num_iters,
    )
    return (jct_concurrent <= jct_sequential, min(jct_concurrent, jct_sequential))


def algorithm2(new_job: DDLJob, running_job: DDLJob, xi_lookup: Callable) -> Tuple[bool, int, int, float]:
    """Search batch sizes in powers of two and keep the configuration with the best JCT."""
    batch_sizes = []
    batch = max(1, int(new_job.batch_size) // 2)
    while batch >= 1:
        batch_sizes.append(batch)
        if batch == 1:
            break
        batch //= 2

    best_sf = False
    best_b = max(1, int(new_job.batch_size) // 2)
    partner_b = max(1, int(running_job.batch_size) // 2)
    best_partner_b = partner_b
    best_jct = float("inf")

    for candidate_batch in batch_sizes:
        xi_a, xi_b = xi_lookup(new_job, running_job, candidate_batch)
        # BSBF feasibility gate: reject pairings that cannot beat sequential execution.
        if (1.0 / max(xi_a, 1e-9)) + (1.0 / max(xi_b, 1e-9)) <= 1.0:
            continue
        sf, jct = theorem1_with_sub_batches(new_job, running_job, candidate_batch, partner_b, xi_a, xi_b)
        if jct < best_jct:
            best_sf = sf
            best_b = candidate_batch
            best_partner_b = partner_b
            best_jct = jct

    return best_sf, best_b, best_partner_b, best_jct