import unittest

from compare_pollux import build_rows
from fifo import build_exact_workload, run_pollux
from gpu_env.pollux import pollux_speedup, run_pollux_workload


class TestPollux(unittest.TestCase):
    def test_pollux_completes_tiny_workload(self):
        jobs = build_exact_workload(seed=34, with_poisson_arrivals=True, mean_arrival=71.0, num_jobs=5)
        metrics = run_pollux_workload(jobs, num_servers=4, gpus_per_server=4)
        self.assertEqual(metrics["jobs_finished"], 5)
        self.assertGreater(metrics["avg_jct"], 0.0)
        self.assertGreaterEqual(metrics["makespan"], max(job.arrival_time for job in jobs))

    def test_pollux_never_uses_partial_job_allocations(self):
        jobs = build_exact_workload(seed=34, with_poisson_arrivals=False, num_jobs=10)
        metrics = run_pollux_workload(jobs, num_servers=4, gpus_per_server=4)
        run = metrics["env"]
        job_gpus = {job.job_id: job.num_gpus for job in run.jobs}
        for event in run.allocation_history:
            allocation = event["allocations"]
            self.assertLessEqual(sum(allocation.values()), run.total_gpus)
            for job_id, replicas in allocation.items():
                self.assertIn(replicas, (0, job_gpus[job_id]))

    def test_pollux_speedup_is_monotonic_for_job_replicas(self):
        job = build_exact_workload(seed=7, num_jobs=1)[0]
        values = [pollux_speedup(job, replicas) for replicas in range(1, job.num_gpus + 1)]
        self.assertEqual(values, sorted(values))

    def test_run_pollux_helper_accepts_common_knobs(self):
        metrics = run_pollux(seed=34, num_jobs=5, num_servers=4, gpus_per_server=4, with_poisson_arrivals=False)
        self.assertEqual(metrics["jobs_finished"], 5)

    def test_compare_pollux_skips_missing_rl_checkpoint(self):
        rows, metadata = build_rows(
            seeds=[34],
            num_jobs=5,
            arrival_modes=["immediate"],
            checkpoint="models/gpu_rl/does-not-exist.pt",
        )
        self.assertTrue(metadata["rl_skipped"])
        schedulers = {row["scheduler"] for row in rows}
        self.assertEqual({"fcfs", "sjf_bsbf", "pollux"}, schedulers)


if __name__ == "__main__":
    unittest.main()
