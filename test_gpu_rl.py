import unittest
import csv
from argparse import Namespace
from pathlib import Path

from gpu_env.sjf_bsbf import ShareDecision, SoloDecision, _fits_shared_memory
from gpu_env.theorem1 import algorithm2
from gpu_rl import FEATURE_DIM
from gpu_rl.candidate_builder import build_candidates
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.ppo import make_env, run_policy_episode
from gpu_rl.train import collect_training_batch, evaluate_policy
from scripts.plot_rl_report import EXPECTED_PLOTS, create_report


class TestGpuRl(unittest.TestCase):
    def test_candidate_actions_are_feasible_and_theorem_safe(self):
        env = make_env(seed=34, num_jobs=10, with_poisson_arrivals=False)
        obs, _, done = env.step({})
        self.assertFalse(done)
        candidates = build_candidates(obs, env.interference_model)
        self.assertGreater(len(candidates), 0)

        saw_solo = False
        for candidate in candidates:
            if candidate.kind == "solo":
                saw_solo = True
                decision = candidate.decision
                self.assertIsInstance(decision, SoloDecision)
                self.assertEqual(len(decision.gpu_ids), obs["job_lookup"][candidate.job_id].num_gpus)
                for gpu_id in decision.gpu_ids:
                    self.assertTrue(obs["cluster"].get_gpu(gpu_id).is_free())
            elif candidate.kind == "share":
                decision = candidate.decision
                self.assertIsInstance(decision, ShareDecision)
                job = obs["job_lookup"][candidate.job_id]
                partner = obs["job_lookup"][decision.partner_job_id]
                should_share, best_batch, partner_batch, _ = algorithm2(job, partner, env.interference_model)
                self.assertTrue(should_share)
                self.assertEqual(decision.batch_size, best_batch)
                self.assertEqual(decision.partner_batch_size, partner_batch)
                self.assertTrue(_fits_shared_memory(job, partner, best_batch, partner_batch))
        self.assertTrue(saw_solo)

    def test_candidate_feature_and_action_ablation_modes(self):
        env = make_env(seed=34, num_jobs=10, with_poisson_arrivals=False)
        obs, _, done = env.step({})
        self.assertFalse(done)

        baseline = build_candidates(obs, env.interference_model, candidate_mode="baseline", feature_mode="baseline")
        expanded = build_candidates(obs, env.interference_model, candidate_mode="expanded", feature_mode="expanded")
        legacy = build_candidates(obs, env.interference_model, candidate_mode="baseline", feature_mode="legacy24")

        self.assertGreaterEqual(len(expanded), len(baseline))
        self.assertEqual(baseline[0].features.shape[0], FEATURE_DIM)
        self.assertEqual(expanded[0].features.shape[0], FEATURE_DIM)
        self.assertEqual(legacy[0].features.shape[0], 24)

    def test_expanded_candidates_do_not_repeat_equivalent_actions(self):
        env = make_env(seed=34, num_jobs=10, with_poisson_arrivals=False)
        obs, _, done = env.step({})
        self.assertFalse(done)
        candidates = build_candidates(obs, env.interference_model, candidate_mode="expanded")
        keys = []
        for candidate in candidates:
            decision = candidate.decision
            if isinstance(decision, SoloDecision):
                keys.append((candidate.kind, candidate.job_id, tuple(decision.gpu_ids)))
            elif isinstance(decision, ShareDecision):
                keys.append(
                    (
                        candidate.kind,
                        candidate.job_id,
                        tuple(decision.gpu_ids),
                        decision.partner_job_id,
                        decision.batch_size,
                        decision.partner_batch_size,
                    )
                )
            else:
                keys.append((candidate.kind, candidate.job_id))
        self.assertEqual(len(keys), len(set(keys)))

    def test_collect_training_batch_uses_multiple_episodes(self):
        args = Namespace(
            num_jobs=5,
            num_servers=4,
            gpus_per_server=4,
            immediate_arrivals=False,
            mean_arrival=71.0,
            reward_scale=1000.0,
            candidate_mode="expanded",
            feature_mode="expanded",
        )
        policy = CandidateActorCritic()
        steps, summaries, seeds = collect_training_batch(
            policy,
            args,
            device=None,
            rng=__import__("random").Random(123),
            episodes_to_collect=2,
        )
        self.assertEqual(len(summaries), 2)
        self.assertEqual(len(seeds), 2)
        self.assertGreater(len(steps), 0)

    def test_validation_metrics_cover_both_arrival_modes(self):
        args = Namespace(
            num_jobs=5,
            num_servers=4,
            gpus_per_server=4,
            mean_arrival=71.0,
            reward_scale=1000.0,
            candidate_mode="expanded",
            feature_mode="expanded",
        )
        policy = CandidateActorCritic()
        summary, rows = evaluate_policy(policy, args, device=None, seeds=[34])
        self.assertIn("eval_immediate_avg_jct_mean", summary)
        self.assertIn("eval_poisson_avg_jct_mean", summary)
        self.assertEqual({row["arrival_mode"] for row in rows}, {"immediate", "poisson"})

    def test_report_plot_script_creates_expected_pngs(self):
        root = Path("results/test_plot_report")
        root.mkdir(parents=True, exist_ok=True)
        metrics = root / "training_metrics.csv"
        with metrics.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "episode",
                    "avg_jct",
                    "entropy",
                    "policy_loss",
                    "value_loss",
                    "eval_avg_jct_mean",
                    "eval_avg_jct_ci95",
                    "eval_makespan_mean",
                    "eval_makespan_ci95",
                    "baseline_fcfs_avg_jct_mean",
                    "baseline_sjf_bsbf_avg_jct_mean",
                    "baseline_pollux_avg_jct_mean",
                    "baseline_sjf_bsbf_makespan_mean",
                    "baseline_pollux_makespan_mean",
                    "improvement_vs_sjf_bsbf_pct",
                ],
            )
            writer.writeheader()
            for episode, jct in [(1, 120.0), (5, 100.0)]:
                writer.writerow(
                    {
                        "episode": episode,
                        "avg_jct": jct + 20.0,
                        "entropy": 0.8,
                        "policy_loss": -0.1,
                        "value_loss": 1.0,
                        "eval_avg_jct_mean": jct,
                        "eval_avg_jct_ci95": 5.0,
                        "eval_makespan_mean": jct * 10.0,
                        "eval_makespan_ci95": 30.0,
                        "baseline_fcfs_avg_jct_mean": 150.0,
                        "baseline_sjf_bsbf_avg_jct_mean": 130.0,
                        "baseline_pollux_avg_jct_mean": 110.0,
                        "baseline_sjf_bsbf_makespan_mean": 1300.0,
                        "baseline_pollux_makespan_mean": 1100.0,
                        "improvement_vs_sjf_bsbf_pct": (130.0 - jct) / 130.0 * 100.0,
                    }
                )
        out = root / "plots"
        outputs = create_report(metrics, out)
        self.assertEqual({path.name for path in outputs}, set(EXPECTED_PLOTS))
        for name in EXPECTED_PLOTS:
            self.assertTrue((out / name).exists())

    def test_policy_rollout_completes_tiny_workload(self):
        policy = CandidateActorCritic()
        _, metrics, _ = run_policy_episode(
            policy,
            seed=123,
            num_jobs=5,
            with_poisson_arrivals=True,
            deterministic=True,
            collect=False,
            max_steps=1000,
        )
        self.assertEqual(metrics["jobs_finished"], 5)


if __name__ == "__main__":
    unittest.main()
