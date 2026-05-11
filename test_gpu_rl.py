import unittest

from gpu_env.sjf_bsbf import ShareDecision, SoloDecision, _fits_shared_memory
from gpu_env.theorem1 import algorithm2
from gpu_rl import FEATURE_DIM
from gpu_rl.candidate_builder import build_candidates
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.ppo import make_env, run_policy_episode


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
