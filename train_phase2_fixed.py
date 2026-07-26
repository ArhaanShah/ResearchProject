import copy
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.env import TickEvent
from gpu_env.job import DDLJob
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_rl import FEATURE_DIM
from gpu_rl.policy import CandidateActorCritic
from gpu_rl.rollout import run_episode
from gpu_rl.ppo import compute_returns_advantages, RolloutStep

from train_final_rl import dict_to_job, load_json_jobs, sjf_bsbf_baseline


EVAL_XIS = [0.8, 1.0, 1.2, 1.5, 1.8, 2.2]
TARGET_IMPROVEMENT = 10.0  # percent over SJF-BSBF


def scale_jobs_load(jobs: List[DDLJob], xi: float) -> List[DDLJob]:
    compression = 1.0 / max(0.1, xi)
    scaled = copy.deepcopy(jobs)
    for j in scaled:
        j.arrival_time *= compression
    return scaled


def make_env(jobs: List[DDLJob]) -> Environment:
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=None,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs), auto_schedule_events=False,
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
    env.timeline.push(180.0, TickEvent())
    return env


def sjf_per_job_jcts(jobs: List[DDLJob]) -> Dict[int, float]:
    """Run SJF-BSBF to completion and return {job_id: jct} for each job."""
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=sjf_bsbf_schedule,
        interference_model=PaperMeasuredInterference(), num_jobs=len(jobs),
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(180.0, TickEvent())
    done = False
    while not done:
        _, _, done = env.step()
    return {j.job_id: j.completion_time - j.arrival_time for j in env.finished_jobs}


def sjf_bsbf_distribution(jobs: List[DDLJob]) -> List[float]:
    """Run SJF-BSBF to completion and return sorted JCT array for percentile computation."""
    env = Environment(
        num_servers=4, gpus_per_server=4, scheduler=sjf_bsbf_schedule,
        interference_model=PaperMeasuredInterference(), num_jobs=len(jobs),
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))
    env.timeline.push(180.0, TickEvent())
    done = False
    while not done:
        _, _, done = env.step()
    jcts = sorted([j.completion_time - j.arrival_time for j in env.finished_jobs])
    return jcts


def _percentile(arr: List[float], p: float) -> float:
    """Compute p-th percentile of sorted array."""
    if not arr:
        return 0.0
    idx = int(np.ceil(p / 100.0 * len(arr))) - 1
    idx = max(0, min(idx, len(arr) - 1))
    return arr[idx]


def pad_batch(mats, device):
    B = len(mats)
    L = max(m.shape[0] for m in mats)
    Fdim = mats[0].shape[1]
    feats = torch.zeros(B, L, Fdim, dtype=torch.float32)
    mask = torch.zeros(B, L, dtype=torch.bool)
    for i, m in enumerate(mats):
        n = m.shape[0]
        feats[i, :n] = torch.as_tensor(m, dtype=torch.float32)
        mask[i, :n] = True
    return feats.to(device), mask.to(device)


def clipped_value_loss(values, returns, old_values, clip_eps=0.2):
    values_clipped = old_values + torch.clamp(values - old_values, -clip_eps, clip_eps)
    loss_unclipped = (values - returns) ** 2
    loss_clipped   = (values_clipped - returns) ** 2
    return 0.5 * torch.max(loss_unclipped, loss_clipped).mean()


def ppo_update_batched(
    policy, optimizer_actor, optimizer_critic, steps: List[RolloutStep], device,
    clip_ratio: float = 0.1, entropy_coef: float = 0.02,
    train_epochs: int = 4, critic_update_multiplier: int = 2,
    gamma: float = 1.0, gae_lambda: float = 0.95,
    minibatch: int = 128, max_grad_norm_actor: float = 0.5, max_grad_norm_critic: float = 1.0,
):
    if not steps:
        return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0,
                "entropy": 0.0, "adv_std": 0.0, "val_std": 0.0,
                "explained_var": 0.0, "active_actions": 0.0}

    targets     = compute_returns_advantages(steps, gamma=gamma, gae_lambda=gae_lambda)
    old_logp    = torch.as_tensor([s.log_prob for s in steps], dtype=torch.float32, device=device)
    old_vals    = torch.as_tensor([s.value    for s in steps], dtype=torch.float32, device=device)
    returns     = torch.as_tensor(targets["returns"],    dtype=torch.float32, device=device)
    advs        = torch.as_tensor(targets["advantages"], dtype=torch.float32, device=device)
    actions     = torch.as_tensor([s.action for s in steps], dtype=torch.long, device=device)
    mats        = [s.features for s in steps]

    n = len(steps)
    metrics = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0,
               "entropy": 0.0, "adv_std": 0.0, "val_std": 0.0,
               "explained_var": 0.0, "active_actions": 0.0}
    first_batch = True
    v_loss = torch.tensor(0.0, device=device)

    for _ in range(train_epochs):
        order = torch.randperm(n)
        for start in range(0, n, minibatch):
            mb = order[start:start + minibatch].tolist()
            feats, mask = pad_batch([mats[i] for i in mb], device)
            logits, values = policy.forward_batch(feats, mask)
            logp_all = torch.log_softmax(logits, dim=1)
            a        = actions[mb]
            logp     = logp_all.gather(1, a.view(-1, 1)).squeeze(1)
            probs    = logp_all.exp()
            entropy  = -(probs * logp_all.masked_fill(~mask, 0.0)).sum(dim=1).mean()

            top_mass = (probs > 0.05).float().masked_fill(~mask, 0.0).sum(dim=1).mean()
            metrics["active_actions"] = float(top_mass.item())

            ratio   = torch.exp(logp - old_logp[mb])
            clipped = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio)
            adv_mb  = advs[mb]

            if first_batch:
                ret_var = returns[mb].var().item()
                val_var = (returns[mb] - values).var().item()
                metrics["adv_std"]       = adv_mb.std().item()
                metrics["val_std"]       = values.std().item()
                metrics["explained_var"] = 1.0 - (val_var / (ret_var + 1e-8))
                first_batch = False

            if len(adv_mb) > 1:
                adv_mb = (adv_mb - adv_mb.mean()) / (adv_mb.std() + 1e-8)

            policy_loss = -torch.min(ratio * adv_mb, clipped * adv_mb).mean()
            loss_actor  = policy_loss - entropy_coef * entropy

            if optimizer_actor is not None:
                optimizer_actor.zero_grad()
                loss_actor.backward()
                torch.nn.utils.clip_grad_norm_(policy.encoder.parameters(), max_grad_norm_actor)
                torch.nn.utils.clip_grad_norm_(policy.input.parameters(), max_grad_norm_actor)
                torch.nn.utils.clip_grad_norm_(policy.actor.parameters(), max_grad_norm_actor)
                optimizer_actor.step()

            for _c in range(critic_update_multiplier):
                _, values_curr = policy.forward_batch(feats, mask)
                v_loss = clipped_value_loss(values_curr, returns[mb], old_vals[mb], clip_eps=0.2)
                optimizer_critic.zero_grad()
                v_loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.critic.parameters(), max_grad_norm_critic)
                optimizer_critic.step()

            metrics["loss"]         = float(loss_actor.item())
            metrics["policy_loss"]  = float(policy_loss.item())
            metrics["value_loss"]   = float(v_loss.item())
            metrics["entropy"]      = float(entropy.item())

    return metrics


def evaluate_all_loads(policy, val_jobs, device) -> Dict[str, float]:
    """Evaluate at each load point in EVAL_XIS and return per-xi avg/p95/p99 dJCT."""
    policy.eval()
    results: Dict[str, float] = {}
    for xi in EVAL_XIS:
        jobs = scale_jobs_load(val_jobs, xi)
        sjf_jcts = sjf_bsbf_distribution(jobs)
        _, summ, eval_env = run_episode(
            policy, make_env(jobs), deterministic=True, collect=False, device=device,
        )
        rl_jcts = sorted([j.completion_time - j.arrival_time for j in eval_env.finished_jobs]) if summ["jobs_finished"] > 0 else []

        if sjf_jcts and len(sjf_jcts) > 0:
            sjf_avg = sum(sjf_jcts) / len(sjf_jcts)
            rl_avg = summ["avg_jct"]
            avg_djct = (1 - rl_avg / sjf_avg) * 100

            sjf_p95 = _percentile(sjf_jcts, 95)
            rl_p95 = _percentile(rl_jcts, 95) if rl_jcts else 0.0
            p95_djct = (1 - rl_p95 / sjf_p95) * 100 if sjf_p95 > 0 else 0.0

            sjf_p99 = _percentile(sjf_jcts, 99)
            rl_p99 = _percentile(rl_jcts, 99) if rl_jcts else 0.0
            p99_djct = (1 - rl_p99 / sjf_p99) * 100 if sjf_p99 > 0 else 0.0
        else:
            avg_djct = p95_djct = p99_djct = 0.0

        results[f"xi={xi:.1f}_avg"] = avg_djct
        results[f"xi={xi:.1f}_p95"] = p95_djct
        results[f"xi={xi:.1f}_p99"] = p99_djct

    avg_vals = [v for k, v in results.items() if "_avg" in k]
    p95_vals = [v for k, v in results.items() if "_p95" in k]
    p99_vals = [v for k, v in results.items() if "_p99" in k]
    results["mean_avg"] = float(np.mean(avg_vals)) if avg_vals else 0.0
    results["mean_p95"] = float(np.mean(p95_vals)) if p95_vals else 0.0
    results["mean_p99"] = float(np.mean(p99_vals)) if p99_vals else 0.0
    results["min_avg"] = float(np.min(avg_vals)) if avg_vals else 0.0
    results["min_p95"] = float(np.min(p95_vals)) if p95_vals else 0.0
    results["min_p99"] = float(np.min(p99_vals)) if p99_vals else 0.0
    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    windows  = load_json_jobs("trace-data/philly_windows_50_100.json")
    with open("trace-data/philly_eval_240.json", "r") as f:
        val_jobs = [dict_to_job(j) for j in json.load(f)]

    policy = CandidateActorCritic(feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4).to(device)

    # --- Load checkpoint ---
    # NOTE: Critic is ALWAYS re-initialized because we switched reward mode.
    # Try warm-start from bc_tail_init.pt first, then fall back to existing best.
    best_path = Path("models/gpu_rl/ppo_phase2_fixed_best.pt")
    warm_start_path = Path("models/gpu_rl/bc_tail_init.pt")

    def _reinit_critic(model):
        for layer in model.critic.modules():
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()

    if warm_start_path.exists():
        print(f"Loading warm-start from {warm_start_path} (critic re-initialized for tail-weighted reward)")
        ckpt = torch.load(str(warm_start_path), map_location=device)
        state_dict = ckpt.get("model_state_dict", ckpt)
        policy.load_state_dict(state_dict, strict=True)
        _reinit_critic(policy)
    elif best_path.exists():
        print(f"Loading actor/transformer from {best_path} (critic re-initialized)")
        ckpt = torch.load(str(best_path), map_location=device)
        state_dict = ckpt.get("model_state_dict", ckpt)
        policy.load_state_dict(state_dict, strict=True)
        _reinit_critic(policy)
    else:
        print("No checkpoint found, training from scratch (will use random init).")
    start_ep  = 0
    best_p99_djct = float("-inf")
    AVG_CONSTRAINT = -2.0  # min_avg must be >= this to save checkpoint

    # --- Optimizers created ONCE, before the training loop ---
    transformer_params = list(policy.encoder.parameters()) + list(policy.input.parameters())
    optimizer_actor  = torch.optim.Adam([
        {"params": policy.actor.parameters(),  "lr": 1e-5},
        {"params": transformer_params,          "lr": 5e-6},
    ])
    optimizer_critic = torch.optim.Adam(policy.critic.parameters(), lr=1e-3)

    rewards_history: List[float] = []
    ep_count   = start_ep
    batch_size = 10
    max_episodes = 1500
    # Critic-warmup episodes: only train the critic (actor frozen) to avoid
    # wrong policy updates from noisy advantages during the first few batches.
    CRITIC_WARMUP_EPS = 50

    print(f"Starting PPO from ep {ep_count} → target {max_episodes} | "
          f"batch={batch_size} | xi curriculum: 40%[0.8-1.2] 35%[1.2-1.8] 25%[1.8-2.5]")

    # Initial evaluation to know where we stand
    print("\n--- Initial evaluation ---")
    init_res = evaluate_all_loads(policy, val_jobs, device)
    for k, v in init_res.items():
        print(f"  {k}: {v:+.1f}%")
    best_p99_djct = max(best_p99_djct, init_res["min_p99"])

    while ep_count < max_episodes:
        batch_steps: List[RolloutStep] = []
        policy.eval()

        for _ in range(batch_size):
            w = random.choice(windows)
            r = random.random()
            if r < 0.40:
                xi = random.uniform(0.8, 1.2)
            elif r < 0.75:
                xi = random.uniform(1.2, 1.8)
            else:
                xi = random.uniform(1.8, 2.5)

            jobs = scale_jobs_load(w, xi)

            # Run SJF-BSBF once to get per-job JCTs as the reward baseline
            sjf_jcts = sjf_per_job_jcts(jobs)

            steps, _, _ = run_episode(
                policy, make_env(jobs),
                deterministic=False, collect=True,
                sjf_job_jcts=sjf_jcts,
                reward_mode="tail",
                device=device,
            )
            batch_steps.extend(steps)
            rewards_history.append(sum(s.reward for s in steps))
            ep_count += 1

        policy.train()
        warmup = ep_count <= CRITIC_WARMUP_EPS
        metrics = ppo_update_batched(
            policy,
            None if warmup else optimizer_actor,  # freeze actor during warmup
            optimizer_critic,
            batch_steps, device,
            train_epochs=8 if warmup else 4,
            critic_update_multiplier=3 if warmup else 2,
            clip_ratio=0.1, entropy_coef=0.05,
            gamma=1.0, gae_lambda=0.95,
            max_grad_norm_actor=0.3, max_grad_norm_critic=1.0,
        )

        if ep_count % 10 == 0:
            res = evaluate_all_loads(policy, val_jobs, device)
            mean_reward = float(np.mean(rewards_history[-10:]))
            min_avg = res["min_avg"]
            min_p99 = res["min_p99"]
            mean_p99 = res["mean_p99"]

            load_str = " | ".join(f"{k.split('_')[1]}:{v:+.1f}" for k, v in res.items()
                                  if "_avg" in k)
            print(f"[ep {ep_count:4d}] rwd={mean_reward:.3f} | "
                  f"ev={metrics['explained_var']:.3f} | "
                  f"ent={metrics['entropy']:.4f} | "
                  f"min_avg={min_avg:+.1f}% min_p99={min_p99:+.1f}% | "
                  f"{load_str}")

            # Save best checkpoint: maximize min_p99, subject to min_avg >= AVG_CONSTRAINT
            if min_avg >= AVG_CONSTRAINT and min_p99 > best_p99_djct:
                best_p99_djct = min_p99
                torch.save({
                    "model_state_dict": policy.state_dict(),
                    "episode": ep_count,
                    "best_p99_djct": best_p99_djct,
                    "best_avg_djct": min_avg,
                }, str(best_path))
                print(f"  *** NEW BEST: min_p99={best_p99_djct:+.1f}% min_avg={min_avg:+.1f}% at ep {ep_count} ***")

            with open("ppo_phase2_fixed_rewards.json", "w") as f:
                json.dump(rewards_history, f)

            # Done when min_p99 >= TARGET_IMPROVEMENT and min_avg >= AVG_CONSTRAINT
            if min_p99 >= TARGET_IMPROVEMENT and min_avg >= AVG_CONSTRAINT:
                print(f"\n*** TARGET REACHED: min_p99={min_p99:+.1f}% min_avg={min_avg:+.1f}% at ep {ep_count} ***")
                break

    # --- Final evaluation ---
    print("\n--- Final evaluation ---")
    # Load best checkpoint for final report
    if best_path.exists():
        ckpt = torch.load(str(best_path), map_location=device)
        policy.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    res = evaluate_all_loads(policy, val_jobs, device)
    for k, v in res.items():
        print(f"  {k}: {v:+.1f}%")


if __name__ == "__main__":
    main()
