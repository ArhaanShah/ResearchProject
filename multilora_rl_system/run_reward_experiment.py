"""
Run N=8 uniform workload for both schedulers with per-step reward logging.
Produces reward_log_rr.json and reward_log_rl.json.
"""
import sys, os, time, json, torch, argparse
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from gpu_rl.policy import CandidateActorCritic
from gpu_rl import FEATURE_DIM
from dataset_utils import get_gsm8k_subset, create_job_batches
from reward_utils import compute_rewards
from model_utils import setup_multi_lora_model


def load_rl_agent(device):
    for name in ["ppo_phase2_fixed_best.pt", "srpt_preemptive_best.pt"]:
        p = Path(f"../models/gpu_rl/{name}")
        if p.exists():
            ckpt = torch.load(p, map_location=device, weights_only=False)
            policy = CandidateActorCritic(
                feature_dim=FEATURE_DIM, hidden_dim=128,
                num_layers=4, dropout=0.0, architecture="residual"
            ).to(device)
            sd = ckpt.get("model_state_dict", ckpt)
            policy.load_state_dict(sd)
            policy.eval()
            print(f"Loaded RL agent from {p}")
            return policy
    print("No RL checkpoint found — RL scheduler will fall back to round-robin")
    return None


def extract_features(jobs_state, device, num_servers=1):
    features = torch.zeros(len(jobs_state), FEATURE_DIM)
    for i, s in enumerate(jobs_state):
        if s["completed"]:
            features[i] = -1.0
            continue
        features[i, 0] = 1.0 / (num_servers * 4)
        features[i, 1] = float(s["total_steps"]) / 1000.0
        features[i, 2] = float(s["steps_done"]) / 1000.0
        features[i, 3] = 1.0
    return features.to(device)


def run(scheduler: str, num_jobs: int = 8, steps_per_job: int = 8, batch_size: int = 2):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*60}")
    print(f"Scheduler: {scheduler.upper()}  |  N={num_jobs}  |  steps={steps_per_job}")
    print(f"{'='*60}")

    rl_agent = load_rl_agent(device) if scheduler == "rl" else None

    tokenizer, shared_model, ref_model = setup_multi_lora_model(num_jobs=num_jobs, device=device)

    from ppo_components import MultiLoraPPOManager
    ppo_manager = MultiLoraPPOManager(shared_model, ref_model, tokenizer,
                                      num_jobs=num_jobs, device=device)

    total_samples = num_jobs * steps_per_job * batch_size
    dataset = get_gsm8k_subset(tokenizer, num_samples=total_samples)

    jobs_state, job_queues = [], []
    offset = 0
    for i in range(num_jobs):
        n = steps_per_job * batch_size
        data = dataset.select(range(offset, offset + n))
        offset += n
        job_queues.append(create_job_batches(data, batch_size=batch_size))
        jobs_state.append({
            "id": i, "total_steps": steps_per_job, "steps_done": 0,
            "completed": False, "arrival_time": time.time(),
            "completion_time": None, "job_type": "uniform",
        })

    reward_log = []   # [{global_step, job_id, mean_reward, scheduler}]
    event_log  = []
    rr_cursor  = 0
    global_step = 0

    while not all(j["completed"] for j in jobs_state):
        mask = torch.tensor([not j["completed"] for j in jobs_state], device=device)
        valid = mask.nonzero().squeeze(1).tolist()
        if not valid:
            break

        if scheduler == "rl" and rl_agent is not None:
            feats = extract_features(jobs_state, device)
            valid_feats = feats[mask]
            with torch.no_grad():
                logits, _ = rl_agent(valid_feats)
                sel = valid[torch.argmax(logits).item()]
        else:
            rr_cursor = (rr_cursor + 1) % len(valid)
            sel = valid[rr_cursor]

        js = jobs_state[sel]
        batch = job_queues[sel][js["steps_done"]]
        prompts = [pt for pt in batch["input_ids"]]
        truths  = batch["true_answer"]

        t0 = time.time()
        resp = ppo_manager.run_rollout(sel, prompts)
        t1 = time.time()
        event_log.append({"job_id": sel, "phase": "Rollout", "start": t0, "end": t1, "job_type": "uniform"})

        t0 = time.time()
        texts   = [tokenizer.decode(r, skip_special_tokens=True) for r in resp]
        rewards = compute_rewards(texts, truths, device=device)
        mean_r  = float(sum(r.item() for r in rewards) / len(rewards))
        t1 = time.time()
        event_log.append({"job_id": sel, "phase": "Reward", "start": t0, "end": t1, "job_type": "uniform"})

        reward_log.append({
            "global_step": global_step,
            "job_id": sel,
            "mean_reward": mean_r,
            "scheduler": scheduler,
        })

        t0 = time.time()
        ppo_manager.run_train_step(sel, prompts, resp, rewards)
        t1 = time.time()
        event_log.append({"job_id": sel, "phase": "Train", "start": t0, "end": t1, "job_type": "uniform"})

        js["steps_done"] += 1
        global_step += 1

        if js["steps_done"] >= js["total_steps"]:
            js["completed"] = True
            js["completion_time"] = time.time()
            print(f"  Job {sel} complete — JCT={js['completion_time']-js['arrival_time']:.1f}s")

    jcts = [j["completion_time"] - j["arrival_time"] for j in jobs_state]
    print(f"\nMean JCT: {sum(jcts)/len(jcts):.2f}s   Makespan: {max(jcts):.2f}s")

    with open(f"reward_log_{scheduler}.json", "w") as f:
        json.dump(reward_log, f, indent=2)
    with open(f"events_{scheduler}.json", "w") as f:
        json.dump(event_log, f, indent=2)
    print(f"Saved reward_log_{scheduler}.json and events_{scheduler}.json")
    return reward_log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheduler", choices=["rr", "rl", "both"], default="both")
    parser.add_argument("--num-jobs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()

    run_rr = args.scheduler in ("rr", "both")
    run_rl = args.scheduler in ("rl", "both")

    if run_rr:
        run("round_robin", args.num_jobs, args.steps)
    if run_rl:
        run("rl", args.num_jobs, args.steps)

    print("\nDone. Run plot_rewards.py to generate the reward chart.")
