import sys
import os
import time
import torch
import torch.nn as nn
import argparse
import json
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dataset_utils import get_gsm8k_subset, create_job_batches
from reward_utils import compute_rewards
from model_utils import setup_multi_lora_model
from ppo_components import MultiLoraPPOManager

# ---------------------------------------------------------------------------
# BC scheduling policy (5-dim features, 3-layer MLP, ~4K params)
# ---------------------------------------------------------------------------
_BC_FEAT_DIM  = 5
_BC_MAX_STEPS = 20.0

class _LoRASchedulerBC(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(_BC_FEAT_DIM, 64), nn.ReLU(),
            nn.Linear(64, 64),           nn.ReLU(),
            nn.Linear(64, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

_rl_agent      = None   # set by load_rl_agent()
_rl_agent_type = None   # "bc" or "legacy"

def load_rl_agent(device):
    global _rl_agent, _rl_agent_type
    bc_path = Path(os.path.dirname(__file__)) / "lora_scheduler_bc.pt"
    if bc_path.exists():
        print(f"Loading BC scheduler from {bc_path} ...")
        ckpt   = torch.load(bc_path, map_location=device, weights_only=False)
        model  = _LoRASchedulerBC().to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _rl_agent      = model
        _rl_agent_type = "bc"
        return model

    print("BC checkpoint not found — RL scheduler falls back to SRPT heuristic.")
    _rl_agent_type = "srpt"
    return None

def extract_features_for_rl(jobs_state, valid_indices, device):
    """5-dim BC features for each available (non-completed) job."""
    rows = []
    for i in valid_indices:
        j   = jobs_state[i]
        rem = j["total_steps"] - j["steps_done"]
        rows.append([
            rem / _BC_MAX_STEPS,
            j["total_steps"] / _BC_MAX_STEPS,
            j["steps_done"]  / _BC_MAX_STEPS,
            1.0 if j["total_steps"] <= 4 else 0.0,
            0.0,   # simultaneous arrivals → arrival_step = 0
        ])
    return torch.tensor(rows, dtype=torch.float32, device=device)

def run_multi_lora_rl(num_jobs=8, batch_size=2, dry_run=False, scheduler="rl",
                      heterogeneous=False, log_policy=False, swap_indices=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rl_agent = load_rl_agent(device)
    print(f"  RL agent type: {_rl_agent_type}")

    print(f"\n--- Setting up Base Model and {num_jobs} Adapters ---")
    tokenizer, shared_model, ref_model = setup_multi_lora_model(num_jobs=num_jobs, device=device)

    ppo_manager = MultiLoraPPOManager(shared_model, ref_model, tokenizer, num_jobs=num_jobs, device=device)

    # Determine steps per job
    if heterogeneous and num_jobs == 8:
        if swap_indices:
            steps_per_job = [16, 16, 16, 16, 4, 4, 4, 4]
            print("\n--- Heterogeneous Workload: 4×long(16 steps) + 4×short(4 steps) ---")
        else:
            steps_per_job = [4, 4, 4, 4, 16, 16, 16, 16]
            print("\n--- Heterogeneous Workload: 4×short(4 steps) + 4×long(16 steps) ---")
    else:
        steps_per_job = [8] * num_jobs
        print("\n--- Uniform Workload ---")

    total_samples = sum(s * batch_size for s in steps_per_job)
    print(f"Loading {total_samples} samples from GSM8K...")
    dataset = get_gsm8k_subset(tokenizer, num_samples=total_samples)

    jobs_state = []
    job_queues = []
    offset = 0
    for i, n_steps in enumerate(steps_per_job):
        n_samples = n_steps * batch_size
        job_data = dataset.select(range(offset, offset + n_samples))
        offset += n_samples
        batches = create_job_batches(job_data, batch_size=batch_size)
        job_queues.append(batches)
        jobs_state.append({
            "id": i,
            "total_steps": len(batches),
            "steps_done": 0,
            "completed": False,
            "arrival_time": time.time(),
            "completion_time": None,
            "job_type": "short" if n_steps <= 4 else "long",
        })

    for j in jobs_state:
        print(f"  Job {j['id']} ({j['job_type']}): {j['total_steps']} steps")

    if dry_run:
        print("Dry run completed successfully.")
        return

    print(f"\n--- Starting Multi-LoRA PPO  scheduler={scheduler} ---")

    event_log = []
    policy_log = []
    active_job_index = 0
    global_step = 0

    while True:
        if all(job["completed"] for job in jobs_state):
            break

        valid_indices = [j["id"] for j in jobs_state if not j["completed"]]
        if not valid_indices:
            break

        if rl_agent is None or scheduler == "round_robin":
            active_job_index = (active_job_index + 1) % len(valid_indices)
            selected_idx = valid_indices[active_job_index]
        elif _rl_agent_type == "bc":
            feats = extract_features_for_rl(jobs_state, valid_indices, device)
            with torch.no_grad():
                logits = rl_agent(feats)
                action = torch.argmax(logits).item()
            selected_idx = valid_indices[action]
        else:
            # SRPT fallback when no checkpoint found
            selected_idx = min(valid_indices,
                               key=lambda i: (jobs_state[i]["total_steps"] - jobs_state[i]["steps_done"], i))

        if log_policy:
            remaining_all = {
                j["id"]: j["total_steps"] - j["steps_done"]
                for j in jobs_state if not j["completed"]
            }
            policy_log.append({
                "global_step": global_step,
                "scheduler": scheduler,
                "selected_job": selected_idx,
                "selected_job_type": jobs_state[selected_idx]["job_type"],
                "selected_remaining": jobs_state[selected_idx]["total_steps"] - jobs_state[selected_idx]["steps_done"],
                "remaining_per_job": remaining_all,
            })

        job_state = jobs_state[selected_idx]
        batch = job_queues[selected_idx][job_state["steps_done"]]
        prompt_tensors = [pt for pt in batch["input_ids"]]
        true_answers = batch["true_answer"]

        t_start = time.time()
        response_tensors = ppo_manager.run_rollout(selected_idx, prompt_tensors)
        t_end = time.time()
        event_log.append({"job_id": selected_idx, "phase": "Rollout", "start": t_start, "end": t_end,
                          "job_type": job_state["job_type"]})

        t_start = time.time()
        generated_texts = [tokenizer.decode(rt, skip_special_tokens=True) for rt in response_tensors]
        rewards = compute_rewards(generated_texts, true_answers, device=device)
        t_end = time.time()
        event_log.append({"job_id": selected_idx, "phase": "Reward", "start": t_start, "end": t_end,
                          "job_type": job_state["job_type"]})

        t_start = time.time()
        ppo_manager.run_train_step(selected_idx, prompt_tensors, response_tensors, rewards)
        t_end = time.time()
        event_log.append({"job_id": selected_idx, "phase": "Train", "start": t_start, "end": t_end,
                          "job_type": job_state["job_type"]})

        job_state["steps_done"] += 1
        global_step += 1

        if job_state["steps_done"] >= job_state["total_steps"]:
            job_state["completed"] = True
            job_state["completion_time"] = time.time()
            elapsed = job_state["completion_time"] - job_state["arrival_time"]
            print(f"Job {selected_idx} ({job_state['job_type']}) COMPLETE  JCT={elapsed:.1f}s")

    print("\n--- Summary ---")
    jcts = [j["completion_time"] - j["arrival_time"] for j in jobs_state]
    print(f"Average JCT: {sum(jcts)/len(jcts):.2f}s   Makespan: {max(jcts):.2f}s")

    suffix = "_hetero" if heterogeneous else ""
    log_file = f"events_{scheduler}{suffix}.json"
    with open(log_file, "w") as f:
        json.dump(event_log, f, indent=2)
    print(f"Saved event log → {log_file}")

    if log_policy and policy_log:
        with open("policy_log.json", "w") as f:
            json.dump(policy_log, f, indent=2)
        print("Saved policy log → policy_log.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--scheduler", type=str, choices=["rl", "round_robin"], default="rl")
    parser.add_argument("--num-jobs", type=int, default=8)
    parser.add_argument("--heterogeneous", action="store_true",
                        help="4 short jobs (4 steps) + 4 long jobs (16 steps)")
    parser.add_argument("--log-policy", action="store_true",
                        help="Log RL agent decisions to policy_log.json")
    parser.add_argument("--swap-indices", action="store_true",
                        help="Swap indices for heterogeneous workload")
    args = parser.parse_args()

    run_multi_lora_rl(
        num_jobs=args.num_jobs,
        dry_run=args.dry_run,
        scheduler=args.scheduler,
        heterogeneous=args.heterogeneous,
        log_policy=args.log_policy,
        swap_indices=args.swap_indices,
    )
