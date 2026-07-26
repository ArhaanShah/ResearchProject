"""
Staggered-arrival baseline comparison.

Workload: 4 long jobs (12 steps, arrive at step 0) + 4 short jobs (3 steps,
          become visible at global_step 2, while J0 is mid-run).

Schedulers: fifo | sjf | srpt | rl | round_robin

This exposes the real difference between FIFO, SJF and SRPT/RL:
  FIFO  — non-preemptive, arrival order: short jobs wait behind ALL 4 long jobs
  SJF   — non-preemptive, shortest total steps: short jobs wait until J0 finishes
  SRPT  — preemptive at step boundary: switches to short jobs the moment they arrive
  RL    — trained CandidateActorCritic: should match SRPT

Run all schedulers:
  python run_staggered_comparison.py --all

Run one:
  python run_staggered_comparison.py --scheduler srpt
"""
import sys, os, time, json, argparse, torch
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gpu_rl.policy import CandidateActorCritic
from gpu_rl import FEATURE_DIM
from dataset_utils import get_gsm8k_subset, create_job_batches
from reward_utils import compute_rewards
from model_utils import setup_multi_lora_model
from ppo_components import MultiLoraPPOManager

# ---------------------------------------------------------------------------
# Workload definition
# ---------------------------------------------------------------------------
LONG_STEPS  = 12
SHORT_STEPS = 3
SHORT_ARRIVE_STEP = 2   # J4-J7 become schedulable after this many global steps
NUM_JOBS    = 8

def make_jobs(steps_per_job, arrival_steps, batch_size, tokenizer, dataset):
    jobs_state, job_queues = [], []
    offset = 0
    for i, (n_steps, arr) in enumerate(zip(steps_per_job, arrival_steps)):
        n_samples = n_steps * batch_size
        job_data = dataset.select(range(offset, offset + n_samples))
        offset += n_samples
        batches = create_job_batches(job_data, batch_size=batch_size)
        job_queues.append(batches)
        jobs_state.append({
            "id":           i,
            "total_steps":  n_steps,
            "steps_done":   0,
            "completed":    False,
            "arrival_step": arr,
            "arrival_time": None,   # filled at run-start
            "completion_time": None,
            "job_type":     "long" if n_steps == LONG_STEPS else "short",
        })
    return jobs_state, job_queues

# ---------------------------------------------------------------------------
# Static scheduler logic
# ---------------------------------------------------------------------------
def pick_fifo(avail_ids, jobs_state, last_job_idx):
    """Non-preemptive FIFO: keep running the current job; break ties by arrival_step then id."""
    if last_job_idx is not None and last_job_idx in avail_ids:
        return last_job_idx
    return min(avail_ids, key=lambda i: (jobs_state[i]["arrival_step"], i))

def pick_sjf(avail_ids, jobs_state, last_job_idx):
    """Non-preemptive SJF: finish current job, then pick smallest total_steps."""
    if last_job_idx is not None and last_job_idx in avail_ids:
        return last_job_idx
    return min(avail_ids, key=lambda i: (jobs_state[i]["total_steps"], i))

def pick_srpt(avail_ids, jobs_state):
    """Preemptive SRPT: always pick fewest remaining steps."""
    return min(avail_ids,
               key=lambda i: (jobs_state[i]["total_steps"] - jobs_state[i]["steps_done"], i))

def pick_round_robin(avail_ids, rr_state):
    rr_state["ptr"] = (rr_state["ptr"] + 1) % len(avail_ids)
    return avail_ids[rr_state["ptr"]]

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def load_rl_agent(device):
    for p in ["../models/gpu_rl/ppo_phase2_fixed_best.pt",
              "../models/gpu_rl/srpt_preemptive_best.pt"]:
        if Path(p).exists():
            print(f"Loading RL agent from {p} ...")
            ckpt = torch.load(p, map_location=device, weights_only=False)
            policy = CandidateActorCritic(
                feature_dim=FEATURE_DIM, hidden_dim=128,
                num_layers=4, dropout=0.0, architecture="residual"
            ).to(device)
            state = ckpt.get("model_state_dict", ckpt)
            policy.load_state_dict(state)
            policy.eval()
            return policy
    print("RL checkpoint not found — rl scheduler will fall back to SRPT.")
    return None

def extract_features(jobs_state, avail_ids, device, num_servers=1):
    features = torch.zeros(len(avail_ids), FEATURE_DIM)
    for row, i in enumerate(avail_ids):
        j = jobs_state[i]
        features[row, 0] = 1.0 / (num_servers * 4)
        features[row, 1] = float(j["total_steps"]) / 1000.0
        features[row, 2] = float(j["steps_done"])  / 1000.0
        features[row, 3] = 1.0
    return features.to(device)

def run_scheduler(scheduler, jobs_state, job_queues, ppo_manager,
                  tokenizer, rl_agent, device):
    t0 = time.time()
    for j in jobs_state:
        j["arrival_time"] = t0

    event_log   = []
    policy_log  = []
    global_step = 0
    last_job_idx = None
    rr_state = {"ptr": -1}

    while True:
        avail_ids = [j["id"] for j in jobs_state
                     if not j["completed"] and j["arrival_step"] <= global_step]
        if not avail_ids:
            if all(j["completed"] for j in jobs_state):
                break
            # short jobs not yet visible — must run a long job
            avail_ids = [j["id"] for j in jobs_state if not j["completed"]]
            if not avail_ids:
                break

        # --- select next job ---
        if scheduler == "fifo":
            sel = pick_fifo(avail_ids, jobs_state, last_job_idx)
        elif scheduler == "sjf":
            sel = pick_sjf(avail_ids, jobs_state, last_job_idx)
        elif scheduler == "srpt":
            sel = pick_srpt(avail_ids, jobs_state)
        elif scheduler == "round_robin":
            sel = pick_round_robin(avail_ids, rr_state)
        elif scheduler == "rl":
            if rl_agent is not None:
                feats = extract_features(jobs_state, avail_ids, device)
                with torch.no_grad():
                    logits, _ = rl_agent(feats)
                    action = torch.argmax(logits).item()
                    sel = avail_ids[action]
            else:
                sel = pick_srpt(avail_ids, jobs_state)   # fallback
        else:
            raise ValueError(f"Unknown scheduler: {scheduler}")

        last_job_idx = sel
        job_state = jobs_state[sel]
        batch     = job_queues[sel][job_state["steps_done"]]
        prompts   = [pt for pt in batch["input_ids"]]
        answers   = batch["true_answer"]

        t_s = time.time()
        resp = ppo_manager.run_rollout(sel, prompts)
        t_e = time.time()
        event_log.append({"job_id": sel, "phase": "Rollout",
                           "start": t_s, "end": t_e, "job_type": job_state["job_type"]})

        t_s = time.time()
        texts   = [tokenizer.decode(r, skip_special_tokens=True) for r in resp]
        rewards = compute_rewards(texts, answers, device=device)
        t_e = time.time()
        event_log.append({"job_id": sel, "phase": "Reward",
                           "start": t_s, "end": t_e, "job_type": job_state["job_type"]})

        t_s = time.time()
        ppo_manager.run_train_step(sel, prompts, resp, rewards)
        t_e = time.time()
        event_log.append({"job_id": sel, "phase": "Train",
                           "start": t_s, "end": t_e, "job_type": job_state["job_type"]})

        remaining = job_state["total_steps"] - job_state["steps_done"]
        policy_log.append({
            "global_step": global_step,
            "selected_job": sel,
            "selected_job_type": job_state["job_type"],
            "remaining_before": remaining,
        })

        job_state["steps_done"] += 1
        global_step += 1

        if job_state["steps_done"] >= job_state["total_steps"]:
            job_state["completed"] = True
            job_state["completion_time"] = time.time()
            jct = job_state["completion_time"] - job_state["arrival_time"]
            print(f"  [{scheduler}] Job {sel} ({job_state['job_type']}) done — JCT={jct:.1f}s")

    jcts = [j["completion_time"] - j["arrival_time"] for j in jobs_state]
    short_jcts = [jcts[i] for i in range(4, 8)]
    long_jcts  = [jcts[i] for i in range(4)]
    print(f"\n[{scheduler}] First={min(jcts):.1f}s  Mean={sum(jcts)/8:.1f}s  "
          f"Short={sum(short_jcts)/4:.1f}s  Long={sum(long_jcts)/4:.1f}s  "
          f"Makespan={max(jcts):.1f}s")

    return event_log, policy_log, jcts

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheduler", choices=["fifo","sjf","srpt","rl","round_robin"])
    parser.add_argument("--all", action="store_true", help="Run all schedulers in sequence")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    schedulers = (["fifo", "sjf", "srpt", "rl", "round_robin"]
                  if args.all else [args.scheduler])
    if not schedulers or schedulers == [None]:
        parser.error("Specify --scheduler or --all")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rl_agent = load_rl_agent(device)

    # Workload: J0-J3 long (LONG_STEPS steps, arrive step 0)
    #           J4-J7 short (SHORT_STEPS steps, visible at step SHORT_ARRIVE_STEP)
    steps_per_job  = [LONG_STEPS]*4 + [SHORT_STEPS]*4
    arrival_steps  = [0]*4           + [SHORT_ARRIVE_STEP]*4
    total_samples  = sum(steps_per_job) * args.batch_size

    print(f"\n--- Loading model and {NUM_JOBS} adapters ---")
    tokenizer, shared_model, ref_model = setup_multi_lora_model(
        num_jobs=NUM_JOBS, device=device)
    ppo_manager = MultiLoraPPOManager(
        shared_model, ref_model, tokenizer, num_jobs=NUM_JOBS, device=device)

    print(f"--- Loading {total_samples} GSM8K samples ---")
    dataset = get_gsm8k_subset(tokenizer, num_samples=total_samples)

    all_results = {}

    for sched in schedulers:
        print(f"\n{'='*60}")
        print(f" Scheduler: {sched.upper()}")
        print(f" Workload:  J0-J3 = {LONG_STEPS} steps (long, arrive step 0)")
        print(f"            J4-J7 = {SHORT_STEPS} steps (short, visible at step {SHORT_ARRIVE_STEP})")
        print(f"{'='*60}")

        jobs_state, job_queues = make_jobs(
            steps_per_job, arrival_steps, args.batch_size, tokenizer, dataset)

        event_log, policy_log, jcts = run_scheduler(
            sched, jobs_state, job_queues, ppo_manager,
            tokenizer, rl_agent, device)

        fname_ev = f"events_stag_{sched}.json"
        fname_pl = f"policy_stag_{sched}.json"
        with open(fname_ev, "w") as f:
            json.dump(event_log, f, indent=2)
        with open(fname_pl, "w") as f:
            json.dump(policy_log, f, indent=2)
        print(f"  Saved → {fname_ev}, {fname_pl}")

        short_jcts = [jcts[i] for i in range(4, 8)]
        long_jcts  = [jcts[i] for i in range(4)]
        all_results[sched] = {
            "jcts":       jcts,
            "first_jct":  min(jcts),
            "mean_jct":   sum(jcts) / 8,
            "short_mean": sum(short_jcts) / 4,
            "long_mean":  sum(long_jcts) / 4,
            "makespan":   max(jcts),
        }

    with open("staggered_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nAll results → staggered_results.json")

if __name__ == "__main__":
    main()
