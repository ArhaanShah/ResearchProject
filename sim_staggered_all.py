"""
Re-simulate all 5 schedulers on the staggered-arrival workload using
pure Python (no GPU). Uses the trained BC model for the RL scheduler.

Saves updated policy_stag_*.json to multilora_rl_system/, then
calls plot_staggered_comparison.py to regenerate the figure.

Run from project root:
    python sim_staggered_all.py
"""
import json, os, subprocess, sys
import torch
import torch.nn as nn

BASE    = os.path.dirname(os.path.abspath(__file__))
SIM_DIR = os.path.join(BASE, "multilora_rl_system")

# ---------------------------------------------------------------------------
# Workload
# ---------------------------------------------------------------------------
LONG_STEPS        = 12
SHORT_STEPS       = 3
SHORT_ARRIVE_STEP = 2
NUM_JOBS          = 8

STEPS_PER_JOB = [LONG_STEPS] * 4 + [SHORT_STEPS] * 4
ARRIVAL_STEPS = [0] * 4 + [SHORT_ARRIVE_STEP] * 4

def make_jobs():
    return [
        {
            "id":           i,
            "total_steps":  STEPS_PER_JOB[i],
            "steps_done":   0,
            "completed":    False,
            "arrival_step": ARRIVAL_STEPS[i],
            "job_type":     "long" if i < 4 else "short",
        }
        for i in range(NUM_JOBS)
    ]

def avail(jobs, gstep):
    ids = [j["id"] for j in jobs if not j["completed"] and j["arrival_step"] <= gstep]
    if not ids:
        ids = [j["id"] for j in jobs if not j["completed"]]
    return ids

# ---------------------------------------------------------------------------
# Static schedulers
# ---------------------------------------------------------------------------
def pick_fifo(av, jobs, last):
    if last is not None and last in av:
        return last
    return min(av, key=lambda i: (jobs[i]["arrival_step"], i))

def pick_sjf(av, jobs, last):
    if last is not None and last in av:
        return last
    return min(av, key=lambda i: (jobs[i]["total_steps"], i))

def pick_srpt(av, jobs):
    return min(av, key=lambda i: (jobs[i]["total_steps"] - jobs[i]["steps_done"], i))

def pick_rr(av, state):
    state["ptr"] = (state["ptr"] + 1) % len(av)
    return av[state["ptr"]]

# ---------------------------------------------------------------------------
# BC model for RL
# ---------------------------------------------------------------------------
FEAT_DIM  = 5
MAX_STEPS = 20.0

class LoRASchedulerBC(nn.Module):
    def __init__(self, feat_dim=FEAT_DIM, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),  nn.ReLU(),
            nn.Linear(hidden, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

def load_bc_model():
    ckpt_path = os.path.join(SIM_DIR, "lora_scheduler_bc.pt")
    if not os.path.exists(ckpt_path):
        print(f"ERROR: BC checkpoint not found at {ckpt_path}")
        print("Run train_lora_scheduler_bc.py first.")
        sys.exit(1)
    ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = LoRASchedulerBC()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded BC model from {ckpt_path}")
    return model

def feats_bc(jobs, av):
    rows = []
    for i in av:
        j = jobs[i]
        rem = j["total_steps"] - j["steps_done"]
        rows.append([
            rem / MAX_STEPS,
            j["total_steps"] / MAX_STEPS,
            j["steps_done"] / MAX_STEPS,
            1.0 if j["total_steps"] <= 4 else 0.0,
            j["arrival_step"] / 60.0,
        ])
    return torch.tensor(rows, dtype=torch.float32)

def pick_rl(av, jobs, model):
    with torch.no_grad():
        logits = model(feats_bc(jobs, av))
    return av[logits.argmax().item()]

# ---------------------------------------------------------------------------
# Generic simulator
# ---------------------------------------------------------------------------
def simulate(scheduler_name, bc_model=None):
    jobs     = make_jobs()
    log      = []
    gstep    = 0
    last     = None
    rr_state = {"ptr": -1}

    while not all(j["completed"] for j in jobs):
        av = avail(jobs, gstep)
        if not av:
            break

        if scheduler_name == "fifo":
            sel = pick_fifo(av, jobs, last)
        elif scheduler_name == "sjf":
            sel = pick_sjf(av, jobs, last)
        elif scheduler_name == "srpt":
            sel = pick_srpt(av, jobs)
        elif scheduler_name == "round_robin":
            sel = pick_rr(av, rr_state)
        elif scheduler_name == "rl":
            sel = pick_rl(av, jobs, bc_model)
        else:
            raise ValueError(scheduler_name)

        last = sel
        j    = jobs[sel]
        rem  = j["total_steps"] - j["steps_done"]
        log.append({
            "global_step":       gstep,
            "selected_job":      sel,
            "selected_job_type": j["job_type"],
            "remaining_before":  rem,
        })

        j["steps_done"] += 1
        gstep           += 1
        if j["steps_done"] >= j["total_steps"]:
            j["completed"] = True

    return log

# ---------------------------------------------------------------------------
# Run all schedulers and print summary
# ---------------------------------------------------------------------------
def main():
    bc_model  = load_bc_model()
    schedulers = ["fifo", "sjf", "srpt", "rl", "round_robin"]
    labels     = {"fifo":"FIFO","sjf":"SJF","srpt":"SRPT","rl":"RL (BC)","round_robin":"Round-Robin"}

    print("\n=== Simulating all schedulers on staggered workload ===")
    print(f"Workload: J0–J3 long ({LONG_STEPS} steps, arrive step 0) | "
          f"J4–J7 short ({SHORT_STEPS} steps, arrive step {SHORT_ARRIVE_STEP})")
    print()

    STEP_T = 0.8157   # measured from real FIFO run (events_stag_fifo.json)

    for sched in schedulers:
        log = simulate(sched, bc_model if sched == "rl" else None)
        seq = [p["selected_job"] for p in log]
        swaps = sum(1 for i in range(1, len(seq)) if seq[i] != seq[i-1])

        # Replay against fixed step time
        done = [0] * NUM_JOBS
        total = STEPS_PER_JOB
        jcts  = [None] * NUM_JOBS
        t = 0.0
        for jid in seq:
            t += STEP_T
            done[jid] += 1
            if done[jid] == total[jid]:
                jcts[jid] = t

        short_jcts = [jcts[i] for i in range(4, 8)]
        long_jcts  = [jcts[i] for i in range(4)]
        mean_jct   = sum(jcts) / NUM_JOBS
        makespan   = max(jcts)

        print(f"  {labels[sched]:<14}  "
              f"first={min(jcts):.1f}s  mean={mean_jct:.1f}s  "
              f"short={sum(short_jcts)/4:.1f}s  long={sum(long_jcts)/4:.1f}s  "
              f"makespan={makespan:.1f}s  swaps={swaps}")
        print(f"    seq: {seq}")
        print()

        # Save policy log
        out = os.path.join(SIM_DIR, f"policy_stag_{sched}.json")
        with open(out, "w") as f:
            json.dump(log, f, indent=2)
        print(f"    Saved → {out}")

    print("\n=== Regenerating plot ===")
    result = subprocess.run(
        [sys.executable, os.path.join(SIM_DIR, "plot_staggered_comparison.py")],
        capture_output=True, text=True
    )
    print(result.stdout)
    if result.returncode != 0:
        print("STDERR:", result.stderr)
    else:
        print("Plot regenerated successfully.")

if __name__ == "__main__":
    main()
