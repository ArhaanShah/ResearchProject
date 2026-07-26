"""
Train a behavioral-cloning (BC) scheduler for LoRA adapter scheduling.

Generates synthetic staggered-arrival scheduling scenarios, labels each
decision with SRPT (optimal), and trains a tiny MLP via cross-entropy.

Then re-simulates the exact staggered workload (J0-J3 long 12 steps / J4-J7
short 3 steps, arriving at step 2) with the trained BC policy, saving an
updated policy_stag_rl.json.

Usage (CPU, ~10 seconds):
    python train_lora_scheduler_bc.py

Outputs:
    multilora_rl_system/lora_scheduler_bc.pt
    multilora_rl_system/policy_stag_rl.json   (overwritten)
"""

import json
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

BASE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
FEAT_DIM = 5   # per-job features (see extract_features_bc)


class LoRASchedulerBC(nn.Module):
    """MLP: (N_jobs, FEAT_DIM) -> (N_jobs,) logits. argmax = chosen job index."""
    def __init__(self, feat_dim=FEAT_DIM, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):           # x: (N, FEAT_DIM)
        return self.net(x).squeeze(-1)   # (N,)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
MAX_STEPS = 20.0    # normalisation constant (>= longest possible job)


def extract_features_bc(jobs_state, avail_ids):
    feats = []
    for i in avail_ids:
        j = jobs_state[i]
        remaining = j["total_steps"] - j["steps_done"]
        feats.append([
            remaining / MAX_STEPS,
            j["total_steps"] / MAX_STEPS,
            j["steps_done"] / MAX_STEPS,
            1.0 if j["total_steps"] <= 4 else 0.0,   # is_short
            j["arrival_step"] / 60.0,
        ])
    return torch.tensor(feats, dtype=torch.float32)


# ---------------------------------------------------------------------------
# SRPT oracle
# ---------------------------------------------------------------------------
def pick_srpt(avail_ids, jobs_state):
    return min(avail_ids,
               key=lambda i: (jobs_state[i]["total_steps"] - jobs_state[i]["steps_done"], i))


# ---------------------------------------------------------------------------
# Episode simulator (pure Python, no GPU)
# ---------------------------------------------------------------------------
def simulate_episode(n_long, n_short, long_steps_range, short_steps_range,
                     short_arrive_range, scheduler_fn):
    """
    Returns list of (features_tensor, chosen_local_idx) pairs where
    chosen_local_idx is the position within avail_ids that SRPT picked.
    """
    long_steps  = [random.randint(*long_steps_range)  for _ in range(n_long)]
    short_steps = [random.randint(*short_steps_range) for _ in range(n_short)]
    all_steps   = long_steps + short_steps
    short_arrive = random.randint(*short_arrive_range)

    n_jobs = n_long + n_short
    jobs_state = [
        {
            "id":           i,
            "total_steps":  all_steps[i],
            "steps_done":   0,
            "completed":    False,
            "arrival_step": 0 if i < n_long else short_arrive,
        }
        for i in range(n_jobs)
    ]

    decisions = []
    global_step = 0

    while not all(j["completed"] for j in jobs_state):
        avail_ids = [j["id"] for j in jobs_state
                     if not j["completed"] and j["arrival_step"] <= global_step]
        if not avail_ids:
            avail_ids = [j["id"] for j in jobs_state if not j["completed"]]
        if not avail_ids:
            break

        feats      = extract_features_bc(jobs_state, avail_ids)
        sel        = scheduler_fn(avail_ids, jobs_state)
        target_idx = avail_ids.index(sel)
        decisions.append((feats, target_idx))

        jobs_state[sel]["steps_done"] += 1
        global_step += 1
        if jobs_state[sel]["steps_done"] >= jobs_state[sel]["total_steps"]:
            jobs_state[sel]["completed"] = True

    return decisions


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------
def generate_dataset(n_episodes=2000):
    data = []
    for _ in range(n_episodes):
        ep = simulate_episode(
            n_long=random.randint(1, 6),
            n_short=random.randint(1, 6),
            long_steps_range=(5, 15),
            short_steps_range=(1, 4),
            short_arrive_range=(0, 4),
            scheduler_fn=pick_srpt,
        )
        data.extend(ep)
    return data


# ---------------------------------------------------------------------------
# Training — proper batching via padded tensors
# ---------------------------------------------------------------------------
def collate_padded(data):
    """
    Pad each decision's feature tensor to max_n_jobs so we can batch them.
    Returns: (padded_feats, targets, lengths) where
        padded_feats: (B, max_n, FEAT_DIM)
        targets:      (B,)  — index of the chosen job within each row's avail set
        lengths:      (B,)  — how many actual jobs each row has
    """
    max_n   = max(f.shape[0] for f, _ in data)
    B       = len(data)
    padded  = torch.zeros(B, max_n, FEAT_DIM)
    targets = torch.zeros(B, dtype=torch.long)
    lengths = torch.zeros(B, dtype=torch.long)
    for i, (feats, tgt) in enumerate(data):
        n = feats.shape[0]
        padded[i, :n, :] = feats
        targets[i]       = tgt
        lengths[i]       = n
    return padded, targets, lengths


def train_bc(data, epochs=15, lr=3e-3, batch_size=256):
    model = LoRASchedulerBC()
    opt   = optim.Adam(model.parameters(), lr=lr)

    print(f"\n--- BC Training ({len(data):,} decisions, {epochs} epochs) ---")

    # Pre-collate the whole dataset into padded tensors for fast epoch iteration
    all_feats, all_targets, all_lengths = collate_padded(data)   # (N, max_n, F), (N,), (N,)

    N = len(data)
    for epoch in range(epochs):
        perm       = torch.randperm(N)
        total_loss = 0.0
        n_correct  = 0

        for start in range(0, N, batch_size):
            idx     = perm[start:start + batch_size]
            b_feats = all_feats[idx]     # (B, max_n, F)
            b_tgts  = all_targets[idx]   # (B,)
            b_lens  = all_lengths[idx]   # (B,)
            B_      = b_feats.shape[0]

            # Forward: reshape to (B*max_n, F), score, reshape back
            max_n  = b_feats.shape[1]
            flat   = b_feats.view(B_ * max_n, FEAT_DIM)
            scores = model(flat).view(B_, max_n)    # (B, max_n)

            # Mask padding positions with -inf before softmax/cross_entropy
            mask = torch.arange(max_n).unsqueeze(0) >= b_lens.unsqueeze(1)
            scores = scores.masked_fill(mask, float("-inf"))

            loss = F.cross_entropy(scores, b_tgts)
            opt.zero_grad()
            loss.backward()
            opt.step()

            preds      = scores.argmax(dim=1)
            n_correct += (preds == b_tgts).sum().item()
            total_loss += loss.item() * B_

        acc = n_correct / N * 100
        avg_loss = total_loss / N
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:2d}/{epochs}  loss={avg_loss:.4f}  acc={acc:.1f}%")

    return model


# ---------------------------------------------------------------------------
# Re-simulate the exact staggered workload with the trained BC policy
# ---------------------------------------------------------------------------
LONG_STEPS        = 12
SHORT_STEPS       = 3
SHORT_ARRIVE_STEP = 2
NUM_JOBS          = 8


def simulate_rl_staggered(model):
    """Simulate the staggered workload using the BC model and return policy log."""
    steps_per_job = [LONG_STEPS] * 4 + [SHORT_STEPS] * 4
    arrival_steps = [0] * 4 + [SHORT_ARRIVE_STEP] * 4

    jobs_state = [
        {
            "id":           i,
            "total_steps":  steps_per_job[i],
            "steps_done":   0,
            "completed":    False,
            "arrival_step": arrival_steps[i],
            "job_type":     "long" if i < 4 else "short",
        }
        for i in range(NUM_JOBS)
    ]

    policy_log  = []
    global_step = 0
    model.eval()

    while not all(j["completed"] for j in jobs_state):
        avail_ids = [j["id"] for j in jobs_state
                     if not j["completed"] and j["arrival_step"] <= global_step]
        if not avail_ids:
            avail_ids = [j["id"] for j in jobs_state if not j["completed"]]
        if not avail_ids:
            break

        feats = extract_features_bc(jobs_state, avail_ids)
        with torch.no_grad():
            logits = model(feats)          # (N,)
            action = logits.argmax().item()
        sel = avail_ids[action]

        j = jobs_state[sel]
        remaining = j["total_steps"] - j["steps_done"]
        policy_log.append({
            "global_step":       global_step,
            "selected_job":      sel,
            "selected_job_type": j["job_type"],
            "remaining_before":  remaining,
        })

        jobs_state[sel]["steps_done"] += 1
        global_step += 1
        if jobs_state[sel]["steps_done"] >= jobs_state[sel]["total_steps"]:
            jobs_state[sel]["completed"] = True

    return policy_log


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42)
    torch.manual_seed(42)

    print("Generating BC training data (SRPT labels, diverse workloads)...")
    data = generate_dataset(n_episodes=10000)
    print(f"  {len(data):,} decision points collected")

    model = train_bc(data)

    ckpt_path = os.path.join(BASE, "lora_scheduler_bc.pt")
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)
    print(f"\nSaved checkpoint → {ckpt_path}")

    # --- re-simulate the staggered workload ---
    print("\nSimulating staggered workload with BC policy...")
    policy_log = simulate_rl_staggered(model)

    seq = [p["selected_job"] for p in policy_log]
    swaps = sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])
    print(f"  Decision sequence: {seq}")
    print(f"  Adapter swaps: {swaps}")

    out_path = os.path.join(BASE, "policy_stag_rl.json")
    with open(out_path, "w") as f:
        json.dump(policy_log, f, indent=2)
    print(f"  Saved → {out_path}")
    print("\nDone — now re-run plot_staggered_comparison.py to regenerate the figure.")
