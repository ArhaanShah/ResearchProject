import torch
import random
from collections import Counter
from train_contended import contended_jobs, make_env, srpt_choice, collect_oracle_dataset, behavior_clone, pad_batch
from gpu_rl.candidate_builder import build_candidates
from gpu_rl.policy import CandidateActorCritic
from gpu_rl import FEATURE_DIM
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# 1. Check Oracle action distribution
print("\n--- 1. Checking Oracle Action Distribution ---")
eval_seeds = [101, 102]
compressions = [0.15, 0.3]
actions = []

for seed in eval_seeds:
    for comp in compressions:
        jobs = contended_jobs(80, seed, comp)
        env = make_env(jobs)
        obs = env.observe()
        done = False
        steps = 0
        while not done and steps < 500:
            cands = build_candidates(obs, env.interference_model, include_wait=True)
            if not cands:
                obs, _, done = env.step({})
                continue
            idx = srpt_choice(cands, obs)
            actions.append(cands[idx].kind)
            cand = cands[idx]
            acted = False
            if cand.kind == "preempt" and cand.job_id is not None:
                r = next((j for j in env.running_jobs if j.job_id == cand.job_id), None)
                if r is not None:
                    env._preempt_job(r); obs = env.observe(); acted = True
            elif cand.kind in ("solo", "share") and cand.job_id is not None:
                job = next((j for j in env.pending_jobs if j.job_id == cand.job_id), None)
                if job is not None:
                    env.pending_jobs.remove(job)
                    env._start_job(job, cand.decision)
                    obs = env.observe(); acted = True
            if acted:
                steps += 1
                continue
            obs, _, done = env.step({})
            steps += 1

counter = Counter(actions)
total = sum(counter.values())
print("Oracle Action Distribution:")
for k, v in counter.items():
    print(f"  {k}: {v} ({v/max(1,total)*100:.1f}%)")
if counter.get("wait", 0) / max(1, total) > 0.7 or counter.get("solo", 0) / max(1, total) > 0.7:
    print("WARNING: >70% is WAIT or SOLO. Oracle/weighting may be wrong.")
else:
    print("SUCCESS: Action distribution looks diverse.")

# 2. Check BC Training Loss
print("\n--- 2. Checking BC Training Loss Curve ---")
dataset = collect_oracle_dataset([10, 11], [0.15], 80)
print(f"Collected {len(dataset)} samples for training.")

policy = CandidateActorCritic(feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=2).to(device)
opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
policy.train()

batch_size = 64
total_steps = 0
class_weights = torch.tensor([1.0, 3.0, 0.5, 5.0], dtype=torch.float32, device=device) # solo, share, wait, preempt
idxs = list(range(len(dataset)))
random.shuffle(idxs)

print("Starting BC steps...")
for ep in range(5): # run a few epochs
    for start in range(0, len(idxs), batch_size):
        chunk = idxs[start:start + batch_size]
        mats = [dataset[j][0] for j in chunk]
        targets = torch.as_tensor([dataset[j][1] for j in chunk], dtype=torch.long, device=device)
        feats, mask = pad_batch(mats, device)
        
        logits, _ = policy.forward_batch(feats, mask)
        b_idx = torch.arange(len(chunk), device=device)
        target_flags = feats[b_idx, targets, 46:50] 
        sample_weights = (target_flags * class_weights).sum(dim=1)
        
        loss_unreduced = F.cross_entropy(logits, targets, reduction="none")
        loss = (loss_unreduced * sample_weights).mean()
        
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        total_steps += 1
        
        if total_steps % 50 == 0 or total_steps == 1:
            print(f"  Step {total_steps}: loss = {loss.item():.4f}")
        if total_steps >= 500:
            break
    if total_steps >= 500:
        break

if loss.item() < 0.5:
    print("SUCCESS: Loss dropped below 0.5.")
elif loss.item() > 1.0:
    print("WARNING: Loss plateaued above 1.0. Normalization/oracle problem.")
else:
    print("Loss is between 0.5 and 1.0.")

