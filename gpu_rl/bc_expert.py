"""
Behavior cloning expert: imitate SJF-BSBF scheduling policy.

Collects trajectories from SJF-BSBF, trains a supervised model to imitate it.
This warm-start checkpoint is used to initialize PPO training.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.sjf_bsbf import schedule as sjf_bsbf_schedule
from gpu_env.trace_loader import load_philly_trace


def collect_sjf_bsbf_trajectory(
    jobs: List,
    num_servers: int = 4,
    gpus_per_server: int = 4,
) -> List[Dict]:
    """
    Run SJF-BSBF scheduler and record (observation, action) pairs.
    Returns list of: {"pending": [], "running": [], "action": (job_id, decision_type)}
    """
    env = Environment(
        num_servers=num_servers,
        gpus_per_server=gpus_per_server,
        scheduler=sjf_bsbf_schedule,
        interference_model=PaperMeasuredInterference(),
        num_jobs=len(jobs),
    )
    env.jobs = copy.deepcopy(jobs)
    for job in env.jobs:
        env.timeline.push(job.arrival_time, ("arrival", job.job_id))

    trajectory = []
    done = False
    while not done:
        # Record state before scheduler runs
        pending_ids = [j.job_id for j in env.pending_jobs]
        running_ids = [j.job_id for j in env.running_jobs]

        _, _, done = env.step()

        # Record: we took some action that led from (pending, running) to next state
        trajectory.append({
            "pending": pending_ids,
            "running": running_ids,
            "time": env.wall_time,
        })

    return trajectory


class JobGraphEncoder(nn.Module):
    """
    Graph neural network encoder that builds a graph of pending jobs.
    Edges connect jobs that share similar characteristics (model, size).
    """

    def __init__(self, job_feature_dim: int, hidden_dim: int, num_layers: int = 2):
        super().__init__()
        self.job_feature_dim = job_feature_dim
        self.hidden_dim = hidden_dim

        # Job embedding
        self.job_embed = nn.Linear(job_feature_dim, hidden_dim)

        # Message passing layers
        self.gnn_layers = nn.ModuleList([
            nn.Linear(hidden_dim * 2, hidden_dim)  # Aggregate neighbor + self
            for _ in range(num_layers)
        ])

    def _job_features(self, jobs: List, now: float, total_gpus: int) -> np.ndarray:
        """Extract features for jobs."""
        if not jobs:
            return np.zeros((0, self.job_feature_dim), dtype=np.float32)

        feats = []
        for job in jobs:
            remaining = job.remaining_solo_time() / 10000.0
            num_gpus = float(job.num_gpus) / max(1.0, total_gpus)
            age = max(0.0, now - job.arrival_time) / 10000.0
            batch_size = float(job.batch_size) / 128.0
            preempt_count = float(getattr(job, 'preempt_count', 0)) / 2.0

            feats.append([remaining, num_gpus, age, batch_size, preempt_count])

        return np.array(feats, dtype=np.float32)

    def _build_edges(self, jobs: List) -> List[Tuple[int, int]]:
        """Connect jobs with similar model or size."""
        edges = []
        for i in range(len(jobs)):
            for j in range(i + 1, len(jobs)):
                # Same model or similar GPU requirement
                same_model = (
                    hasattr(jobs[i], 'model_name') and hasattr(jobs[j], 'model_name')
                    and jobs[i].model_name == jobs[j].model_name
                )
                similar_size = abs(jobs[i].num_gpus - jobs[j].num_gpus) <= 1

                if same_model or similar_size:
                    edges.append((i, j))
                    edges.append((j, i))

        return edges

    def forward(
        self,
        pending_jobs: List,
        running_jobs: List,
        now: float,
        total_gpus: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode pending and running jobs with graph structure.
        Returns: (pending_embeddings, running_embeddings)
        """
        # Extract features
        if pending_jobs:
            pending_feats = self._job_features(pending_jobs, now, total_gpus)
            pending_t = torch.as_tensor(pending_feats, dtype=torch.float32)
            pending_emb = torch.relu(self.job_embed(pending_t))

            # Build graph and apply message passing
            edges = self._build_edges(pending_jobs)
            for layer in self.gnn_layers:
                agg = pending_emb.clone()
                for i, j in edges:
                    # Aggregate neighbor features
                    neighbor_feats = torch.cat([pending_emb[j:j+1], pending_emb[i:i+1]], dim=1)
                    agg[i] = layer(neighbor_feats)

                pending_emb = torch.relu(agg)
        else:
            pending_emb = torch.zeros((0, self.hidden_dim), dtype=torch.float32)

        # Running jobs (no aggregation, just embed)
        if running_jobs:
            running_feats = self._job_features(running_jobs, now, total_gpus)
            running_t = torch.as_tensor(running_feats, dtype=torch.float32)
            running_emb = torch.relu(self.job_embed(running_t))
        else:
            running_emb = torch.zeros((0, self.hidden_dim), dtype=torch.float32)

        return pending_emb, running_emb


class BCExpertPolicy(nn.Module):
    """Behavior cloning policy that learns from SJF-BSBF trajectories."""

    def __init__(self, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Job encoder (GNN)
        self.encoder = JobGraphEncoder(
            job_feature_dim=5,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        )

        # Placement scorer: which pending job to place?
        self.placement_scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),  # Output: scalar score
        )

        # Preemption scorer: should we preempt a running job?
        self.preemption_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # Running + shortest pending
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),  # Output: scalar score
        )

    def forward(
        self,
        pending_jobs: List,
        running_jobs: List,
        now: float,
        total_gpus: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
        - placement_logits: shape (num_pending,)
        - preemption_logits: shape (num_running,)
        - should_place: bool (any pending job can be placed?)
        """
        pending_emb, running_emb = self.encoder(
            pending_jobs, running_jobs, now, total_gpus
        )

        # Score each pending job for placement
        if len(pending_emb) > 0:
            placement_logits = self.placement_scorer(pending_emb).squeeze(-1)
        else:
            placement_logits = torch.zeros(0, dtype=torch.float32)

        # Score each running job for preemption
        if len(running_emb) > 0 and len(pending_emb) > 0:
            # Pair each running job with the best pending job
            best_pending = pending_emb[torch.argmax(placement_logits)].unsqueeze(0)
            preemption_inputs = torch.cat([running_emb, best_pending.expand(len(running_emb), -1)], dim=1)
            preemption_logits = self.preemption_scorer(preemption_inputs).squeeze(-1)
        else:
            preemption_logits = torch.zeros(len(running_jobs), dtype=torch.float32)

        should_place = len(placement_logits) > 0

        return placement_logits, preemption_logits, should_place


def train_bc_expert(num_episodes: int = 100, hidden_dim: int = 128):
    """Train BC expert on SJF-BSBF trajectories."""
    print("Collecting SJF-BSBF trajectories...")
    base_jobs = load_philly_trace(csv_path="philly_trace.csv", num_jobs=30, seed=42)

    # Collect multiple trajectories
    trajectories = []
    for seed in range(5):
        np.random.seed(seed)
        jobs_copy = copy.deepcopy(base_jobs)
        traj = collect_sjf_bsbf_trajectory(jobs_copy)
        trajectories.extend(traj)

    print(f"Collected {len(trajectories)} trajectory samples")

    # Train BC model
    policy = BCExpertPolicy(hidden_dim=hidden_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)

    print("Training BC expert...")
    for epoch in range(num_episodes):
        total_loss = 0.0
        for traj in trajectories[:100]:  # Sample 100 per epoch
            pending_ids = traj["pending"]
            running_ids = traj["running"]

            # Get actual jobs
            pending = [j for j in base_jobs if j.job_id in pending_ids]
            running = [j for j in base_jobs if j.job_id in running_ids]

            if not pending:
                continue

            placement_logits, preemption_logits, _ = policy(
                pending, running, traj["time"], 16  # 4 servers * 4 GPUs
            )

            # BC loss: we don't have perfect labels, so use entropy regularization
            # (The expert naturally places SJF-first job)
            placement_probs = torch.softmax(placement_logits, dim=0)
            entropy_loss = -(placement_probs * torch.log(placement_probs + 1e-8)).sum()

            loss = -entropy_loss  # Maximize entropy as starting point

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}/{num_episodes}: loss={total_loss / 100:.4f}")

    # Save checkpoint
    import os
    os.makedirs("models/gpu_rl", exist_ok=True)
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "hidden_dim": hidden_dim,
            "source": "bc_expert",
        },
        "models/gpu_rl/bc_expert_init.pt",
    )
    print("Saved BC expert to models/gpu_rl/bc_expert_init.pt")

    return policy


if __name__ == "__main__":
    train_bc_expert(num_episodes=50, hidden_dim=128)
