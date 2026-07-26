"""
Graph-based scheduling policy with direct placement and preemption decisions.

Architecture:
1. JobGraphEncoder: GNN that builds job relationship graph
2. PlacementValueHead: MLP that scores which pending job to place
3. PreemptionValueHead: MLP that scores which running job to preempt
4. WaitValueHead: MLP that outputs wait value (do nothing)

Policy selects action with highest value.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class JobGraphEncoder(nn.Module):
    """Graph neural network encoder over jobs."""

    def __init__(self, job_feature_dim: int, hidden_dim: int, num_layers: int = 2):
        super().__init__()
        self.job_feature_dim = job_feature_dim
        self.hidden_dim = hidden_dim

        self.job_embed = nn.Linear(job_feature_dim, hidden_dim)
        self.gnn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
            )
            for _ in range(num_layers)
        ])

    def _job_features(self, jobs: List, now: float, total_gpus: int) -> torch.Tensor:
        """Extract job features."""
        if not jobs:
            return torch.zeros((0, self.job_feature_dim), dtype=torch.float32, device=self.job_embed.weight.device)

        feats = []
        for job in jobs:
            remaining = job.remaining_solo_time() / 10000.0
            num_gpus = float(job.num_gpus) / max(1.0, total_gpus)
            age = max(0.0, now - job.arrival_time) / 10000.0
            batch_size = float(job.batch_size) / 128.0
            preempt_count = float(getattr(job, 'preempt_count', 0)) / 2.0

            feats.append([remaining, num_gpus, age, batch_size, preempt_count])

        result = torch.tensor(feats, dtype=torch.float32)
        return result.to(self.job_embed.weight.device)

    def _build_edges(self, jobs: List) -> List[Tuple[int, int]]:
        """Build edges between jobs (same model or similar size)."""
        edges = []
        for i in range(len(jobs)):
            for j in range(i + 1, len(jobs)):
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
        jobs: List,
        now: float,
        total_gpus: int,
    ) -> torch.Tensor:
        """
        Encode a list of jobs with graph structure.
        Returns: (num_jobs, hidden_dim) embeddings
        """
        if not jobs:
            return torch.zeros((0, self.hidden_dim), dtype=torch.float32)

        # Get initial embeddings
        feats = self._job_features(jobs, now, total_gpus)
        emb = torch.relu(self.job_embed(feats))

        # Apply graph convolutions
        edges = self._build_edges(jobs)
        if edges:
            for layer in self.gnn_layers:
                agg = emb.clone()
                for i, j in edges:
                    neighbor_feats = torch.cat([emb[j:j+1], emb[i:i+1]], dim=1)
                    agg[i] = layer(neighbor_feats)
                emb = torch.relu(agg)

        return emb


class SchedulingPolicy(nn.Module):
    """
    Direct scheduling policy with three value heads:
    1. Placement: which pending job to place?
    2. Preemption: which running job to preempt?
    3. Wait: do nothing?
    """

    def __init__(self, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Shared encoder
        self.encoder = JobGraphEncoder(
            job_feature_dim=5,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        )

        # Placement value: score each pending job
        self.placement_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # Preemption value: score running job given pending job
        self.preemption_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # Wait value: always available
        self.wait_value = nn.Parameter(torch.tensor(-10.0))  # Force placements during training

        # Value head (critic): estimate state value from pending jobs
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def select_action(
        self,
        pending_jobs: List,
        running_jobs: List,
        now: float,
        total_gpus: int,
        deterministic: bool = False,
    ) -> Tuple[str, Optional[int], Optional[int], torch.Tensor, torch.Tensor]:
        """
        Select action with proper log_prob for REINFORCE/PPO.

        Returns: (action_type, pending_idx, preempt_idx, log_prob, value_estimate)
        where log_prob is a scalar tensor (requires grad) and value_estimate is scalar tensor.
        """
        # Encode pending jobs
        if pending_jobs:
            pending_emb = self.encoder(pending_jobs, now, total_gpus)
            placement_logits = self.placement_head(pending_emb).squeeze(-1)  # shape (n_pending,)
            placement_probs = F.softmax(placement_logits, dim=0)
            n_pending = len(pending_jobs)
        else:
            placement_logits = torch.zeros(0, device=self.wait_value.device)
            placement_probs = torch.zeros(0, device=self.wait_value.device)
            n_pending = 0

        # Build joint distribution: [place_job_0, ..., place_job_n, wait]
        # Index 0..n_pending-1 = place action, index n_pending = wait action
        joint_logits = torch.cat([placement_logits, self.wait_value.unsqueeze(0)])  # shape (n_pending+1,)
        joint_probs = F.softmax(joint_logits, dim=0)
        dist = torch.distributions.Categorical(probs=joint_probs)

        # Sample or argmax
        if deterministic:
            action_idx = torch.argmax(joint_logits).item()
        else:
            action_idx = dist.sample().item()

        # Compute log_prob (scalar tensor with grad)
        log_prob = dist.log_prob(torch.tensor(action_idx, device=joint_logits.device))

        # Compute value estimate (mean pooling of pending embeddings)
        if pending_jobs:
            state_emb = pending_emb.mean(dim=0)  # shape (hidden_dim,)
        else:
            state_emb = torch.zeros(self.hidden_dim, dtype=torch.float32, device=self.wait_value.device)
        value_estimate = self.value_head(state_emb.unsqueeze(0)).squeeze(0)  # scalar tensor

        # Decode action
        if action_idx < n_pending:
            action_type = "place"
            pending_idx = action_idx
            preempt_idx = None
        else:
            action_type = "wait"
            pending_idx = None
            preempt_idx = None

        return action_type, pending_idx, preempt_idx, log_prob, value_estimate

    def compute_loss(
        self,
        pending_jobs: List,
        running_jobs: List,
        now: float,
        total_gpus: int,
        action_type: str,
        pending_idx: Optional[int],
        preempt_idx: Optional[int],
        advantage: torch.Tensor,
    ) -> torch.Tensor:
        """
        Recompute log_prob and value for trajectory replay.
        Returns policy_loss for REINFORCE: -(log_prob * advantage).
        """
        # Encode pending jobs
        if pending_jobs:
            pending_emb = self.encoder(pending_jobs, now, total_gpus)
            placement_logits = self.placement_head(pending_emb).squeeze(-1)
            n_pending = len(pending_jobs)
        else:
            placement_logits = torch.zeros(0, device=self.wait_value.device)
            n_pending = 0

        # Build joint distribution
        joint_logits = torch.cat([placement_logits, self.wait_value.unsqueeze(0)])
        joint_probs = F.softmax(joint_logits, dim=0)
        dist = torch.distributions.Categorical(probs=joint_probs)

        # Compute log_prob based on action type
        if action_type == "place" and pending_idx is not None:
            action_idx = pending_idx
            log_prob = dist.log_prob(torch.tensor(action_idx, device=joint_logits.device))
        elif action_type == "wait":
            action_idx = n_pending  # Wait is the last action in the joint distribution
            log_prob = dist.log_prob(torch.tensor(action_idx, device=joint_logits.device))
        else:
            # Preempt not yet supported in loss computation
            log_prob = torch.tensor(0.0, device=joint_logits.device, requires_grad=False)

        # REINFORCE loss: maximize log_prob * advantage
        # This is equivalent to minimizing -(log_prob * advantage)
        if log_prob.item() == 0.0:
            loss = torch.tensor(0.0, device=joint_logits.device, requires_grad=False)
        else:
            loss = -(log_prob * advantage)

        return loss

    def forward(
        self,
        pending_jobs: List,
        running_jobs: List,
        now: float,
        total_gpus: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass: return (placement_logits, preemption_logits, wait_value)
        """
        if pending_jobs:
            pending_emb = self.encoder(pending_jobs, now, total_gpus)
            placement_logits = self.placement_head(pending_emb).squeeze(-1)
        else:
            placement_logits = torch.zeros(0)

        if running_jobs and pending_jobs:
            running_emb = self.encoder(running_jobs, now, total_gpus)
            best_pending_emb = pending_emb[torch.argmax(placement_logits):torch.argmax(placement_logits)+1]
            preempt_inputs = torch.cat([
                running_emb,
                best_pending_emb.expand(len(running_jobs), -1)
            ], dim=1)
            preemption_logits = self.preemption_head(preempt_inputs).squeeze(-1)
        else:
            preemption_logits = torch.zeros(len(running_jobs) if running_jobs else 0)

        wait_value = self.wait_value.unsqueeze(0)

        return placement_logits, preemption_logits, wait_value
