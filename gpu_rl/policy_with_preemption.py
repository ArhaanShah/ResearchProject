"""
Policy with preemption support.

Action space: [place_job_0, place_job_1, ..., place_job_n, preempt_job_0, ..., preempt_job_m, wait]
"""
from __future__ import annotations
from typing import List, Optional, Tuple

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
        """Build edges between jobs."""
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

    def forward(self, jobs: List, now: float, total_gpus: int) -> torch.Tensor:
        """Encode jobs with graph structure."""
        if not jobs:
            return torch.zeros((0, self.hidden_dim), dtype=torch.float32)

        feats = self._job_features(jobs, now, total_gpus)
        emb = torch.relu(self.job_embed(feats))

        edges = self._build_edges(jobs)
        if edges:
            for layer in self.gnn_layers:
                agg = emb.clone()
                for i, j in edges:
                    neighbor_feats = torch.cat([emb[j:j+1], emb[i:i+1]], dim=1)
                    agg[i] = layer(neighbor_feats)
                emb = torch.relu(agg)

        return emb


class PreemptionPolicy(nn.Module):
    """
    Policy with preemption support.

    Action space: 
    - 0..n_pending-1: place_job_i
    - n_pending..n_pending+n_running-1: preempt_job_j
    - n_pending+n_running: wait
    """

    def __init__(self, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.encoder = JobGraphEncoder(5, hidden_dim, num_layers)

        # Placement value head
        self.placement_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # Preemption value head: score each running job
        self.preemption_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # Wait value
        self.wait_value = nn.Parameter(torch.tensor(-3.0))

        # Value head (critic)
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
        Select action from: place_job, preempt_job, or wait.

        Returns: (action_type, pending_idx, running_idx, log_prob, value_estimate)
        """
        # Encode pending jobs
        pending_emb = None
        if pending_jobs:
            pending_emb = self.encoder(pending_jobs, now, total_gpus)
            placement_logits = self.placement_head(pending_emb).squeeze(-1)
            n_pending = len(pending_jobs)
        else:
            placement_logits = torch.zeros(0, device=self.wait_value.device)
            n_pending = 0

        # Encode running jobs for preemption
        running_emb = None
        if running_jobs:
            running_emb = self.encoder(running_jobs, now, total_gpus)
            preemption_logits = self.preemption_head(running_emb).squeeze(-1)
            n_running = len(running_jobs)
        else:
            preemption_logits = torch.zeros(0, device=self.wait_value.device)
            n_running = 0

        # Build joint distribution: [place_0, ..., place_n, preempt_0, ..., preempt_m, wait]
        joint_logits_parts = []
        if n_pending > 0:
            joint_logits_parts.append(placement_logits)
        if n_running > 0:
            joint_logits_parts.append(preemption_logits)
        joint_logits_parts.append(self.wait_value.unsqueeze(0))

        joint_logits = torch.cat(joint_logits_parts, dim=0)
        joint_probs = F.softmax(joint_logits, dim=0)
        dist = torch.distributions.Categorical(probs=joint_probs)

        # Sample or argmax
        if deterministic:
            action_idx = torch.argmax(joint_logits).item()
        else:
            action_idx = dist.sample().item()

        # Compute log_prob
        log_prob = dist.log_prob(torch.tensor(action_idx, device=joint_logits.device))

        # Compute value estimate: mean over all jobs
        state_parts = []
        if pending_emb is not None and len(pending_emb) > 0:
            state_parts.append(pending_emb.mean(dim=0, keepdim=True))
        if running_emb is not None and len(running_emb) > 0:
            state_parts.append(running_emb.mean(dim=0, keepdim=True))

        if state_parts:
            state_emb = torch.cat(state_parts, dim=0).mean(dim=0)
        else:
            state_emb = torch.zeros(self.hidden_dim, dtype=torch.float32, device=self.wait_value.device)
        
        value_estimate = self.value_head(state_emb.unsqueeze(0)).squeeze(0)

        # Decode action
        if action_idx < n_pending:
            action_type = "place"
            pending_idx = action_idx
            running_idx = None
        elif action_idx < n_pending + n_running:
            action_type = "preempt"
            pending_idx = None
            running_idx = action_idx - n_pending
        else:
            action_type = "wait"
            pending_idx = None
            running_idx = None

        return action_type, pending_idx, running_idx, log_prob, value_estimate
