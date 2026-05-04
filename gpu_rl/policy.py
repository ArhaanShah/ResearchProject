from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn
from torch.distributions import Categorical

from gpu_rl import FEATURE_DIM


class CandidateActorCritic(nn.Module):
    def __init__(self, feature_dim: int = FEATURE_DIM, hidden_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_dim, 1)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, candidate_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if candidate_features.dim() != 2:
            raise ValueError("candidate_features must have shape [num_candidates, feature_dim]")
        encoded = self.encoder(candidate_features)
        logits = self.actor(encoded).squeeze(-1)
        pooled = encoded.mean(dim=0)
        value = self.critic(pooled).squeeze(-1)
        return logits, value

    def act(self, candidate_features: torch.Tensor, deterministic: bool = False):
        logits, value = self.forward(candidate_features)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits) if deterministic else dist.sample()
        return action, dist.log_prob(action), value, dist.entropy()

    def evaluate_action(self, candidate_features: torch.Tensor, action: torch.Tensor):
        logits, value = self.forward(candidate_features)
        dist = Categorical(logits=logits)
        return dist.log_prob(action), value, dist.entropy()

