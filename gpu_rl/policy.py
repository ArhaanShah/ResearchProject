from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn
from torch.distributions import Categorical

from gpu_rl import FEATURE_DIM


class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.net(x))


class CandidateActorCritic(nn.Module):
    def __init__(
        self,
        feature_dim: int = FEATURE_DIM,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.0,
        architecture: str = "residual",
    ):
        super().__init__()
        self.architecture = architecture
        if architecture == "legacy":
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
            return

        self.input = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=max(1, num_layers))
        self.actor = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.critic = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, candidate_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if candidate_features.dim() != 2:
            raise ValueError("candidate_features must have shape [num_candidates, feature_dim]")
        if self.architecture == "legacy":
            encoded = self.encoder(candidate_features)
            logits = self.actor(encoded).squeeze(-1)
            pooled = encoded.mean(dim=0)
            value = self.critic(pooled).squeeze(-1)
            return logits, value

        x = self.input(candidate_features)
        x = x.unsqueeze(0)
        encoded = self.encoder(x)
        encoded = encoded.squeeze(0)

        logits = self.actor(encoded).squeeze(-1)
        pooled = torch.cat([encoded.mean(dim=0), encoded.max(dim=0).values], dim=0)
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

