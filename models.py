"""Small click and conditional-conversion models for the Modal pilot."""

import torch
from torch import Tensor, nn


class LinearTwoHead(nn.Module):
    """Two logistic heads over one-hot categorical inputs."""

    def __init__(self, vocabulary_size: int) -> None:
        super().__init__()
        self.click_weights = nn.Embedding(vocabulary_size, 1, padding_idx=0)
        self.conversion_weights = nn.Embedding(vocabulary_size, 1, padding_idx=0)
        self.click_bias = nn.Parameter(torch.zeros(1))
        self.conversion_bias = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.click_weights.weight)
        nn.init.zeros_(self.conversion_weights.weight)

    def forward(self, categories: Tensor) -> tuple[Tensor, Tensor]:
        click_score = self.click_weights(categories).sum(dim=1).squeeze(-1) + self.click_bias
        conversion_score = (
            self.conversion_weights(categories).sum(dim=1).squeeze(-1)
            + self.conversion_bias
        )
        return torch.sigmoid(click_score), torch.sigmoid(conversion_score)


class SharedBottom(nn.Module):
    """Shared representation followed by task-specific logistic heads."""

    def __init__(self, vocabulary_size: int, field_count: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 8, padding_idx=0)
        self.bottom = nn.Sequential(
            nn.Linear(field_count * 8, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.click_head = nn.Linear(32, 1)
        self.conversion_head = nn.Linear(32, 1)

    def forward(self, categories: Tensor) -> tuple[Tensor, Tensor]:
        features = self.embedding(categories).flatten(start_dim=1)
        shared = self.bottom(features)
        return (
            torch.sigmoid(self.click_head(shared).squeeze(-1)),
            torch.sigmoid(self.conversion_head(shared).squeeze(-1)),
        )


class DirectJoint(nn.Module):
    """Single-task joint-conversion head over the shared-bottom representation."""

    def __init__(self, vocabulary_size: int, field_count: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 8, padding_idx=0)
        self.bottom = nn.Sequential(
            nn.Linear(field_count * 8, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.joint_head = nn.Linear(32, 1)

    def forward(self, categories: Tensor) -> Tensor:
        features = self.embedding(categories).flatten(start_dim=1)
        shared = self.bottom(features)
        return torch.sigmoid(self.joint_head(shared).squeeze(-1))


class MultiGateMixtureOfExperts(nn.Module):
    """Three shared experts with a separate softmax gate for each task."""

    def __init__(self, vocabulary_size: int, field_count: int) -> None:
        super().__init__()
        feature_width = field_count * 8
        self.embedding = nn.Embedding(vocabulary_size, 8, padding_idx=0)
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.Linear(feature_width, 32), nn.ReLU()) for _ in range(3)]
        )
        self.click_gate = nn.Linear(feature_width, 3)
        self.conversion_gate = nn.Linear(feature_width, 3)
        self.click_head = nn.Linear(32, 1)
        self.conversion_head = nn.Linear(32, 1)

    def forward(self, categories: Tensor) -> tuple[Tensor, Tensor]:
        features = self.embedding(categories).flatten(start_dim=1)
        expert_outputs = torch.stack([expert(features) for expert in self.experts], dim=1)
        click_weights = torch.softmax(self.click_gate(features), dim=1).unsqueeze(-1)
        conversion_weights = torch.softmax(self.conversion_gate(features), dim=1).unsqueeze(-1)
        click_features = (expert_outputs * click_weights).sum(dim=1)
        conversion_features = (expert_outputs * conversion_weights).sum(dim=1)
        return (
            torch.sigmoid(self.click_head(click_features).squeeze(-1)),
            torch.sigmoid(self.conversion_head(conversion_features).squeeze(-1)),
        )
