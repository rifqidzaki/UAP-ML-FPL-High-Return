"""PyTorch Feedforward Neural Network (FNN / MLP) architecture for tabular classification."""

from __future__ import annotations

import torch
import torch.nn as nn


class FPLFeedforwardNN(nn.Module):
    """Multi-Layer Perceptron with BatchNorm, SiLU/ReLU, and Dropout for tabular FPL data."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (128, 64, 32),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_features = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_features, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_features = h_dim
        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
