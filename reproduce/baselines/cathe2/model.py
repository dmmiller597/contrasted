"""CATHe2-style feed-forward superfamily classifier (PyTorch).

Matches Mouret & Abbass, Biol Methods Protoc (2025): two Dense(2048) blocks
(LeakyReLU + BatchNorm + Dropout) then a linear softmax head.
"""

from __future__ import annotations

import torch
from torch import nn


class Cathe2ANN(nn.Module):
    """CATH superfamily classifier on frozen pLM embeddings (softmax head)."""

    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        *,
        hidden_dim: int = 2048,
        n_blocks: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if n_blocks < 1:
            raise ValueError(f"n_blocks must be >= 1, got {n_blocks}")
        layers: list[nn.Module] = []
        dim = input_dim
        for _ in range(n_blocks):
            layers.extend(
                [
                    nn.Linear(dim, hidden_dim),
                    nn.LeakyReLU(inplace=True),
                    nn.BatchNorm1d(hidden_dim),
                    nn.Dropout(dropout),
                ]
            )
            dim = hidden_dim
        layers.append(nn.Linear(dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
