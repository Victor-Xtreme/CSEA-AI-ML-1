"""Loss functions used to train CycleGAN."""

from __future__ import annotations

import torch
from torch import nn


class AdversarialLoss(nn.Module):
    """Least-squares GAN loss for discriminator patch logits.

    ``is_real=True`` asks predictions to approach 1. ``is_real=False`` asks
    them to approach 0. The generator uses the real target for its fakes.
    """

    def __init__(self) -> None:
        super().__init__()
        self.loss = nn.MSELoss()

    def forward(self, prediction: torch.Tensor, is_real: bool) -> torch.Tensor:
        target_value = 1.0 if is_real else 0.0
        target = torch.full_like(prediction, fill_value=target_value)
        return self.loss(prediction, target)


class CycleConsistencyLoss(nn.Module):
    """Measure how much a round-trip translation changes the input image."""

    def __init__(self) -> None:
        super().__init__()
        self.loss = nn.L1Loss()

    def forward(self, reconstructed: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
        return self.loss(reconstructed, original)


class IdentityLoss(nn.Module):
    """Measure whether a generator preserves images already in its target domain."""

    def __init__(self) -> None:
        super().__init__()
        self.loss = nn.L1Loss()

    def forward(self, unchanged: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
        return self.loss(unchanged, original)
