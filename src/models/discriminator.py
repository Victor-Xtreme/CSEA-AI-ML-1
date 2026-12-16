"""PatchGAN discriminator used by CycleGAN."""

from __future__ import annotations

import torch
from torch import nn


class PatchDiscriminator(nn.Module):
    """Classify overlapping image patches as real or generated.

    The output is a grid of logits, one for each receptive patch, rather than
    one real/fake value for the whole image.
    """

    def __init__(self, input_channels: int = 3, base_channels: int = 64) -> None:
        super().__init__()
        self.model = nn.Sequential(
            # First block downsamples the image and extracts basic features.
            nn.Conv2d(input_channels, base_channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            # Each block downsamples again and increases feature depth.
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # These stride-1 blocks produce a dense grid of patch scores.
            nn.Conv2d(base_channels * 4, base_channels * 8, kernel_size=4, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(base_channels * 8),
            nn.LeakyReLU(0.2, inplace=True),

            # One raw logit per patch. No sigmoid: the loss will consume logits.
            nn.Conv2d(base_channels * 8, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(image)
