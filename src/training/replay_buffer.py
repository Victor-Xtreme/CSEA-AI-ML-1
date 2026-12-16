"""Replay buffer for stabilizing CycleGAN discriminator updates."""

from __future__ import annotations

import random

import torch


class ReplayBuffer:
    """Return a mixture of recent and previously generated images.

    The buffer stores individual images from batches. Once full, each incoming
    image has a 50% chance of replacing and returning an older image; otherwise
    the current image is returned. All returned images are detached from the
    generator's computation graph.
    """

    def __init__(self, max_size: int = 50) -> None:
        if max_size < 0:
            raise ValueError("max_size cannot be negative")
        self.max_size = max_size
        self.images: list[torch.Tensor] = []

    def query(self, batch: torch.Tensor) -> torch.Tensor:
        """Process an ``(N, C, H, W)`` batch and return detached images."""
        if batch.ndim != 4:
            raise ValueError(f"Expected a 4D image batch (N, C, H, W), got {tuple(batch.shape)}")

        returned: list[torch.Tensor] = []
        for image in batch.detach():
            current = image.unsqueeze(0).clone()
            if self.max_size == 0:
                returned.append(current)
            elif len(self.images) < self.max_size:
                self.images.append(current)
                returned.append(current)
            elif random.random() > 0.5:
                index = random.randrange(self.max_size)
                old_image = self.images[index].clone()
                self.images[index] = current
                returned.append(old_image)
            else:
                returned.append(current)

        return torch.cat(returned, dim=0)
