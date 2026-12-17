"""Unpaired image dataset and DataLoader helpers for CycleGAN."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Callable

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from .transforms import image_to_tensor

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class UnpairedImageDataset(Dataset):
    """Load independently sampled images from domain A and domain B.

    The dataset length is the larger domain size. Domain B is sampled randomly
    for every access, so pairs do not imply a semantic correspondence.
    """

    def __init__(
        self,
        domain_a_dir: str | Path,
        domain_b_dir: str | Path,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        seed: int | None = None,
    ) -> None:
        self.domain_a_paths = self._image_paths(domain_a_dir)
        self.domain_b_paths = self._image_paths(domain_b_dir)
        if not self.domain_a_paths or not self.domain_b_paths:
            raise ValueError("Both domains must contain at least one supported image")
        self.transform = transform or image_to_tensor
        self._random = random.Random(seed)

    @staticmethod
    def _image_paths(directory: str | Path) -> list[Path]:
        directory = Path(directory)
        if not directory.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {directory}")
        return sorted(
            path for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

    def __len__(self) -> int:
        return max(len(self.domain_a_paths), len(self.domain_b_paths))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        path_a = self.domain_a_paths[index % len(self.domain_a_paths)]
        path_b = self.domain_b_paths[self._random.randrange(len(self.domain_b_paths))]
        with Image.open(path_a) as image_a:
            image_a = image_a.convert("RGB")
            tensor_a = self.transform(image_a)
        with Image.open(path_b) as image_b:
            image_b = image_b.convert("RGB")
            tensor_b = self.transform(image_b)
        return {"A": tensor_a, "B": tensor_b}


def create_dataloader(
    domain_a_dir: str | Path,
    domain_b_dir: str | Path,
    batch_size: int = 1,
    shuffle: bool = True,
    num_workers: int = 0,
    seed: int | None = None,
    drop_last: bool = False,
    pin_memory: bool = False,
) -> DataLoader:
    """Build a DataLoader yielding batches with ``A`` and ``B`` tensors."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    dataset = UnpairedImageDataset(domain_a_dir, domain_b_dir, seed=seed)
    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
        generator=generator,
    )
