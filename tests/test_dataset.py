"""Dataset and DataLoader checks using temporary image files."""

from pathlib import Path

import torch
from PIL import Image

from src.datasets.image_dataset import UnpairedImageDataset, create_dataloader


def _write_images(directory: Path, count: int, color_offset: int) -> None:
    directory.mkdir(parents=True)
    for index in range(count):
        color = (color_offset + index, 80, 160)
        Image.new("RGB", (12, 10), color).save(directory / f"{index:02d}.png")


def test_unpaired_dataset_loads_rgb_tensors(tmp_path: Path) -> None:
    domain_a = tmp_path / "domain_a"
    domain_b = tmp_path / "domain_b"
    _write_images(domain_a, count=2, color_offset=10)
    _write_images(domain_b, count=3, color_offset=100)

    dataset = UnpairedImageDataset(domain_a, domain_b, seed=7)
    sample = dataset[0]

    assert len(dataset) == 3
    assert sample["A"].shape == (3, 10, 12)
    assert sample["B"].shape == (3, 10, 12)
    assert sample["A"].dtype == torch.float32
    assert sample["A"].min() >= -1 and sample["A"].max() <= 1
    assert sample["B"].min() >= -1 and sample["B"].max() <= 1


def test_dataloader_batches_both_domains(tmp_path: Path) -> None:
    domain_a = tmp_path / "a"
    domain_b = tmp_path / "b"
    _write_images(domain_a, count=2, color_offset=20)
    _write_images(domain_b, count=2, color_offset=120)

    loader = create_dataloader(domain_a, domain_b, batch_size=2, shuffle=False, seed=1)
    batch = next(iter(loader))

    assert batch["A"].shape == (2, 3, 10, 12)
    assert batch["B"].shape == (2, 3, 10, 12)
