"""Checks for replay buffer capacity and gradient detachment."""

import pytest
import torch

from src.training import ReplayBuffer


def test_replay_buffer_stores_images_and_returns_detached_batch() -> None:
    buffer = ReplayBuffer(max_size=2)
    batch = torch.randn(2, 3, 8, 8, requires_grad=True)

    returned = buffer.query(batch)

    assert len(buffer.images) == 2
    assert returned.shape == batch.shape
    assert not returned.requires_grad


def test_zero_capacity_returns_detached_images_without_storing() -> None:
    buffer = ReplayBuffer(max_size=0)
    batch = torch.randn(1, 3, 8, 8, requires_grad=True)

    returned = buffer.query(batch)

    assert len(buffer.images) == 0
    assert returned.shape == batch.shape
    assert not returned.requires_grad


def test_replay_buffer_rejects_non_image_batches() -> None:
    buffer = ReplayBuffer(max_size=2)

    with pytest.raises(ValueError, match="4D image batch"):
        buffer.query(torch.randn(3, 8, 8))
