"""Checks for the adversarial, cycle, and identity losses."""

import torch

from src.losses import AdversarialLoss, CycleConsistencyLoss, IdentityLoss


def test_adversarial_loss_targets_real_and_fake_logits() -> None:
    loss = AdversarialLoss()
    real_logits = torch.ones(2, 1, 4, 4)
    fake_logits = torch.zeros(2, 1, 4, 4)

    assert loss(real_logits, is_real=True).item() == 0
    assert loss(fake_logits, is_real=False).item() == 0
    assert loss(fake_logits, is_real=True).item() == 1


def test_cycle_and_identity_losses_measure_l1_distance() -> None:
    original = torch.zeros(1, 3, 8, 8)
    same = torch.zeros_like(original)
    different = torch.ones_like(original)

    assert CycleConsistencyLoss()(same, original).item() == 0
    assert CycleConsistencyLoss()(different, original).item() == 1
    assert IdentityLoss()(same, original).item() == 0
    assert IdentityLoss()(different, original).item() == 1
