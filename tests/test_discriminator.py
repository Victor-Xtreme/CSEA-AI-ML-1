"""Basic forward-pass checks for the PatchGAN discriminator."""

import torch

from src.models.discriminator import PatchDiscriminator


def test_discriminator_returns_patch_logits_and_gradients() -> None:
    discriminator = PatchDiscriminator(base_channels=8)
    image = torch.randn(2, 3, 64, 64, requires_grad=True)

    patch_logits = discriminator(image)

    # The five convolutions reduce a 64x64 image to a 6x6 patch-score grid.
    assert patch_logits.shape == (2, 1, 6, 6)
    assert torch.isfinite(patch_logits).all()

    patch_logits.mean().backward()
    assert image.grad is not None
    assert any(parameter.grad is not None for parameter in discriminator.parameters())
