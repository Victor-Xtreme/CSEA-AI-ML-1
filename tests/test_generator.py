"""Basic forward-pass checks for the ResNet generator."""

import torch

from src.models.generator import Generator


def test_generator_preserves_image_shape_and_range() -> None:
    # Smaller settings keep this check quick while exercising the full path.
    generator = Generator(base_channels=8, residual_blocks=1)
    image = torch.randn(2, 3, 64, 64)

    translated = generator(image)

    assert translated.shape == image.shape
    assert translated.min().item() >= -1.0
    assert translated.max().item() <= 1.0


def test_generator_passes_gradients_to_input_and_parameters() -> None:
    generator = Generator(base_channels=8, residual_blocks=1)
    image = torch.randn(1, 3, 64, 64, requires_grad=True)

    generator(image).mean().backward()

    assert image.grad is not None
    assert any(parameter.grad is not None for parameter in generator.parameters())
