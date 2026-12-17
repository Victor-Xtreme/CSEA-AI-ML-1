"""Shape, loss, and gradient-flow checks for the complete CycleGAN."""

import torch

from src.models.cycle_gan import CycleGAN


def test_cycle_gan_forward_losses_and_gradients() -> None:
    # A compact model keeps this integration check suitable for a CPU.
    model = CycleGAN(base_channels=4, residual_blocks=1, replay_buffer_size=2)
    real_a = torch.randn(1, 3, 64, 64)
    real_b = torch.randn(1, 3, 64, 64)

    outputs = model(real_a, real_b)
    assert set(outputs) == {
        "fake_a", "fake_b", "reconstructed_a", "reconstructed_b", "identity_a", "identity_b"
    }
    assert all(image.shape == real_a.shape for image in outputs.values())

    generator_losses = model.generator_losses(real_a, real_b, outputs)
    assert set(generator_losses) == {
        "total", "adversarial_a2b", "adversarial_b2a", "cycle_a", "cycle_b", "identity_a", "identity_b"
    }
    assert all(torch.isfinite(loss) for loss in generator_losses.values())
    generator_losses["total"].backward()
    assert any(parameter.grad is not None for parameter in model.G_A2B.parameters())
    assert any(parameter.grad is not None for parameter in model.G_B2A.parameters())

    # Clear discriminator gradients from the generator-loss backward pass so
    # this assertion specifically checks the discriminator objective.
    model.D_A.zero_grad(set_to_none=True)
    model.D_B.zero_grad(set_to_none=True)
    discriminator_losses = model.discriminator_losses(real_a, real_b, outputs)
    assert set(discriminator_losses) == {"total", "d_a", "d_b"}
    assert all(torch.isfinite(loss) for loss in discriminator_losses.values())
    discriminator_losses["total"].backward()
    assert any(parameter.grad is not None for parameter in model.D_A.parameters())
    assert any(parameter.grad is not None for parameter in model.D_B.parameters())
