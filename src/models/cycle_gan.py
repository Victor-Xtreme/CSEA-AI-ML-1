"""CycleGAN networks and loss calculations."""

from __future__ import annotations

import torch
from torch import nn

from src.losses import AdversarialLoss, CycleConsistencyLoss, IdentityLoss
from src.training import ReplayBuffer
from .discriminator import PatchDiscriminator
from .generator import Generator


class CycleGAN(nn.Module):
    """Two generators and two discriminators for unpaired image translation."""

    def __init__(
        self,
        input_channels: int = 3,
        base_channels: int = 64,
        residual_blocks: int = 9,
        lambda_cycle: float = 10.0,
        lambda_identity: float = 5.0,
        replay_buffer_size: int = 50,
    ) -> None:
        super().__init__()
        self.G_A2B = Generator(input_channels, input_channels, base_channels, residual_blocks)
        self.G_B2A = Generator(input_channels, input_channels, base_channels, residual_blocks)
        self.D_A = PatchDiscriminator(input_channels, base_channels)
        self.D_B = PatchDiscriminator(input_channels, base_channels)

        self.adversarial_loss = AdversarialLoss()
        self.cycle_loss = CycleConsistencyLoss()
        self.identity_loss = IdentityLoss()
        self.lambda_cycle = lambda_cycle
        self.lambda_identity = lambda_identity

        self.fake_a_buffer = ReplayBuffer(replay_buffer_size)
        self.fake_b_buffer = ReplayBuffer(replay_buffer_size)

    def forward(self, real_a: torch.Tensor, real_b: torch.Tensor) -> dict[str, torch.Tensor]:
        """Translate each domain and reconstruct the original images."""
        fake_b = self.G_A2B(real_a)
        reconstructed_a = self.G_B2A(fake_b)
        fake_a = self.G_B2A(real_b)
        reconstructed_b = self.G_A2B(fake_a)

        identity_a = self.G_B2A(real_a)
        identity_b = self.G_A2B(real_b)

        return {
            "fake_a": fake_a,
            "fake_b": fake_b,
            "reconstructed_a": reconstructed_a,
            "reconstructed_b": reconstructed_b,
            "identity_a": identity_a,
            "identity_b": identity_b,
        }

    def generator_losses(
        self,
        real_a: torch.Tensor,
        real_b: torch.Tensor,
        outputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Calculate adversarial, cycle, identity, and total generator losses."""
        adversarial_a2b = self.adversarial_loss(self.D_B(outputs["fake_b"]), is_real=True)
        adversarial_b2a = self.adversarial_loss(self.D_A(outputs["fake_a"]), is_real=True)

        cycle_a = self.cycle_loss(outputs["reconstructed_a"], real_a) * self.lambda_cycle
        cycle_b = self.cycle_loss(outputs["reconstructed_b"], real_b) * self.lambda_cycle
        identity_a = self.identity_loss(outputs["identity_a"], real_a) * self.lambda_identity
        identity_b = self.identity_loss(outputs["identity_b"], real_b) * self.lambda_identity

        total = adversarial_a2b + adversarial_b2a + cycle_a + cycle_b + identity_a + identity_b
        return {
            "total": total,
            "adversarial_a2b": adversarial_a2b,
            "adversarial_b2a": adversarial_b2a,
            "cycle_a": cycle_a,
            "cycle_b": cycle_b,
            "identity_a": identity_a,
            "identity_b": identity_b,
        }

    def discriminator_losses(
        self,
        real_a: torch.Tensor,
        real_b: torch.Tensor,
        outputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Calculate discriminator losses using replay-buffered generated images."""
        fake_a = self.fake_a_buffer.query(outputs["fake_a"])
        fake_b = self.fake_b_buffer.query(outputs["fake_b"])

        loss_d_a_real = self.adversarial_loss(self.D_A(real_a), is_real=True)
        loss_d_a_fake = self.adversarial_loss(self.D_A(fake_a), is_real=False)
        loss_d_a = (loss_d_a_real + loss_d_a_fake) * 0.5

        loss_d_b_real = self.adversarial_loss(self.D_B(real_b), is_real=True)
        loss_d_b_fake = self.adversarial_loss(self.D_B(fake_b), is_real=False)
        loss_d_b = (loss_d_b_real + loss_d_b_fake) * 0.5

        return {"total": loss_d_a + loss_d_b, "d_a": loss_d_a, "d_b": loss_d_b}
