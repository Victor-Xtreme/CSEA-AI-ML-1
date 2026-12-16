"""Building blocks for the CycleGAN image generator."""

from __future__ import annotations

import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Two convolutions with a skip connection; input and output shapes match."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return image + self.layers(image)


class Generator(nn.Module):
    """ResNet generator that maps one RGB image domain to another."""

    def __init__(
        self,
        input_channels: int = 3,
        output_channels: int = 3,
        base_channels: int = 64,
        residual_blocks: int = 9,
    ) -> None:
        super().__init__()
        if residual_blocks < 0:
            raise ValueError("residual_blocks cannot be negative")

        layers: list[nn.Module] = [
            # Keep the image size while expanding RGB pixels into features.
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, base_channels, kernel_size=7, bias=False),
            nn.InstanceNorm2d(base_channels),
            nn.ReLU(inplace=True),
        ]

        # Reduce 256x256 -> 128x128 -> 64x64, doubling feature channels each time.
        channels = base_channels
        for _ in range(2):
            layers.extend(
                [
                    nn.Conv2d(channels, channels * 2, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.InstanceNorm2d(channels * 2),
                    nn.ReLU(inplace=True),
                ]
            )
            channels *= 2

        # At 256x256 input, these blocks process a 64x64 feature map.
        layers.extend(ResidualBlock(channels) for _ in range(residual_blocks))

        # Restore the spatial size: 64x64 -> 128x128 -> 256x256.
        for _ in range(2):
            layers.extend(
                [
                    nn.ConvTranspose2d(
                        channels,
                        channels // 2,
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        output_padding=1,
                        bias=False,
                    ),
                    nn.InstanceNorm2d(channels // 2),
                    nn.ReLU(inplace=True),
                ]
            )
            channels //= 2

        # Return to RGB and constrain pixels to the dataset's [-1, 1] range.
        layers.extend(
            [
                nn.ReflectionPad2d(3),
                nn.Conv2d(channels, output_channels, kernel_size=7),
                nn.Tanh(),
            ]
        )
        self.model = nn.Sequential(*layers)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(image)
