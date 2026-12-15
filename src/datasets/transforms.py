"""Image transforms shared by preprocessing and dataset loading."""

from __future__ import annotations

from PIL import Image, ImageOps


def preprocess_image(image: Image.Image, image_size: int = 256) -> Image.Image:
    """Convert to RGB and resize/crop to a square without distorting the image."""
    if image_size < 1:
        raise ValueError("image_size must be positive")
    image = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.fit(
        image,
        (image_size, image_size),
        method=Image.Resampling.BICUBIC,
        centering=(0.5, 0.5),
    )


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert an RGB PIL image to CHW float tensor normalized to [-1, 1]."""
    import torch

    image = image.convert("RGB")
    width, height = image.size
    values = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    tensor = values.reshape(height, width, 3).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
    return tensor
