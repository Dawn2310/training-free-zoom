"""Pre- and post-processing shared by the CLIP-based adapters (no third-party code)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

OPENAI_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_STD = (0.26862954, 0.26130258, 0.27577711)


def square_batch(images: list[torch.Tensor], size: int, mean: tuple[float, ...] = OPENAI_MEAN,
                 std: tuple[float, ...] = OPENAI_STD) -> torch.Tensor:
    """``(n, 3, size, size)`` normalized float batch from uint8 ``(3, h, w)`` images.

    Each image is resized to a square with bicubic antialiasing on uint8 values, as the
    official ``Resize((size, size), BICUBIC)`` + ``ToTensor`` + ``Normalize`` on PIL images.
    """
    resized = [TF.resize(image, [size, size], InterpolationMode.BICUBIC, antialias=True) for image in images]
    batch = torch.stack(resized).float().div_(255.0)
    mean_t = torch.tensor(mean, device=batch.device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=batch.device).view(1, 3, 1, 1)
    return (batch - mean_t) / std_t


def _pad_symmetric(x: torch.Tensor, radius: int, dim: int) -> torch.Tensor:
    """Mirror padding that repeats the edge (``scipy.ndimage`` mode ``reflect``)."""
    n = x.shape[dim]
    if radius > n:
        raise ValueError(f"Gaussian radius {radius} exceeds the map side {n}")
    left = x.narrow(dim, 0, radius).flip(dim)
    right = x.narrow(dim, n - radius, radius).flip(dim)
    return torch.cat([left, x, right], dim)


def gaussian_blur(maps: torch.Tensor, sigma: float, truncate: float = 4.0) -> torch.Tensor:
    """``scipy.ndimage.gaussian_filter(m, sigma)`` of each ``(H, W)`` map in ``(n, H, W)``, on the maps' device."""
    if sigma <= 0:
        return maps
    radius = int(truncate * sigma + 0.5)
    offsets = torch.arange(-radius, radius + 1, device=maps.device, dtype=torch.float64)
    kernel = torch.exp(-0.5 * (offsets / sigma) ** 2)
    kernel = (kernel / kernel.sum()).to(maps.dtype)
    x = maps[:, None]
    x = F.conv2d(_pad_symmetric(x, radius, 3), kernel.view(1, 1, 1, -1))
    x = F.conv2d(_pad_symmetric(x, radius, 2), kernel.view(1, 1, -1, 1))
    return x[:, 0]


def resize_maps(maps: torch.Tensor, sizes: list[tuple[int, int]]) -> list[torch.Tensor]:
    """Bilinear resize of each map of ``(n, H, W)`` to its own ``(h, w)``."""
    return [F.interpolate(m[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]
            for m, size in zip(maps, sizes, strict=True)]
