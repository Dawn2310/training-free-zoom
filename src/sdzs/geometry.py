"""Image geometry: sizes, zoom windows and masks.

Windows are defined in normalized coordinates, rounded once to image pixels, and the
rounded boxes (``x0, y0, x1, y1``, end-exclusive, row-major order) are the ones used for
cropping, IoU constraints and fusion.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


def fit_longest_side(height: int, width: int, max_side: int) -> tuple[int, int]:
    """Size after shrinking so the longest side is at most ``max_side`` (never enlarges)."""
    scale = min(1.0, max_side / max(height, width))
    return max(1, round_half_up(height * scale)), max(1, round_half_up(width * scale))


def window_axis_bounds(grid: int, overlap: float) -> list[tuple[float, float]]:
    """Continuous ``[start, end)`` of ``grid`` equal segments covering ``[0, 1]`` with overlap.

    With 4 windows and 30% overlap: length = 1/3.1 and stride = 0.7/3.1.
    """
    length = 1.0 / (1.0 + (grid - 1) * (1.0 - overlap))
    stride = length * (1.0 - overlap)
    return [(i * stride, i * stride + length) for i in range(grid)]


def window_boxes(height: int, width: int, grid: int, overlap: float) -> torch.Tensor:
    """Pixel boxes ``(grid * grid, 4)`` as ``x0, y0, x1, y1`` in row-major order."""
    bounds = window_axis_bounds(grid, overlap)
    xs = [(round_half_up(a * width), min(width, round_half_up(b * width))) for a, b in bounds]
    ys = [(round_half_up(a * height), min(height, round_half_up(b * height))) for a, b in bounds]
    return torch.tensor([[x0, y0, x1, y1] for (y0, y1) in ys for (x0, x1) in xs], dtype=torch.long)


def box_iou(boxes: torch.Tensor) -> torch.Tensor:
    b = boxes.double()
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = torch.maximum(b[:, None, :2], b[None, :, :2])
    rb = torch.minimum(b[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(dim=2)
    return inter / (area[:, None] + area[None, :] - inter)


def downsample_mask_any(mask: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
    """Boolean downsampling that keeps every defect pixel's footprint (like max-pooling)."""
    if tuple(mask.shape) == tuple(out_hw):
        return mask.bool()
    return F.interpolate(mask[None, None].float(), size=out_hw, mode="area")[0, 0] > 0
