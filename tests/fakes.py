"""Synthetic data and a fake method for CPU tests (no checkpoints, no GPU)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from sdzs.methods.base import GridAdapter


class BlurAdapter(GridAdapter):
    """Sees brightness at a fixed 32 x 32 input resolution, like a ViT seeing patches.

    A bright 6 x 6 square on a 256 x 256 black image is mostly averaged away in the full
    view, but fills whole cells once a ~83 px window is zoomed to the same 32 x 32 input.
    """

    name = "blur"
    score_space = "prob"

    def __init__(self, resolution: int = 32, sharpness: float = 20.0):
        self.feature_grid = resolution
        self.input_size = resolution
        self.resolution = resolution
        self.sharpness = sharpness

    def encode(self, images, regions):
        side = (self.resolution, self.resolution)
        small = [F.interpolate(image.float().mean(0)[None, None] / 255.0, size=side, mode="area") for image in images]
        grids = torch.sigmoid((torch.cat(small)[:, 0] - 0.5) * self.sharpness)
        return grids, grids.amax(dim=(1, 2))

    def render(self, grids, sizes):
        return [F.interpolate(grid[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]
                for grid, size in zip(grids, sizes, strict=True)]


def square_image(height: int, width: int, square: tuple[int, int, int] | None) -> tuple[np.ndarray, np.ndarray]:
    """Black RGB image with an optional white square ``(y, x, side)`` and its mask."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=bool)
    if square is not None:
        y, x, side = square
        image[y:y + side, x:x + side] = 255
        mask[y:y + side, x:x + side] = True
    return image, mask


def write_prepared(root: Path, dataset: str, items: list[dict]) -> pd.DataFrame:
    """Write prepared images/masks and return a manifest-like frame for :class:`ImageStore`.

    ``items``: dicts with ``category``, ``name``, ``height``, ``width`` and ``square``
    (``None`` for a normal image).
    """
    rows = []
    for item in items:
        image, mask = square_image(item["height"], item["width"], item["square"])
        label = int(item["square"] is not None)
        image_id = f"{dataset}/{item['category']}/{'bad' if label else 'good'}/{item['name']}"
        image_path = f"images/{image_id}.png"
        (root / image_path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(root / image_path)
        mask_path = ""
        if label:
            mask_path = f"masks/{image_id}.png"
            (root / mask_path).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask.astype(np.uint8) * 255).save(root / mask_path)
        rows.append({"dataset": dataset, "category": item["category"], "image_id": image_id, "image_label": label,
                     "image_path": image_path, "mask_path": mask_path, "height": item["height"],
                     "width": item["width"], "prep_height": item["height"], "prep_width": item["width"]})
    return pd.DataFrame(rows).sort_values(["category", "image_id"]).reset_index(drop=True)
