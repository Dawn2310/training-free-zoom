"""Read prepared images and masks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from ..geometry import downsample_mask_any
from ..sizes import defect_components, defect_regions
from .prepare import read_binary_mask


class ImageStore:
    """Prepared RGB images as uint8 tensors and their masks.

    ``eval_mask`` brings the native mask to the prepared image size with an "any" rule,
    so a defect component never disappears when an image was shrunk.
    """

    def __init__(self, frame: pd.DataFrame, root: str | Path):
        self.frame = frame.reset_index(drop=True)
        self.root = Path(root)

    def __len__(self) -> int:
        return len(self.frame)

    def row(self, i: int) -> dict:
        return self.frame.iloc[i].to_dict()

    def load_uint8(self, i: int) -> torch.Tensor:
        """``(3, H, W)`` uint8 RGB at the prepared size."""
        with Image.open(self.root / self.frame.at[i, "image_path"]) as image:
            array = np.asarray(image.convert("RGB"))
        return torch.from_numpy(array.copy()).permute(2, 0, 1)

    def load_mask(self, i: int) -> torch.Tensor:
        """Boolean ``(height, width)`` at native resolution; all false for normal images."""
        path = self.frame.at[i, "mask_path"]
        if isinstance(path, str) and path:
            return torch.from_numpy(read_binary_mask(self.root / path))
        return torch.zeros(int(self.frame.at[i, "height"]), int(self.frame.at[i, "width"]), dtype=torch.bool)

    def eval_mask(self, i: int) -> torch.Tensor:
        """Boolean mask at the prepared image size."""
        out_hw = (int(self.frame.at[i, "prep_height"]), int(self.frame.at[i, "prep_width"]))
        return downsample_mask_any(self.load_mask(i), out_hw)


class EvalDataset(Dataset):
    """Image and mask labels at the prepared size, computed in CPU workers.

    ``labels``/``n_components``: defect regions (strata, detection, stratified metrics);
    ``std_labels``/``n_std``: standard 8-connected components (overall AUPRO).
    """

    def __init__(self, store: ImageStore, region_merge: int):
        self.store = store
        self.region_merge = region_merge

    def __len__(self) -> int:
        return len(self.store)

    def __getitem__(self, i: int) -> dict:
        mask = self.store.eval_mask(i).numpy()
        regions, n_regions = defect_regions(mask, self.region_merge)
        components, n_components = defect_components(mask)
        return {"index": i, "image": self.store.load_uint8(i), "labels": torch.from_numpy(regions),
                "n_components": n_regions, "std_labels": torch.from_numpy(components), "n_std": n_components}
