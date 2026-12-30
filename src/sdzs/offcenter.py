"""The crop policies when the product is not in the middle of the frame (protocol section 12, 30/12/2026).

Every image is cut to a rectangle of two thirds of its sides, anchored at one of its four corners. The corner
follows from the image id. The middle of the original frame moves to 1/4 or 3/4 of each side. No pixel is
synthetic, but the view is 1.5 times larger and part of the defects leaves the frame. Defects that touch the
border of the cut image are left out of the comparison, because the cut may have shortened them.

Thresholds, windows and strata are computed on the cut images as on any other image. Views are saved apart
from those of the original images.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import pandas as pd
import torch

from .config import Config
from .data.staging import dataset_frame, stage_prepared
from .data.store import ImageStore
from .evaluate import read_table
from .final_round import DEVELOPMENT, VALIDATION, _free, stage_config
from .methods.saved import SavedAdapter
from .pipeline import make_adapter
from .placement import PLACEMENTS, region_positions
from .robustness import METHOD, OTHER, Job, _categories, _folder, _stage, compare, run_job
from .utils import default_device, resolve_workers

OUT = "offcenter"
SIDE = 2 / 3
CONFIGS = {name: PLACEMENTS[name] for name in ("full", "topk", "center", "block")}
PAIRS = (*((METHOD, dataset) for dataset in (*DEVELOPMENT, VALIDATION)), (OTHER, VALIDATION))


class OffCenterStore(ImageStore):
    """Prepared images cut to one corner; an image whose defects were all cut away counts as normal."""

    def __init__(self, frame: pd.DataFrame, root: str | Path):
        super().__init__(frame, root)
        labels = self.frame["image_label"].astype(int)
        self.frame["image_label"] = [int(label and bool(self.eval_mask(i).any())) for i, label in enumerate(labels)]

    def _cut(self, i: int, values: torch.Tensor) -> torch.Tensor:
        corner = zlib.crc32(f"corner/{self.frame.at[i, 'image_id']}".encode()) % 4
        height, width = values.shape[-2:]
        h, w = round(height * SIDE), round(width * SIDE)
        y, x = (height - h) * (corner // 2), (width - w) * (corner % 2)
        return values[..., y:y + h, x:x + w].contiguous()

    def load_uint8(self, i: int) -> torch.Tensor:
        return self._cut(i, super().load_uint8(i))

    def eval_mask(self, i: int) -> torch.Tensor:
        return self._cut(i, super().eval_mask(i))


def offcenter_jobs(cfg: Config) -> list[Job]:
    return [Job(method, method, dataset, method, stage_config(cfg, _stage(dataset)), CONFIGS, None, {}, live=True)
            for method, dataset in PAIRS]


def whole_regions(regions: pd.DataFrame, positions: pd.DataFrame) -> pd.DataFrame:
    """Regions that do not touch the border of the cut image."""
    keys = ["image_id", "component"]
    joined = regions.merge(positions[[*keys, "on_border"]], on=keys, how="left", validate="many_to_one")
    if joined["on_border"].isna().any():
        raise RuntimeError("Regions without a position")
    return joined[~joined["on_border"].astype(bool)].drop(columns="on_border")


def run(cfg: Config, deadline: float | None = None) -> dict[str, pd.DataFrame] | None:
    """Encode the cut images and compare the policies; None when the deadline stopped it (run again to resume)."""
    root = cfg.paths.runs / OUT
    device = default_device()
    parts: dict[str, list[pd.DataFrame]] = {"levels": [], "contrasts": []}
    for job in offcenter_jobs(cfg):
        stage_prepared(cfg, [job.dataset])
        store = OffCenterStore(dataset_frame(cfg, job.dataset, _categories(cfg, job.dataset)),
                               cfg.paths.prepared_local)
        adapter = SavedAdapter(make_adapter(job.settings, job.method), cfg.paths.encodings / OUT)
        adapter.setup(device)
        folder = _folder(cfg, job, OUT)
        if not run_job(job, adapter, store, folder, device, deadline):
            return None
        path = root / f"positions_{job.dataset}.csv"
        if not path.exists():
            region_positions(store, resolve_workers(cfg.data.num_workers)).to_csv(path, index=False)
        regions = pd.concat([read_table(file) for file in sorted(folder.glob("*_regions.csv"))], ignore_index=True)
        for name, table in zip(parts, compare(whole_regions(regions, read_table(path))), strict=True):
            parts[name].append(table.assign(detector=job.detector, dataset=job.dataset))
        del adapter
        _free()
    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in parts.items()}
    for name, table in tables.items():
        table.to_csv(root / f"{name}.csv", index=False)
    return tables
