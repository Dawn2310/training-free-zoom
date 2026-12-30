"""Where the defects lie, and fixed against map-based placement of four windows (protocol section 12, 30/12/2026).

Exploratory, after every result of :mod:`sdzs.robustness`:

* the position of every defect region, and the part of it inside the four central windows, from the masks alone;
* Center-4 for VisualAD on MVTec AD and VisA, where only the views of the earlier policies were saved;
* Block-4 for every pair: the four neighbouring windows with the highest total score. They overlap like the
  central ones, so the two differ only in where the block lies.

The missing views are encoded once and saved next to the others. No check changes a locked setting.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Subset

from .config import Config
from .data.staging import dataset_frame, stage_prepared
from .data.store import EvalDataset, ImageStore
from .final_round import DEVELOPMENT, VALIDATION
from .fusion_study import _MasksOnly
from .geometry import window_boxes
from .robustness import (CENTRAL, EV, OTHER, STORED, VARIANTS, ZOOM, Job, Variant, _categories, _run_jobs, build,
                         detector_jobs)
from .sizes import size_bin_index
from .utils import resolve_workers

OUT = "placement"
PLACEMENTS = {**{name: VARIANTS[name] for name in ("full", "topk", "random")},
              "center": Variant("center"), "block": Variant("block")}


def region_positions(store: ImageStore, workers: int = 0) -> pd.DataFrame:
    """Size stratum, normalized centroid and share inside the central windows of every defect region."""
    frame = store.frame
    defective = frame.index[frame["image_label"].astype(int) == 1].tolist()
    data = Subset(EvalDataset(store, EV.region_merge), defective)
    rows = []
    for sample in DataLoader(data, batch_size=None, num_workers=workers):
        labels, count = sample["labels"].numpy(), sample["n_components"]
        if not count:
            continue
        height, width = labels.shape
        boxes = window_boxes(height, width, ZOOM.grid, ZOOM.overlap)
        (x0, y0), (x1, y1) = boxes[CENTRAL[0], :2].tolist(), boxes[CENTRAL[-1], 2:].tolist()
        area = np.bincount(labels.ravel(), minlength=count + 1)[1:]
        inside = np.bincount(labels[y0:y1, x0:x1].ravel(), minlength=count + 1)[1:]
        border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
        ys, xs = np.nonzero(labels)
        regions = labels[ys, xs]
        cy, cx = (np.bincount(regions, weights=axis + 0.5, minlength=count + 1)[1:] / area for axis in (ys, xs))
        image = frame.loc[sample["index"]]
        rows.append(pd.DataFrame({
            "category": image["category"], "image_id": image["image_id"], "component": np.arange(1, count + 1),
            "stratum": size_bin_index(area / labels.size, EV.size_edges), "area_frac": area / labels.size,
            "cx": cx / width, "cy": cy / height, "inside_center": inside / area,
            "on_border": np.isin(np.arange(1, count + 1), border)}))
    return pd.concat(rows, ignore_index=True)


def positions(cfg: Config) -> pd.DataFrame:
    """Regions of the categories that enter the results of the paper."""
    path = cfg.paths.runs / OUT / "positions.csv"
    if path.exists():
        return pd.read_csv(path)
    tables = []
    for dataset in (*DEVELOPMENT, VALIDATION):
        stage_prepared(cfg, [dataset])
        store = _MasksOnly(dataset_frame(cfg, dataset, _categories(cfg, dataset)), cfg.paths.prepared_local)
        tables.append(region_positions(store, resolve_workers(cfg.data.num_workers)).assign(dataset=dataset))
    table = pd.concat(tables, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def placement_jobs(cfg: Config) -> list[Job]:
    """Both detectors on the three datasets; the two jobs that encode new views come last."""
    names = {name: STORED[name] for name in PLACEMENTS if name in STORED}
    jobs = [replace(job, variants=PLACEMENTS, stored_names=names,
                    live=job.method == OTHER and job.dataset != VALIDATION) for job in detector_jobs(cfg)]
    return sorted(jobs, key=lambda job: job.live)


def package(cfg: Config, outs: tuple[str, ...]) -> Path:
    """Tables, replayed regions and image scores of the finished runs ``outs``, in ``runs/extensions.zip``."""
    runs = cfg.paths.runs
    target = runs / "extensions.zip"
    partial = target.with_suffix(".tmp")
    with ZipFile(partial, "w", ZIP_DEFLATED) as bundle:
        for out in outs:
            for path in sorted((runs / out).rglob("*")):
                if path.suffix in (".csv", ".json"):
                    bundle.write(path, path.relative_to(runs))
    partial.replace(target)
    return target


def run(cfg: Config, deadline: float | None = None) -> dict[str, pd.DataFrame] | None:
    """Positions, replays and tables; None when the deadline stopped it (run again to resume)."""
    found = positions(cfg)
    jobs = placement_jobs(cfg)
    if not _run_jobs(cfg, jobs, deadline, OUT):
        return None
    return {**build(cfg, jobs, OUT), "positions": found}
