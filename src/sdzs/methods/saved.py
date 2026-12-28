"""Keep the score grids of every encoded view, so later runs need no GPU.

One ``.npz`` per category holds the grid and the image score of each view that was
encoded (about 5 kB per view). The folder name depends on the method's fingerprint, so
another checkpoint or resolution never reads these files. Maps are always rendered from
the grids, whether the view was encoded now or earlier.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..utils import get_logger, save_json
from .base import Adapter, GridAdapter, Prediction, Region, input_sizes

View = tuple[str, Region, tuple[int, int]]  # image id, region in the image, input height and width


class SavedAdapter(Adapter):
    """Serve the views found in ``root``; encode, keep and save the others.

    The wrapped method is set up at the first view that is missing.
    """

    def __init__(self, method: GridAdapter, root: str | Path, *, read_only: bool = False):
        self.method = method
        self.read_only = read_only
        self.name, self.score_space, self.feature_grid = method.name, method.score_space, method.feature_grid
        self.input_size = method.input_size
        digest = hashlib.sha1(json.dumps(method.fingerprint(), sort_keys=True).encode()).hexdigest()[:10]
        self.root = Path(root) / f"{method.name}_{digest}"
        self.views: dict[View, tuple[np.ndarray, float]] = {}
        self.encoded = 0  # views encoded by this object
        self.unsaved = False
        self.is_set_up = False
        self.prepared_for: tuple[str, str] | None = None  # category the wrapped method is ready for

    def fingerprint(self) -> dict:
        return self.method.fingerprint()

    def set_category(self, dataset: str, category: str) -> None:
        self.category = (dataset, category)
        self.path = self.root / dataset / f"{category}.npz"
        self.views, self.unsaved = {}, False
        if self.path.exists():
            with np.load(self.path) as data:
                keys = zip(data["image_id"].tolist(), map(tuple, data["region"].tolist()),
                           map(tuple, data["size"].tolist()), strict=True)
                self.views = dict(zip(keys, zip(data["grid"], data["score"].tolist(), strict=True), strict=True))
            get_logger().info("%s/%s: %d saved views", dataset, category, len(self.views))

    def set_image(self, image_id: str) -> None:
        self.image_id = image_id

    def predict(self, images: list[torch.Tensor], regions: list[Region],
                sizes: list[tuple[int, int]] | None = None) -> Prediction:
        """Views are keyed by their input size, so a shrunken crop never reads the grid of the full-resolution one."""
        inputs = input_sizes(images)
        keys = [(self.image_id, tuple(region), size) for region, size in zip(regions, inputs, strict=True)]
        missing = [i for i, key in enumerate(keys) if key not in self.views]
        if missing:
            if self.read_only:
                raise FileNotFoundError(f"Missing saved view {keys[missing[0]]} in {self.path} (read-only replay)")
            self._prepare()
            grids, scores = self.method.encode([images[i] for i in missing], [regions[i] for i in missing])
            for i, grid, score in zip(missing, grids.float().cpu().numpy(), scores.tolist(), strict=True):
                self.views[keys[i]] = (grid, score)
            self.encoded += len(missing)
            self.unsaved = True
        grids = torch.from_numpy(np.stack([self.views[key][0] for key in keys])).to(images[0].device)
        scores = torch.tensor([self.views[key][1] for key in keys])
        return Prediction(self.method.render(grids, sizes or inputs), scores)

    def _prepare(self) -> None:
        if not self.is_set_up:
            self.method.setup(self.device)
            self.is_set_up = True
        if self.prepared_for != self.category:
            self.method.set_category(*self.category)
            self.prepared_for = self.category

    def flush(self) -> None:
        if not self.unsaved:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        save_json(self.fingerprint(), self.root / "method.json")
        ids, regions, sizes = zip(*self.views, strict=True)
        grids, scores = zip(*self.views.values(), strict=True)
        partial = self.path.with_suffix(".tmp.npz")
        np.savez_compressed(partial, image_id=np.array(ids), region=np.array(regions, dtype=np.float64),
                            size=np.array(sizes), grid=np.stack(grids), score=np.array(scores, dtype=np.float64))
        partial.replace(self.path)
        self.unsaved = False
