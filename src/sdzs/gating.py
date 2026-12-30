"""Zoom only where the full view asks for it (protocol section 12, 30/12/2026).

Top-4 always spends four crops and re-encodes parts of large defects. A gate uses the full-view map alone:

* window gate: a Top-4 window is encoded only if one of its pixels reaches the full-view threshold at a loose
  false-positive rate; an image without such a window costs one pass;
* protection of large predictions: components of the full-view prediction at the 1% operating point that cover
  at least 2% of the image keep their full-view logits (``region``), or cancel the zoom of the image (``image``).

Nothing is trained and nothing is encoded: every window belongs to the saved Top-4 set. One gate is chosen on
the pilot categories of both detectors by :func:`choose`, saved, and only then applied to the other categories.
Every candidate is reported.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from .config import Config
from .data.store import ImageStore
from .evaluate import read_table
from .final_round import DEVELOPMENT, stage_config
from .fusion_study import PILOT
from .methods.saved import SavedAdapter
from .metrics import threshold_at_fpr
from .robustness import (EV, METHOD, OTHER, STORED, VARIANTS, ZOOM, Job, Replay, Variant, _run_jobs, build,
                         detector_jobs, replay_category)
from .sizes import EIGHT_CONNECTED
from .standard_table import PILOT_RUN
from .utils import RunPaths, get_logger, save_json
from .zoom import encode_full, encode_windows, fuse

OUT = "gating"
PILOT_OUT = f"{OUT}/pilot"
LARGE = EV.size_edges[-1]  # area fraction of an L defect
MIN_KEPT = 0.9  # share of the small-defect gain of Top-4 that a gate must keep on the pilot categories
MAX_LARGE_LOSS = 0.005  # largest accepted loss of L sIoU against the full view


@dataclass(frozen=True)
class Gate:
    """Top-4 restricted by the full view; the defaults change nothing."""

    fpr: float | None = None  # a window needs a pixel above the full-view threshold at this rate
    protect: str = ""  # "", "region" or "image"


GATES = {"_".join(filter(None, (f"gate{fpr:g}" if fpr else "", protect))): Gate(fpr, protect)
         for fpr in (None, 0.01, 0.02, 0.05) for protect in ("", "region", "image") if fpr or protect}
CONFIGS = {"full": VARIANTS["full"], "topk": VARIANTS["topk"], **GATES}


def large_prediction(predicted: torch.Tensor) -> torch.Tensor:
    """Pixels of the 8-connected components that cover at least ``LARGE`` of the image."""
    components, _ = ndimage.label(predicted.cpu().numpy(), structure=EIGHT_CONNECTED)
    keep = np.bincount(components.ravel()) >= LARGE * components.size
    keep[0] = False
    return torch.from_numpy(keep[components]).to(predicted.device)


class GatedReplay(Replay):
    """Full view, Top-4 and every gate for one image; ``thresholds`` of the full view by false-positive rate."""

    def __init__(self, adapter: SavedAdapter, variants: dict[str, Variant | Gate], thresholds: dict[float, float]):
        super().__init__(adapter, {name: v for name, v in variants.items() if isinstance(v, Variant)})
        self.gates = {name: v for name, v in variants.items() if isinstance(v, Gate)}
        self.variants = variants
        self.thresholds = thresholds

    def maps(self, image: torch.Tensor, image_id: str) -> Iterator[tuple[str, torch.Tensor]]:
        self.adapter.set_image(image_id)
        base = encode_full(self.adapter, image, EV.prob_eps)[0]
        boxes, windows = self._windows(base, image_id)
        chosen = windows["topk"]
        views = encode_windows(self.adapter, image, base, boxes, sorted(chosen), ZOOM, EV.prob_eps)
        peaks = {w: float(base[y0:y1, x0:x1].max()) for w in chosen for x0, y0, x1, y1 in [boxes[w].tolist()]}
        large = large_prediction(base >= self.thresholds[EV.pixel_fpr])
        active = {"full": (), "topk": chosen}
        for name, gate in self.gates.items():
            blocked = gate.protect == "image" and bool(large.any())
            active[name] = tuple(w for w in chosen if not blocked
                                 and (gate.fpr is None or peaks[w] >= self.thresholds[gate.fpr]))
        self.encodes = {name: 1 + len(active[name]) for name in self.variants}
        for name, variant in self.variants.items():
            fused = fuse(views, active[name], ZOOM.lam)
            keeps_large = isinstance(variant, Gate) and variant.protect == "region"
            yield name, torch.where(large, base, fused) if keeps_large else fused


def gated_replay(adapter: SavedAdapter, variants: dict[str, Variant | Gate], store: ImageStore, indices: list[int],
                 device: torch.device, workers: int) -> GatedReplay:
    """The replay of one category, with the thresholds of its full view."""
    full = Replay(adapter, {"full": VARIANTS["full"]})
    state = replay_category(full, store, indices, device, workers)[2]["full"]
    rates = {EV.pixel_fpr, *(v.fpr for v in variants.values() if isinstance(v, Gate) and v.fpr)}
    return GatedReplay(adapter, variants, {fpr: threshold_at_fpr(state, fpr) for fpr in rates})


# --------------------------------------------------------------------------- pilot choice


def _names() -> dict[str, str]:
    return {name: STORED[name] for name in CONFIGS if name in STORED}


def pilot_jobs(cfg: Config) -> list[Job]:
    runs = {METHOD: "zoom27", OTHER: PILOT_RUN}
    return [Job(method, method, dataset, method, stage_config(cfg, "mechanism"), CONFIGS,
                RunPaths(cfg.paths.runs / run).evaluation(method, dataset), _names(),
                categories=tuple(PILOT[dataset])) for method, run in runs.items() for dataset in DEVELOPMENT]


def report_jobs(cfg: Config) -> list[Job]:
    return [replace(job, variants=CONFIGS, stored_names=_names()) for job in detector_jobs(cfg)]


def cost(cfg: Config, jobs: list[Job], out: str) -> pd.DataFrame:
    """Mean encoder passes per image: average over categories, for normal and defective images apart."""
    rows = []
    for job in jobs:
        folder = cfg.paths.runs / out / "replay" / job.name / job.dataset
        images = pd.concat([read_table(path) for path in sorted(folder.glob("*_images.csv"))], ignore_index=True)
        groups = images.groupby(["config", "category", "image_label"], sort=False)["encodes"].mean().unstack()
        means = groups.groupby("config", sort=False).mean().rename(columns={0: "normal", 1: "defective"})
        rows.append(means.reset_index().assign(detector=job.detector, dataset=job.dataset))
    return pd.concat(rows, ignore_index=True)


def summary(levels: pd.DataFrame, passes: pd.DataFrame) -> pd.DataFrame:
    """Kept share of the small-defect gain, change of L sIoU and passes of every gate, per detector and dataset."""
    keys = ["detector", "dataset", "config"]
    at = levels[np.isclose(levels["fpr"], EV.pixel_fpr)].pivot_table(index=keys, columns="size", values="siou",
                                                                   dropna=False)
    full, topk = (at.xs(name, level="config") for name in ("full", "topk"))
    table = at.join(full, on=keys[:2], rsuffix="_full").join(topk["XS+S"].rename("small_topk"), on=keys[:2])
    kept = (table["XS+S"] - table["XS+S_full"]) / (table["small_topk"] - table["XS+S_full"])
    result = pd.DataFrame({"kept": kept, "large_change": table["L"] - table["L_full"]}).reset_index()
    return result.merge(passes, on=keys)


def choose(table: pd.DataFrame) -> dict:
    """The locked rule: among gates that keep the small-defect gain and do not harm L, the cheapest one."""
    means = table[table["config"].isin(list(GATES))].groupby("config")[
        ["kept", "large_change", "normal", "defective"]].mean().loc[list(GATES)]
    means["passes"] = (means["normal"] + means["defective"]) / 2
    keeps = means["kept"] >= MIN_KEPT
    safe = keeps & (means["large_change"] >= -MAX_LARGE_LOSS)
    if safe.any():
        rule, name = "kept and safe", means.loc[safe, "passes"].idxmin()
    elif keeps.any():
        rule, name = "kept only", means.loc[keeps, "passes"].idxmin()
    else:
        rule, name = "none keeps the gain", means["kept"].idxmax()
    return {"chosen": name, "rule": rule, "candidates": means.to_dict("index")}


def run(cfg: Config, deadline: float | None = None) -> dict[str, pd.DataFrame] | None:
    """Choose a gate on the pilot categories, then evaluate every gate on the test categories."""
    root = cfg.paths.runs / OUT
    pilot = pilot_jobs(cfg)
    if not _run_jobs(cfg, pilot, deadline, PILOT_OUT, gated_replay):
        return None
    table = summary(build(cfg, pilot, PILOT_OUT)["levels"], cost(cfg, pilot, PILOT_OUT))
    table.to_csv(cfg.paths.runs / PILOT_OUT / "summary.csv", index=False)
    choice = choose(table)
    save_json(choice, root / "choice.json")
    get_logger().info("Gate chosen on the pilot categories: %s (%s)", choice["chosen"], choice["rule"])

    jobs = report_jobs(cfg)
    if not _run_jobs(cfg, jobs, deadline, OUT, gated_replay):
        return None
    tables = build(cfg, jobs, OUT)
    tables["summary"] = summary(tables["levels"], cost(cfg, jobs, OUT))
    tables["summary"].to_csv(root / "summary.csv", index=False)
    return tables
