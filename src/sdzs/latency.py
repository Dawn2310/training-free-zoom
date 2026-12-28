"""Per-image latency of the zoom plug-in at batch size 1 (protocol section 8, experiment E5).

Each budget runs the online path (:func:`sdzs.zoom.zoom_predict`): one full-view encode,
window scoring, then only the K chosen crops; K equal to the number of windows encodes
them all. The timed region starts with the image on the device and ends with the fused
map; loading and per-category setup are outside it. The first ``warmup`` images of each
budget are run but not recorded.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from .config import Config
from .data.store import ImageStore
from .methods.base import Adapter
from .zoom import GRID_POLICIES, config_name, configurations, zoom_predict


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def measure_latency(adapter: Adapter, store: ImageStore, cfg: Config, device: torch.device, n_images: int = 50,
                    warmup: int = 5, runs: list[tuple[str, int]] | None = None) -> pd.DataFrame:
    """Seconds per image for each ``(policy, K)`` of ``runs``, on images spread over the store.

    By default: K = 0, every budget and all windows with ``topk``, and the configured fusions.
    """
    num_windows = cfg.zoom.grid ** 2
    if runs is None:
        runs = [("topk", k) for k in sorted({0, *cfg.zoom.budgets, num_windows})]
        runs.extend((p, k) for p, k in configurations(cfg.zoom, num_windows) if p in GRID_POLICIES)
    picks = np.unique(np.linspace(0, len(store) - 1, min(n_images, len(store))).round().astype(int))
    samples = [(store.row(int(i)), store.load_uint8(int(i))) for i in picks]
    rows = []
    for policy, k in runs:
        name = config_name(policy, k)
        if policy == "topk" and k in (0, num_windows):
            name = config_name("full" if k == 0 else "all", k)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        category = None
        for position, (row, image) in enumerate([*samples[:warmup], *samples]):
            if (row["dataset"], row["category"]) != category:
                category = (row["dataset"], row["category"])
                adapter.set_category(*category)
            image = image.to(device)
            _sync(device)
            start = time.perf_counter()
            zoom_predict(adapter, image, cfg.zoom, k, cfg.evaluation.prob_eps, policy=policy)
            _sync(device)
            if position >= warmup:
                rows.append({"config": name, "k": k, "encodes": 1 + k, "image_id": row["image_id"],
                             "height": image.shape[1], "width": image.shape[2],
                             "seconds": time.perf_counter() - start})
        peak = torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else float("nan")
        for record in rows:
            if record["config"] == name:
                record["peak_vram_mb"] = peak
    return pd.DataFrame(rows)


def summarize_latency(table: pd.DataFrame) -> pd.DataFrame:
    """Median and 95th percentile per configuration, and cost relative to the full view (when measured)."""
    grouped = table.groupby(["config", "k", "encodes"], sort=False)
    out = grouped["seconds"].agg(p50="median", p95=lambda s: s.quantile(0.95), mean="mean").reset_index()
    out["peak_vram_mb"] = grouped["peak_vram_mb"].max().to_numpy()
    full = out.loc[out["k"] == 0, "p50"]
    out["relative_p50"] = out["p50"] / float(full.iloc[0]) if len(full) else np.nan
    return out.sort_values("k", kind="stable").reset_index(drop=True)


def latency_ratio(summary: pd.DataFrame, config: str = "topk@4", reference: str = "all@16") -> float:
    """Median latency of ``config`` over that of ``reference``; H10 asks for at most 1/3."""
    p50 = summary.set_index("config")["p50"]
    return float(p50[config] / p50[reference])
