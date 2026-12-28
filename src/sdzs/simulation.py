"""Synthetic checks of the localization and chance-adjusted metrics (CPU, no detector).

``localization_table`` applies known errors to known shapes: the same error in pixels for
every size, or in proportion to the defect. Any size trend it shows for a fixed pixel
error is geometry, not a property of a detector. ``chance_table`` checks whether the
chance correction removes the effect of size for detectors of known skill.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from .chance import adjust, placed_coverage
from .config import ZoomConfig
from .geometry import box_iou, window_boxes
from .localization import region_localization
from .zoom import build_views, fuse_policy, select, window_scores

SIDE = 1024
FRACTIONS = {"XS": 0.0003, "S": 0.002, "M": 0.01, "L": 0.05}  # one relative area inside each size bin
SHAPES = ("disk", "square", "scratch", "blob")
PATCHES = 37  # feature grid of a ViT-L/14 at 518 px
KNOWN_RATE = 0.6  # share of regions that the "known_rate" detector finds
SIGNAL = 1.5  # shift, in noise standard deviations, inside the regions of "weak_signal"


def shape_mask(shape: str, area: float, side: int = SIDE, seed: int = 0) -> np.ndarray:
    """One centred region of about ``area`` pixels on a ``side x side`` canvas."""
    y, x = np.mgrid[:side, :side] - (side - 1) / 2
    if shape == "disk":
        return x ** 2 + y ** 2 <= area / np.pi
    if shape == "square":
        half = np.sqrt(area) / 2
        return (np.abs(x) <= half) & (np.abs(y) <= half)
    if shape == "scratch":  # 20:1, shorter when it would not fit, at least two pixels thick
        length = min(np.sqrt(20 * area), 0.8 * side)
        return (np.abs(x) <= length / 2) & (np.abs(y) <= max(area / length / 2, 0.5))
    if shape == "blob":
        phases = np.random.default_rng(seed).uniform(0, 2 * np.pi, 4)

        def outline(angle: np.ndarray) -> np.ndarray:
            return 1 + sum(0.15 * np.cos(k * angle + phase) for k, phase in enumerate(phases, start=2))

        radius = np.sqrt(area / (np.pi * np.mean(outline(np.linspace(0, 2 * np.pi, 720, endpoint=False)) ** 2)))
        return np.hypot(x, y) <= radius * outline(np.arctan2(y, x))
    raise ValueError(f"Unknown shape {shape!r}; expected one of {SHAPES}")


def patch_grid(mask: np.ndarray, patches: int = PATCHES) -> np.ndarray:
    """Mark every cell of a ``patches x patches`` grid that contains a defect pixel."""
    cell = np.arange(mask.shape[0]) * patches // mask.shape[0]
    rows, columns = np.nonzero(mask)
    marked = np.zeros((patches, patches), dtype=bool)
    marked[cell[rows], cell[columns]] = True
    return marked[np.ix_(cell, cell)]


def predictions(mask: np.ndarray) -> dict[tuple[str, str], np.ndarray]:
    """Predicted maps with a known error, keyed by ``(error, scale)``."""
    diameter = 2 * np.sqrt(mask.sum() / np.pi)
    outside, inside = ndimage.distance_transform_edt(~mask), ndimage.distance_transform_edt(mask)
    blurred = ndimage.gaussian_filter(mask.astype(float), 8.0)  # sigma 4 at 518 px is about 8 px here
    out = {("perfect", "none"): mask}
    for pixels in (2, 4, 8, 16, 32):
        out[(f"dilate {pixels} px", "absolute")] = outside <= pixels
    for pixels in (2, 8):
        out[(f"erode {pixels} px", "absolute")] = inside > pixels
        out[(f"shift {pixels} px", "absolute")] = np.roll(mask, pixels, axis=1)
    out[("dilate 10%", "relative")] = outside <= 0.1 * diameter
    out[("erode 10%", "relative")] = inside > 0.1 * diameter
    out[("shift 25%", "relative")] = np.roll(mask, round(0.25 * diameter), axis=1)
    out[("blur, level 0.5", "absolute")] = blurred >= 0.5
    out[("blur, level 0.1", "absolute")] = blurred >= 0.1
    out[("patch grid", "absolute")] = patch_grid(mask)
    return out


def localization_table(side: int = SIDE) -> pd.DataFrame:
    """Coverage, local precision, OSR and sIoU for every shape, size and error."""
    rows = []
    for shape in SHAPES:
        for size_bin, fraction in FRACTIONS.items():
            mask = shape_mask(shape, fraction * side ** 2, side)
            for (error, scale), predicted in predictions(mask).items():
                row = region_localization(predicted, mask.astype(np.int32), 1).iloc[0]
                rows.append({"shape": shape, "size_bin": size_bin, "error": error, "scale": scale,
                             **{k: float(row[k]) for k in ("coverage", "local_precision", "osr", "siou")}})
    return pd.DataFrame(rows)


def refinement_table(seed: int = 42, repeats: int = 50, *, crop_gain: float = 3.1,
                     uneven_large: bool = False, controls: bool = False, protect: bool = False) -> pd.DataFrame:
    """Synthetic logits with selectable crop resolution and large-defect contrast.

    The two original arms share their noise across settings. Extra dense windows
    use a separate stream so enabling controls leaves every original map intact.
    Optional CPU-only fusion takes the maximum of the sharpened prediction and
    a grayscale opening of the full view, preserving broad spatial support.
    """
    if not np.isfinite(crop_gain) or crop_gain <= 0 or repeats < 1:
        raise ValueError("crop_gain and repeats must be positive")
    rng = np.random.default_rng(seed)
    dense_rng = np.random.default_rng([seed, 1])
    cfg = ZoomConfig()
    side = 256
    boxes = window_boxes(side, side, cfg.grid, cfg.overlap)
    iou = box_iou(boxes)
    large_case = "large_uneven" if uneven_large else "large"
    cases = ("single", "pair", large_case)
    variants = [("topk", 4), ("refine", 4)]
    if controls or protect:
        variants.extend([("full", 0), ("sharp", 0), ("sharp", 4), ("all", 16), ("sharp", 16), ("refine", 16)])
    reports = variants.copy()
    if protect:
        reports.extend(("protect", k) for k in (0, 4, 16))

    def response(field: np.ndarray, sigma: float, stream: np.random.Generator) -> torch.Tensor:
        signal = ndimage.gaussian_filter(field, sigma)
        noise = ndimage.gaussian_filter(stream.standard_normal(field.shape), sigma)
        logits = 6 * signal / max(signal.max(), 0.15) + noise / noise.std() - 4
        return torch.as_tensor(logits, dtype=torch.float32)

    samples = []
    for _ in range(repeats):
        for case in ("normal", *cases):
            labels = np.zeros((side, side), dtype=np.int32)
            if case != "normal":
                width = 48 if case == large_case else 4
                y, x = rng.integers(16, side - width - 16, size=2)
                labels[y:y + width, x:x + width] = 1
                if case == "pair":
                    labels[y:y + 4, x + 9:x + 13] = 2
            field = (labels > 0).astype(float)
            if case == "large_uneven":
                # Keep the ground truth solid, but give it alternating strong and weak bands.
                field[y:y + width, x:x + width] = 0.55 + 0.45 * np.cos(2 * np.pi * np.arange(width) / 16)
            base = response(field, 5, rng)
            scores = window_scores(base, boxes, cfg.window_score_frac)
            windows, _ = select("topk", 4, scores=scores, iou=iou, iou_limit=cfg.iou_limit, grid=[], random_order=[])
            crops = []
            indices = list(range(len(boxes))) if controls or protect else list(windows)
            for window in indices:
                x0, y0, x1, y1 = boxes[window].tolist()
                stream = rng if window in windows else dense_rng
                crops.append(response(field[y0:y1, x0:x1], 5 / crop_gain, stream))
            views = build_views(base, crops, boxes, windows=indices)
            chosen = {0: (), 4: windows, 16: tuple(indices)}
            maps = {(p, k): fuse_policy(views, chosen[k], cfg, p, PATCHES).numpy() for p, k in variants}
            if protect:
                size = 2 * round(side / PATCHES) + 1
                broad = ndimage.grey_opening(base.numpy(), size=(size, size))
                for k in (0, 4, 16):
                    maps["protect", k] = np.maximum(maps["sharp", k], broad)
            samples.append((case, labels, maps))

    rows = []
    for policy, k in reports:
        background = np.concatenate([maps[policy, k][labels == 0] for _, labels, maps in samples])
        threshold = np.quantile(background, 0.99)
        for case in cases:
            regions = pd.concat([region_localization(maps[policy, k] >= threshold, labels, int(labels.max()))
                                 for kind, labels, maps in samples if kind == case])
            touched = regions[regions["coverage"] > 0]
            name = f"{policy}@{k}" if controls or protect else policy
            rows.append({"case": case, "policy": name, "regions": len(regions), "siou": regions["siou"].mean(),
                         "hit_rate": len(touched) / len(regions), "coverage": regions["coverage"].mean(),
                         "osr_median": touched["osr"].median(), "merged_share": (touched["merged_regions"] > 0).mean()})
    return pd.DataFrame(rows)


def chance_table(side: int = SIDE, sigmas: tuple[float, ...] = (2.0, 8.0, 24.0), fields: int = 60,
                 placements: int = 20, fpr: float = 0.01, seed: int = 0) -> pd.DataFrame:
    """Observed, chance and adjusted hit rates of simulated detectors on correlated noise.

    Half of the noise fields play the defective images and the other half the normal ones.

    * ``no_skill``: noise only; the adjusted rate should be 0 at every size.
    * ``known_rate``: finds a region completely with probability ``KNOWN_RATE``, else noise;
      the adjusted rate should be ``KNOWN_RATE`` at every size.
    * ``weak_signal``: noise plus a constant shift inside the region. No target value: it shows
      how far the adjusted rate still depends on size when skill is a property of pixels.
    """
    rng = np.random.default_rng(seed)
    patches = {}
    for size_bin, fraction in FRACTIONS.items():
        mask = shape_mask("disk", fraction * side ** 2, side)
        patches[size_bin] = mask[ndimage.find_objects(mask.astype(int))[0]]
    rows = []
    for sigma in sigmas:
        coverage: dict[tuple[str, str], list[np.ndarray]] = {}
        for i in range(fields):
            noise = ndimage.gaussian_filter(rng.standard_normal((side, side)), sigma, mode="wrap")
            noise /= noise.std()
            threshold = np.quantile(noise, 1 - fpr)
            alarm, shifted = noise >= threshold, noise + SIGNAL >= threshold
            for size_bin, patch in patches.items():
                corners = np.stack([rng.integers(0, side - extent + 1, placements) for extent in patch.shape], axis=1)
                by_chance = placed_coverage(alarm, patch, corners)
                if i % 2:
                    coverage.setdefault(("null", size_bin), []).append(by_chance)
                    continue
                found = rng.random(placements) < KNOWN_RATE
                coverage.setdefault(("no_skill", size_bin), []).append(by_chance)
                coverage.setdefault(("known_rate", size_bin), []).append(np.where(found, 1.0, by_chance))
                coverage.setdefault(("weak_signal", size_bin), []).append(placed_coverage(shifted, patch, corners))
        for (detector, size_bin), parts in coverage.items():
            if detector == "null":
                continue
            observed, null = np.concatenate(parts), np.concatenate(coverage[("null", size_bin)])
            for rule, hit in (("any", lambda c: c > 0), ("half", lambda c: c >= 0.5)):
                rows.append({"noise_sigma": sigma, "detector": detector, "rule": rule, "size_bin": size_bin,
                             **adjust(float(hit(observed).mean()), float(hit(null).mean()))})
    return pd.DataFrame(rows).sort_values(["rule", "detector", "noise_sigma"], kind="stable").reset_index(drop=True)
