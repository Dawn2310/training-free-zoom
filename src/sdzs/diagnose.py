"""Exploratory check of the size effect (post hoc, see protocol section 12).

On AnomalyCLIP the pooled detection rate was *higher* for small defects than for large
ones, the opposite of H1. These tables separate that result from three ways in which the
measurement alone could produce it, using only the saved evaluation outputs:

* the hit rule: half of a region's pixels is harder to reach for a large region, so
  the "any pixel" rate is shown next to it;
* satellites: a small region beside a large one can be covered by its neighbour's
  response, so regions are split into the largest of their image and the others;
* category mix: sizes are not spread evenly over categories, so small and large defects
  are also compared inside each category.

The image-level table asks the practical question: how well are defective images ranked
above the normal images of their category, by the size of their largest region?
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .evaluate import FULL, detections, load_histograms, read_table
from .metrics import image_auroc, threshold_at_fpr
from .sizes import size_bin_names

IMAGE_SCORES = ("native_score", "image_score")


def add_role(detected: pd.DataFrame) -> pd.DataFrame:
    """Mark the largest region of each image (``role``: ``largest`` or ``other``)."""
    detected = detected.reset_index(drop=True)
    role = np.full(len(detected), "other", dtype=object)
    role[detected.groupby("image_id")["area_px"].idxmax().to_numpy()] = "largest"
    return detected.assign(role=role)


def region_table(detected: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Detection rates per size bin for all regions, the largest of each image, and the others."""
    rows = []
    for role in ("all", "largest", "other"):
        subset = detected if role == "all" else detected[detected["role"] == role]
        for s, name in enumerate(names):
            regions = subset[subset["stratum"] == s]
            rows.append({"regions": role, "size_bin": name, "n": len(regions),
                         "detect_half": regions["detected"].mean(), "detect_any": regions["detected_any"].mean()})
    return pd.DataFrame(rows)


def _auroc_against_normals(images: pd.DataFrame, strata: list[int], score: str) -> tuple[float, int]:
    """Image AUROC of one category's defective images in ``strata`` against its normal images."""
    defective = images["stratum"].isin(strata)
    if not defective.any():
        return float("nan"), 0
    subset = images[defective | (images["image_label"] == 0)]
    return image_auroc(subset["image_label"].to_numpy(), subset[score].to_numpy()), int(defective.sum())


def image_table(images: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Image AUROC by the size bin of the largest region, weighted by defective images per category."""
    rows = []
    for s, name in enumerate(names):
        row: dict = {"size_bin": name}
        for score in IMAGE_SCORES:
            results = [_auroc_against_normals(group, [s], score) for _, group in images.groupby("category")]
            kept = [(value, n) for value, n in results if not np.isnan(value)]
            row["images"], row["categories"] = sum(n for _, n in kept), len(kept)
            row[f"auroc_{score}"] = (sum(value * n for value, n in kept) / row["images"]) if kept else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def category_table(detected: pd.DataFrame, images: pd.DataFrame) -> pd.DataFrame:
    """Small (first two bins) against large (last two) inside each category."""
    rows = []
    for category, group in images.groupby("category"):
        regions = detected[detected["category"] == category]
        small = regions["stratum"] < 2
        auroc_small, images_small = _auroc_against_normals(group, [0, 1], "native_score")
        auroc_large, images_large = _auroc_against_normals(group, [2, 3], "native_score")
        rows.append({"category": category, "regions_small": int(small.sum()), "regions_large": int((~small).sum()),
                     "detect_small": regions.loc[small, "detected"].mean(),
                     "detect_large": regions.loc[~small, "detected"].mean(),
                     "images_small": images_small, "images_large": images_large,
                     "auroc_small": auroc_small, "auroc_large": auroc_large})
    table = pd.DataFrame(rows)
    table["detect_diff"] = table["detect_small"] - table["detect_large"]
    table["auroc_diff"] = table["auroc_small"] - table["auroc_large"]
    return table


def diagnose(out_dir: str | Path, cfg: Config, config: str = FULL) -> dict[str, pd.DataFrame]:
    """The three tables for one method on one dataset, from the files of ``evaluate_dataset``."""
    out_dir = Path(out_dir)
    ev = cfg.evaluation
    names = size_bin_names(ev.size_edges)
    states = load_histograms(out_dir / "histograms.npz")
    thresholds = {(category, config): threshold_at_fpr(by_config[config], ev.pixel_fpr)
                  for category, by_config in states.items()}
    components = read_table(out_dir / "components.csv")
    detected = add_role(detections(components[components["config"] == config], thresholds))
    images = read_table(out_dir / "images.csv")
    largest = detected[detected["role"] == "largest"].set_index("image_id")["stratum"]
    images = images[images["config"] == config]
    images = images.assign(stratum=images["image_id"].map(largest))  # NaN for normal images
    return {"regions": region_table(detected, names), "images": image_table(images, names),
            "categories": category_table(detected, images)}


# --------------------------------------------------------------------------- sensitivity to the metric

RULES = {"any": "detected_any", "half": "detected"}


def _region_pro(states: dict[str, dict[str, dict]], config: str, thresholds: dict[tuple[str, str], float],
                stratum: int) -> float:
    """Mean coverage of the regions of one stratum at each category's threshold (PRO at that FPR)."""
    covered = regions = 0.0
    for category, by_config in states.items():
        state = by_config[config]
        width = (state["hi"] - state["lo"]) / state["bins"]
        first = round((thresholds[(category, config)] - state["lo"]) / width)
        covered += float(state["pro"][stratum][first:].sum())
        regions += float(state["n_components"][stratum])
    return covered / regions if regions else float("nan")


def operating_points(components: pd.DataFrame, states: dict[str, dict[str, dict]], names: list[str],
                     fprs: list[float], config: str = FULL) -> pd.DataFrame:
    """Hit rates, PRO and ``P(half covered | touched)`` per size bin at several pixel FPRs."""
    rows = []
    for fpr in fprs:
        thresholds = {(c, config): threshold_at_fpr(by_config[config], fpr) for c, by_config in states.items()}
        detected = detections(components, thresholds)
        for s, name in enumerate(names):
            regions = detected[detected["stratum"] == s]
            touched, half = regions["detected_any"].mean(), regions["detected"].mean()
            rows.append({"fpr": fpr, "size_bin": name, "n": len(regions), "detect_any": touched, "detect_half": half,
                         "half_given_any": half / touched if touched > 0 else float("nan"),
                         "pro": _region_pro(states, config, thresholds, s)})
    return pd.DataFrame(rows)


def smallest_against_largest(components: pd.DataFrame, states: dict[str, dict[str, dict]], names: list[str],
                             fprs: list[float], samples: int, seed: int, config: str = FULL) -> pd.DataFrame:
    """Detection rate of the first size bin minus the last, with 95% intervals.

    Bootstrap over defective images within each category, at the thresholds of the full data.
    """
    components = components.reset_index(drop=True)
    images = components.drop_duplicates("image_id")[["image_id", "category"]].reset_index(drop=True)
    row = components["image_id"].map(pd.Series(images.index, index=images["image_id"])).to_numpy()
    rng = np.random.default_rng(seed)
    weights = np.ones((samples + 1, len(images)))  # row 0: the observed sample
    for members in images.groupby("category").indices.values():
        weights[1:, members] = rng.multinomial(len(members), np.full(len(members), 1 / len(members)), size=samples)

    stratum = components["stratum"].to_numpy(dtype=int)

    def rate(values: np.ndarray, s: int) -> np.ndarray:
        keep = stratum == s
        hits = np.bincount(row[keep], weights=values[keep], minlength=len(images))
        total = weights @ np.bincount(row[keep], minlength=len(images))
        return np.divide(weights @ hits, total, out=np.full(len(weights), np.nan), where=total > 0)

    rows = []
    for fpr in fprs:
        thresholds = {(c, config): threshold_at_fpr(by_config[config], fpr) for c, by_config in states.items()}
        detected = detections(components, thresholds)
        for rule, column in RULES.items():
            values = detected[column].to_numpy(dtype=float)
            delta = rate(values, 0) - rate(values, len(names) - 1)
            low, high = np.nanpercentile(delta[1:], [2.5, 97.5])
            rows.append({"fpr": fpr, "rule": rule, "contrast": f"{names[0]} - {names[-1]}", "delta": delta[0],
                         "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def area_curve(detected: pd.DataFrame) -> pd.DataFrame:
    """Detection rates along the relative area itself, in half-decade steps."""
    step = np.floor(np.log10(detected["area_frac"].to_numpy(dtype=float)) * 2) / 2
    table = detected.assign(step=step).groupby("step").agg(
        n=("detected", "size"), detect_any=("detected_any", "mean"), detect_half=("detected", "mean")).reset_index()
    table.insert(0, "area_pct", 100 * 10 ** (table.pop("step") + 0.25))  # geometric centre of the step
    return table


def metric_sensitivity(out_dir: str | Path, cfg: Config, config: str = FULL) -> dict[str, pd.DataFrame]:
    """How the size effect changes with the hit rule, the FPR and the area; from saved outputs."""
    out_dir = Path(out_dir)
    ev = cfg.evaluation
    names = size_bin_names(ev.size_edges)
    states = load_histograms(out_dir / "histograms.npz")
    components = read_table(out_dir / "components.csv")
    components = components[components["config"] == config]
    thresholds = {(c, config): threshold_at_fpr(by_config[config], ev.pixel_fpr) for c, by_config in states.items()}
    return {"operating_points": operating_points(components, states, names, ev.sensitivity_fprs, config),
            "contrast": smallest_against_largest(components, states, names, ev.sensitivity_fprs,
                                                 ev.bootstrap_samples, cfg.seed, config),
            "area": area_curve(detections(components, thresholds))}
