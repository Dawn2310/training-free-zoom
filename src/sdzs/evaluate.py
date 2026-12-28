"""Size-stratified evaluation of one method on one dataset, for every zoom configuration.

Each image is encoded once in full view, then once for every view that at least one
configuration selects: a window (all 16 when the ``all`` reference is on), a shrunken
window crop or a quadrant (protocol 14.2; indices of :func:`sdzs.zoom.layout_boxes`).
Every configuration ``policy@K`` is a different fusion of the same maps, so all policies
and budgets are compared on identical predictions.

A category takes two passes. The first one encodes, fills the histograms and keeps the
maps in a temporary folder on the local disk. The second one thresholds the same maps at
the category's pixel-FPR thresholds, known only then, to measure localization.

Outputs in ``runs/<run>/eval/<method>/<dataset>/``:

* ``parts/<category>_*``: results of one category, written when it is finished; an
  interrupted run resumes at the first unfinished category.
* ``images.csv``: one row per image and configuration (image score, chosen windows,
  share of the defect pixels inside them).
* ``components.csv``: one row per defect component and configuration (size stratum,
  score reached by half of its pixels, maximum score, share inside the windows).
* ``localization.csv``: one row per region, configuration and FPR (:mod:`sdzs.localization`):
   sensitivity FPRs for the full view, top-4, refine-4 and their sharpening controls.
* ``histograms.npz``: pixel-score histograms per category and configuration.
* ``meta.json``; then ``summary*.csv`` and ``bootstrap.csv`` from :func:`summarize`.

Strata use the component's area relative to the evaluated mask, i.e. at the prepared
size. This equals the native value except for the MVTec AD 2 images that were shrunk.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
import warnings
import zlib
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from .chance import region_chance
from .config import Config
from .data.store import EvalDataset, ImageStore
from .geometry import box_iou
from .hypotheses import (FULL, REFINE, TOPK, coverage_curve, hypothesis_tests, localization_summary,
                         refinement_references)
from .localization import grid_reference, region_localization
from .methods.base import Adapter
from .metrics import (PixelHistogram, aupro, image_ap, image_auroc, pixel_ap, pixel_auroc, threshold_at_fpr,
                      weighted_auroc)
from .sizes import size_bin_index, size_bin_names
from .utils import env_info, get_logger, load_json, resolve_workers, save_json
from .zoom import (GRID_POLICIES, LOW_POLICIES, Scorer, ZoomViews, build_views, config_name, configurations,
                   defect_counts, detail_scorer, encode_full, encode_windows, fuse_policy, grid_order, layout_boxes,
                   random_order, select, topk_mean, window_scores)

RESULTS_VERSION = 2  # raise it when the meaning of a saved value changes
Plan = dict[str, tuple[tuple[int, ...], bool]]  # configuration -> its windows and the IoU-fallback flag
HIST_FIELDS = ("normal", "defect", "pro", "n_components", "pro_std", "n_std")
TEXT_COLUMNS = ("dataset", "category", "image_id", "config", "policy", "windows")
IMAGE_COLUMNS = ["dataset", "category", "image_id", "image_label", "config", "policy", "k", "image_score",
                 "native_score", "windows", "fallback", "covered_frac"]
COMPONENT_COLUMNS = ["dataset", "category", "image_id", "component", "area_px", "area_frac", "stratum", "config",
                     "covered_frac", "score_at_hit", "max_score"]
LOCALIZATION_COLUMNS = ["dataset", "category", "image_id", "component", "stratum", "config", "fpr", "area_px",
                        "true_px", "false_px", "coverage", "local_precision", "osr", "siou", "predicted_components",
                        "merged_regions", "grid_siou", "chance_any", "chance_half"]


# --------------------------------------------------------------------------- helpers


def component_scores(scores: torch.Tensor, labels: torch.Tensor, sizes: torch.Tensor,
                     hit_frac: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Per component ``1..n``: the score reached by ``hit_frac`` of its pixels, and its maximum.

    ``scores`` and ``labels`` are flat and ``sizes = bincount(labels)``. A component is
    detected at threshold ``t`` when the first value is ``>= t`` (at least ``hit_frac`` of
    its pixels reach ``t``); the maximum gives the "any pixel" variant.
    """
    is_defect = labels > 0
    component, values = labels[is_defect], scores[is_defect]
    order = torch.argsort(values, descending=True)
    order = order[torch.argsort(component[order], stable=True)]  # by component, scores descending inside
    ranked = values[order]
    counts = sizes[1:]
    starts = torch.cumsum(counts, 0) - counts
    k = torch.ceil(hit_frac * counts.double() - 1e-9).long().clamp_min(1)
    return ranked[starts + k - 1], ranked[starts]


def coverage_mask(boxes: torch.Tensor, windows: tuple[int, ...], height: int, width: int,
                  device: torch.device) -> torch.Tensor:
    mask = torch.zeros(height, width, dtype=torch.bool, device=device)
    for x0, y0, x1, y1 in boxes[list(windows)].tolist():
        mask[y0:y1, x0:x1] = True
    return mask


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a result table keeping identifiers as text (BTAD categories are ``01``-``03``)."""
    return pd.read_csv(path, dtype=dict.fromkeys(TEXT_COLUMNS, str))


def save_histograms(path: str | Path, states: dict[str, dict[str, dict]]) -> None:
    """``states[category][config]`` from :meth:`PixelHistogram.state`, in one ``.npz``."""
    arrays = {}
    for category, by_config in states.items():
        for config, state in by_config.items():
            for field in HIST_FIELDS:
                arrays[f"{category}|{config}|{field}"] = state[field]
            arrays[f"{category}|{config}|range"] = np.array([state["bins"], state["lo"], state["hi"]], dtype=float)
    np.savez_compressed(path, **arrays)


def load_histograms(path: str | Path) -> dict[str, dict[str, dict]]:
    states: dict[str, dict[str, dict]] = defaultdict(dict)
    with np.load(path) as data:
        for key in data.files:
            category, config, field = key.split("|")
            state = states[category].setdefault(config, {})
            if field == "range":
                bins, lo, hi = data[key]
                state.update(bins=int(bins), lo=float(lo), hi=float(hi))
            else:
                state[field] = data[key]
    return dict(states)


# --------------------------------------------------------------------------- evaluation


def _plan_windows(base: torch.Tensor, boxes: torch.Tensor, labels: torch.Tensor, n_components: int, image_id: str,
                  configs: list[tuple[str, int]], layout: tuple[torch.Tensor, list[int]], cfg: Config,
                  detail: Scorer | None = None) -> Plan:
    """Views of every configuration, from the full view (the mask for the oracle, the image for detail).

    ``boxes`` come from :func:`sdzs.zoom.layout_boxes`; windows are scored, drawn and ordered
    among the first ``grid x grid`` of them only.
    """
    iou, grid = layout
    windows = boxes[:cfg.zoom.grid ** 2]
    scores = window_scores(base, windows, cfg.zoom.window_score_frac).cpu()
    defect = defect_counts(labels, windows).cpu() if n_components else None
    shuffled = random_order(len(windows), cfg.zoom.seed, zlib.crc32(image_id.encode()))
    return {config_name(policy, k): select(policy, k, scores=scores, iou=iou, iou_limit=cfg.zoom.iou_limit, grid=grid,
                                           random_order=shuffled, defect=defect, detail=detail)
            for policy, k in configs}


def _evaluate_image(views: ZoomViews, plan: Plan, labels: torch.Tensor, n_components: int, std_labels: torch.Tensor,
                    image_id: str, configs: list[tuple[str, int]], hists: dict[str, PixelHistogram],
                    cfg: Config, feature_grid: int | None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Fuse every configuration for one image, update the histograms and return its rows.

    ``labels`` are defect regions ("components" in the output tables); ``std_labels`` the
    standard 8-connected components, used only for the overall AUPRO.
    """
    ev, zoom = cfg.evaluation, cfg.zoom
    device = labels.device
    height, width = labels.shape
    flat_labels = labels.reshape(-1)
    sizes = torch.bincount(flat_labels, minlength=n_components + 1)
    area_px = sizes[1:].cpu().numpy()
    area_frac = area_px / float(height * width)
    strata = torch.zeros(n_components + 1, dtype=torch.long, device=device)
    strata[1:] = torch.as_tensor(size_bin_index(area_frac, ev.size_edges), dtype=torch.long, device=device)
    defect_pixels = int(area_px.sum())
    flat_std = std_labels.reshape(-1)
    std_sizes = torch.bincount(flat_std, minlength=int(flat_std.max()) + 1)

    image_rows, names, at_hit, peak, covered = [], [], [], [], []
    for policy, k in configs:
        name = config_name(policy, k)
        windows, fallback = plan[name]
        fused = fuse_policy(views, windows, zoom, policy, feature_grid)
        flat = fused.reshape(-1)
        hists[name].update(flat, flat_labels, sizes, strata, flat_std, std_sizes)
        inside = coverage_mask(views.boxes, windows, height, width, device).reshape(-1)
        covered_px = torch.bincount(flat_labels[inside], minlength=n_components + 1)[1:]
        image_rows.append({
            "config": name, "policy": policy, "k": k, "image_score": float(topk_mean(fused, ev.image_score_frac)),
            "windows": " ".join(map(str, windows)), "fallback": fallback,
            "covered_frac": float(covered_px.sum()) / defect_pixels if defect_pixels else float("nan"),
        })
        if n_components:
            hit, top = component_scores(flat, flat_labels, sizes, ev.region_hit_frac)
            names.append(name)
            at_hit.append(hit)
            peak.append(top)
            covered.append(covered_px.double() / sizes[1:].double())
    images = pd.DataFrame(image_rows)
    if not n_components:
        return images, None
    n_configs = len(names)
    components = pd.DataFrame({
        "image_id": image_id,
        "component": np.tile(np.arange(1, n_components + 1), n_configs),
        "area_px": np.tile(area_px, n_configs),
        "area_frac": np.tile(area_frac, n_configs),
        "stratum": np.tile(strata[1:].cpu().numpy(), n_configs),
        "config": np.repeat(names, n_components),
        "covered_frac": torch.stack(covered).cpu().numpy().ravel(),
        "score_at_hit": torch.stack(at_hit).cpu().numpy().ravel(),
        "max_score": torch.stack(peak).cpu().numpy().ravel(),
    })
    return images, components


def _evaluate_category(adapter: Adapter, loader: DataLoader, store: ImageStore, cfg: Config,
                       configs: list[tuple[str, int]], device: torch.device, desc: str,
                       cache: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    """First pass: encode, fill the histograms and keep the maps in ``cache``."""
    ev = cfg.evaluation
    n_strata = len(ev.size_edges) + 1
    lo, hi = ev.logit_range
    hists = {config_name(p, k): PixelHistogram(ev.hist_bins, lo, hi, n_strata, device) for p, k in configs}
    layouts: dict[tuple[int, int], tuple[torch.Tensor, list[int]]] = {}
    n = cfg.zoom.grid ** 2
    scores_detail = any(policy == "detail" for policy, _ in configs)
    image_frames, component_frames = [], []
    for sample in tqdm(loader, desc=desc, leave=False):
        row = store.row(sample["index"])
        image_id, count = row["image_id"], sample["n_components"]
        image = sample["image"].to(device)
        labels = sample["labels"].to(device).long()
        std_labels = sample["std_labels"].to(device).long()
        size = tuple(labels.shape)
        boxes = layout_boxes(*size, cfg.zoom.grid, cfg.zoom.overlap)
        if size not in layouts:
            layouts[size] = (box_iou(boxes[:n]), grid_order(boxes[:n]))
        adapter.set_image(image_id)
        base, native_score = encode_full(adapter, image, ev.prob_eps)
        detail = detail_scorer(image, boxes, adapter) if scores_detail else None
        plan = _plan_windows(base, boxes, labels, count, image_id, configs, layouts[size], cfg, detail)
        needed = sorted({window for windows, _ in plan.values() for window in windows})
        views = encode_windows(adapter, image, base, boxes, needed, cfg.zoom, ev.prob_eps)
        images, components = _evaluate_image(views, plan, labels, count, std_labels, image_id, configs, hists,
                                             cfg, adapter.feature_grid)
        image_frames.append(images.assign(image_id=image_id, image_label=int(row["image_label"]),
                                          native_score=native_score))
        if components is None:
            torch.save(views.base.cpu(), cache / f"normal_{sample['index']:06d}.pt")
            continue
        component_frames.append(components)
        torch.save({"image_id": image_id, "count": count, "labels": sample["labels"], "base": views.base.cpu(),
                    "boxes": views.boxes, "crops": {window: crop.cpu() for window, crop in views.crops.items()},
                    "windows": {name: list(windows) for name, (windows, _) in plan.items()}},
                   cache / f"defect_{sample['index']:06d}.pt")
    images = pd.concat(image_frames, ignore_index=True)
    components = (pd.concat(component_frames, ignore_index=True) if component_frames
                  else pd.DataFrame(columns=COMPONENT_COLUMNS))
    return images, components, {name: hist.state() for name, hist in hists.items()}


def _localize_category(cache: Path, states: dict[str, dict], components: pd.DataFrame, cfg: Config,
                       patches: int | None, device: torch.device, *, crossed: bool = False) -> pd.DataFrame:
    """Second pass over the cached maps of one category, at the thresholds of the whole category."""
    if components.empty:
        return pd.DataFrame(columns=LOCALIZATION_COLUMNS)
    ev = cfg.evaluation
    fprs = sorted({ev.pixel_fpr, *ev.sensitivity_fprs})
    thresholds = {(name, fpr): threshold_at_fpr(state, fpr) for name, state in states.items() for fpr in fprs}
    main = (FULL, ev.pixel_fpr)
    sensitivity = {FULL, TOPK, REFINE}
    if "sharp@0" in states:
        sensitivity.update(refinement_references(states))
    alarms = [(torch.load(path) >= thresholds[main]).numpy() for path in sorted(cache.glob("normal_*.pt"))]
    tables = []
    for path in sorted(cache.glob("defect_*.pt")):
        saved = torch.load(path, map_location=device)
        crops = saved["crops"]
        views = build_views(saved["base"], list(crops.values()), saved["boxes"], cfg.zoom.weight, cfg.zoom.hann_floor,
                            list(crops))
        labels, count = saved["labels"].cpu().numpy(), saved["count"]
        reference = grid_reference(labels, count, patches) if patches else np.nan
        chance_any, chance_half = region_chance(labels, count, alarms)
        for name, windows in saved["windows"].items():
            fused = fuse_policy(views, windows, cfg.zoom, name.partition("@")[0], patches)
            for fpr in fprs if name in sensitivity else [ev.pixel_fpr]:
                table = region_localization((fused >= thresholds[(name, fpr)]).cpu().numpy(), labels, count)
                if crossed and name in (FULL, TOPK) and fpr == ev.pixel_fpr:
                    other = TOPK if name == FULL else FULL
                    values = fused.cpu().numpy()
                    hits = labels[values >= thresholds[(other, fpr)]]
                    table["other_coverage"] = np.bincount(hits, minlength=count + 1)[1:] / table["area_px"]
                    sums = np.bincount(labels.ravel(), weights=values.ravel(), minlength=count + 1)
                    table["mean_logit"] = sums[1:] / table["area_px"]
                    table["threshold"] = thresholds[(name, fpr)]
                at_main = (name, fpr) == main
                tables.append(table.assign(image_id=saved["image_id"], config=name, fpr=fpr, grid_siou=reference,
                                           chance_any=chance_any if at_main else np.nan,
                                           chance_half=chance_half if at_main else np.nan))
    strata = components.loc[components["config"] == FULL, ["image_id", "component", "stratum"]]
    return pd.concat(tables, ignore_index=True).merge(strata, on=["image_id", "component"], validate="many_to_one")


# --------------------------------------------------------------------------- resuming


def _fingerprint(adapter: Adapter, cfg: Config) -> dict:
    """Settings the saved results depend on, in the form they read back from JSON."""
    evaluation = {k: v for k, v in asdict(cfg.evaluation).items() if k not in ("bootstrap_samples", "min_regions")}
    method = adapter.fingerprint()
    if any(p in GRID_POLICIES for p in cfg.zoom.policies):
        method = {**method, "refine_grid": adapter.feature_grid}
    if any(p in LOW_POLICIES or p == "detail" for p in cfg.zoom.policies):  # shrunken crops (protocol 14.2)
        method = {**method, "input_size": adapter.input_size, "feature_grid": adapter.feature_grid}
    return json.loads(json.dumps({"results_version": RESULTS_VERSION, "method": method,
                                  "zoom": asdict(cfg.zoom), "evaluation": evaluation}))


def _data_hash(frame: pd.DataFrame) -> str:
    columns = ["image_id", "image_label", "prep_height", "prep_width"]
    return hashlib.sha1(frame[columns].to_csv(index=False).encode()).hexdigest()


def _check_saved(parts: Path, fingerprint: dict, data_hashes: dict[str, str]) -> None:
    """Refuse to continue a folder whose results come from other settings or other images."""
    for path in sorted(parts.glob("*.json")):
        saved = load_json(path)
        differs = [key for key, value in fingerprint.items() if saved.get("fingerprint", {}).get(key) != value]
        if saved.get("data_hash") != data_hashes.get(path.stem, saved.get("data_hash")):
            differs.append("images")
        if differs:
            raise RuntimeError(f"{path} holds results of another setup (different: {', '.join(differs)}). "
                               "Choose another run_name, or delete that folder to compute it again.")


@torch.no_grad()
def evaluate_dataset(adapter: Adapter, store: ImageStore, cfg: Config, out_dir: str | Path, device: torch.device,
                     deadline: float | None = None, *, crossed: bool = False) -> bool:
    """Evaluate every category of ``store``; False when ``deadline`` (epoch seconds) stopped it early.

    Finished categories are skipped, so calling it again resumes the dataset.
    """
    log = get_logger()
    out_dir = Path(out_dir)
    parts = out_dir / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    frame = store.frame
    dataset = str(frame["dataset"].iat[0])
    categories = list(dict.fromkeys(frame["category"]))
    configs = configurations(cfg.zoom, cfg.zoom.grid ** 2)
    if any(p in GRID_POLICIES for p, _ in configs) and (not adapter.feature_grid or cfg.zoom.mode != "weighted"):
        raise ValueError("Grid policies require weighted fusion and a known feature grid")
    shrinks = any(p in LOW_POLICIES or p == "detail" for p, _ in configs)
    if shrinks and not (adapter.input_size and adapter.feature_grid):
        raise ValueError("Shrunken crops and the detail policy need the method's input size and feature grid")
    data = EvalDataset(store, cfg.evaluation.region_merge)
    workers = resolve_workers(cfg.data.num_workers)
    fingerprint = _fingerprint(adapter, cfg)
    if crossed:
        fingerprint["crossed"] = True
    data_hashes = {category: _data_hash(frame[frame["category"] == category]) for category in categories}
    _check_saved(parts, fingerprint, data_hashes)
    for category in categories:
        if (parts / f"{category}.json").exists():
            log.info("%s/%s: already evaluated", dataset, category)
            continue
        indices = frame.index[frame["category"] == category].tolist()
        expected = len(indices) * _slowest_rate(parts)
        if deadline is not None and time.time() + expected > deadline:
            log.warning("Not enough time left for %s/%s (about %.0f min): run again to resume", dataset, category,
                        expected / 60)
            return False
        loader = DataLoader(Subset(data, indices), batch_size=None, num_workers=workers)
        adapter.set_category(dataset, category)
        started = time.time()
        with tempfile.TemporaryDirectory(prefix="sdzs_maps_") as cache:
            images, components, states = _evaluate_category(adapter, loader, store, cfg, configs, device,
                                                            f"{dataset}/{category}", Path(cache))
            adapter.flush()
            encoded = time.time()
            localization = _localize_category(Path(cache), states, components, cfg, adapter.feature_grid, device,
                                              crossed=crossed)
        # Long CPU replays can outlive an empty temporary output directory.
        parts.mkdir(parents=True, exist_ok=True)
        images.assign(dataset=dataset, category=category)[IMAGE_COLUMNS].to_csv(
            parts / f"{category}_images.csv", index=False)
        components.assign(dataset=dataset, category=category)[COMPONENT_COLUMNS].to_csv(
            parts / f"{category}_components.csv", index=False)
        columns = LOCALIZATION_COLUMNS + (["other_coverage", "mean_logit", "threshold"] if crossed else [])
        localization.assign(dataset=dataset, category=category).reindex(columns=columns).to_csv(
            parts / f"{category}_localization.csv", index=False)
        save_histograms(parts / f"{category}_hist.npz", {category: states})
        seconds = time.time() - started
        save_json({"category": category, "images": len(indices), "seconds": seconds,
                   "seconds_encode": encoded - started, "fingerprint": fingerprint, "data_hash": data_hashes[category],
                   "components": int((components["config"] == FULL).sum())}, parts / f"{category}.json")
        log.info("%s/%s: %d images in %.1f min (%.1f min to encode)", dataset, category, len(indices), seconds / 60,
                 (encoded - started) / 60)
    _merge_parts(out_dir, dataset, adapter, cfg)
    return True


def _slowest_rate(parts: Path) -> float:
    """Seconds per image of the slowest finished category, 0 before any: a category must end before the deadline."""
    return max((info["seconds"] / info["images"] for info in map(load_json, parts.glob("*.json")) if info["images"]),
               default=0.0)


def _encodes_per_image(images: pd.DataFrame) -> float:
    """Full view plus the distinct windows used by any configuration, averaged over images."""
    windows = images["windows"].fillna("").str.split()
    return 1 + float(windows.groupby(images["image_id"]).agg(lambda sets: len(set().union(*sets))).mean())


def _merge_parts(out_dir: Path, dataset: str, adapter: Adapter, cfg: Config) -> None:
    """Combine every finished category (also those of earlier runs on a category subset)."""
    parts = out_dir / "parts"
    categories = sorted(path.stem for path in parts.glob("*.json"))
    for table in ("images", "components", "localization"):
        merged = pd.concat([read_table(parts / f"{c}_{table}.csv") for c in categories], ignore_index=True)
        merged.to_csv(out_dir / f"{table}.csv", index=False)
    states = {}
    for category in categories:
        states.update(load_histograms(parts / f"{category}_hist.npz"))
    save_histograms(out_dir / "histograms.npz", states)
    info = [load_json(parts / f"{c}.json") for c in categories]
    configs = configurations(cfg.zoom, cfg.zoom.grid ** 2)
    save_json({
        "adapter": adapter.name, "score_space": adapter.score_space, "dataset": dataset,
        "categories": categories, "images": sum(i["images"] for i in info),
        "components": sum(i["components"] for i in info), "minutes": sum(i["seconds"] for i in info) / 60,
        "encodes_per_image": _encodes_per_image(read_table(out_dir / "images.csv")),
        "minutes_encode": sum(i["seconds_encode"] for i in info) / 60,
        "configs": [config_name(*c) for c in configs],
        "zoom": asdict(cfg.zoom), "evaluation": asdict(cfg.evaluation), "env": env_info(),
    }, out_dir / "meta.json")


# --------------------------------------------------------------------------- summaries


def category_metrics(images: pd.DataFrame, states: dict[str, dict[str, dict]], configs: list[str],
                     cfg: Config) -> tuple[pd.DataFrame, dict[tuple[str, str], float]]:
    """Standard and size-stratified metrics per category and configuration, plus FPR thresholds."""
    ev = cfg.evaluation
    names = size_bin_names(ev.size_edges)
    rows, thresholds = [], {}
    for category, by_config in states.items():
        in_category = images[images["category"] == category]
        for config in configs:
            state = by_config[config]
            sub = in_category[in_category["config"] == config]
            labels = sub["image_label"].to_numpy()
            row = {"category": category, "config": config,
                   "image_auroc": image_auroc(labels, sub["image_score"].to_numpy()),
                   "image_ap": image_ap(labels, sub["image_score"].to_numpy()),
                   "pixel_auroc": pixel_auroc(state), "aupro": aupro(state, ev.aupro_fpr_limit),
                   "aupro_at_0.05": aupro(state, 0.05), "pixel_ap": pixel_ap(state)}
            if config == FULL:  # the method's own image score, for the reproduction gate
                row["native_image_auroc"] = image_auroc(labels, sub["native_score"].to_numpy())
                row["native_image_ap"] = image_ap(labels, sub["native_score"].to_numpy())
            for s, name in enumerate(names):
                row[f"aupro_{name}"] = aupro(state, ev.aupro_fpr_limit, stratum=s)
                row[f"pixel_ap_{name}"] = pixel_ap(state, stratum=s)
                row[f"n_{name}"] = int(state["n_components"][s])
            thresholds[(category, config)] = threshold_at_fpr(state, ev.pixel_fpr)
            rows.append(row)
    return pd.DataFrame(rows), thresholds


def macro_average(per_category: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Mean over categories; a stratum's metrics average only the categories that have it."""
    counts = [f"n_{name}" for name in names]
    metrics = [c for c in per_category.columns if c not in ("category", "config", *counts)]
    grouped = per_category.groupby("config", sort=False)
    out = grouped[metrics].mean()
    out[counts] = grouped[counts].sum()
    for name in names:
        out[f"categories_{name}"] = grouped[f"aupro_{name}"].count()
    return out.reset_index()


def detections(components: pd.DataFrame, thresholds: dict[tuple[str, str], float]) -> pd.DataFrame:
    """Flag each component as detected at its category's pixel-FPR threshold."""
    out = components.copy()
    out["threshold"] = [thresholds[key] for key in zip(out["category"], out["config"], strict=True)]
    out["detected"] = out["score_at_hit"] >= out["threshold"]
    out["detected_any"] = out["max_score"] >= out["threshold"]
    return out


def strata_table(detected: pd.DataFrame, configs: list[str], names: list[str]) -> pd.DataFrame:
    """Pooled detection rates per configuration and size bin (plus small = first two bins, and all)."""
    small = f"{names[0]}+{names[1]}"
    labelled = detected.assign(size_bin=[names[s] for s in detected["stratum"]])
    combined = pd.concat([labelled, labelled[labelled["stratum"] < 2].assign(size_bin=small),
                          labelled.assign(size_bin="all")], ignore_index=True)
    table = combined.groupby(["config", "size_bin"]).agg(
        components=("detected", "size"), detect_rate=("detected", "mean"),
        detect_any_rate=("detected_any", "mean"), covered_frac=("covered_frac", "mean")).reset_index()
    order = {name: i for i, name in enumerate([*names, small, "all"])}
    rank = {config: i for i, config in enumerate(configs)}
    table = table.sort_values(["config", "size_bin"], key=lambda col: col.map(rank if col.name == "config" else order))
    return table.reset_index(drop=True)


def comparison_pairs(configs: list[str]) -> list[tuple[str, str]]:
    """Paired comparisons reported with bootstrap intervals (first minus second)."""
    available = set(configs)
    pairs = []
    for name in configs:
        policy, k = name.split("@")
        if policy == "topk":
            pairs.append((name, FULL))
            pairs += [(name, f"{other}@{k}") for other in ("random", "grid") if f"{other}@{k}" in available]
            if f"oracle@{k}" in available:
                pairs.append((f"oracle@{k}", name))
        elif name == REFINE:
            pairs.extend((REFINE, other) for other in refinement_references(available))
        elif policy == "refine" and f"topk@{k}" in available:
            pairs.append((name, f"topk@{k}"))
        elif policy == "all":
            pairs.append((name, FULL))
    return pairs


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0)


def bootstrap(images: pd.DataFrame, detected: pd.DataFrame, configs: list[str], names: list[str], samples: int,
              seed: int) -> pd.DataFrame:
    """Paired bootstrap over images, resampled within each category (protocol section 8).

    Metrics: pooled detection rate per size bin (and small = first two bins) and macro
    image AUROC. Thresholds stay those of the full data.
    """
    base = images[images["config"] == FULL].reset_index(drop=True)
    position = pd.Series(np.arange(len(base)), index=base["image_id"])
    groups = base.groupby("category").indices
    rng = np.random.default_rng(seed)
    weights = np.ones((samples + 1, len(base)))  # row 0: the observed sample
    for idx in groups.values():
        weights[1:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=samples)

    def per_image(frame: pd.DataFrame, values: np.ndarray) -> np.ndarray:
        out = np.zeros((len(base), len(names)))
        rows = position.loc[frame["image_id"]].to_numpy()
        np.add.at(out, (rows, frame["stratum"].to_numpy(dtype=int)), values)
        return out

    reference = detected[detected["config"] == FULL]
    counts = per_image(reference, np.ones(len(reference)))
    small = f"{names[0]}+{names[1]}"
    metrics: dict[str, dict[str, np.ndarray]] = {}
    for config in configs:
        comps = detected[detected["config"] == config]
        hits = per_image(comps, comps["detected"].to_numpy(dtype=float))
        rates = {f"detect_{name}": _ratio(weights @ hits[:, s], weights @ counts[:, s]) for s, name in enumerate(names)}
        rates[f"detect_{small}"] = _ratio(weights @ hits[:, :2].sum(1), weights @ counts[:, :2].sum(1))
        scored = images[images["config"] == config].set_index("image_id").loc[base["image_id"]]
        labels, scores = base["image_label"].to_numpy(), scored["image_score"].to_numpy()
        per_category = np.stack([weighted_auroc(labels[idx], scores[idx], weights[:, idx]) for idx in groups.values()])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # categories without both labels give NaN
            rates["image_auroc"] = np.nanmean(per_category, axis=0)
        metrics[config] = rates

    rows = []
    for a, b in comparison_pairs(configs):
        for metric in metrics[a]:
            delta = metrics[a][metric] - metrics[b][metric]
            boot = delta[1:][~np.isnan(delta[1:])]
            low, high = np.percentile(boot, [2.5, 97.5]) if len(boot) else (np.nan, np.nan)
            rows.append({"a": a, "b": b, "metric": metric, "delta": delta[0], "ci_low": low, "ci_high": high,
                         "p_le_0": float(np.mean(boot <= 0)) if len(boot) else np.nan})
    return pd.DataFrame(rows)


def summarize(out_dir: str | Path, cfg: Config) -> dict[str, pd.DataFrame]:
    """Metric tables of one method on one dataset, written next to the evaluation outputs.

    * ``summary.csv``: macro over categories per configuration, with pooled detection
      rates per size bin (``detect_*``, at least half of the component's pixels above the
      category's pixel-FPR threshold);
    * ``summary_categories.csv``, ``summary_strata.csv`` (also the "any pixel" variant);
    * ``bootstrap.csv``: paired differences with 95% intervals;
    * ``summary_localization.csv``, ``summary_coverage.csv``, ``hypotheses.csv``: protocol section 13.
    """
    out_dir = Path(out_dir)
    ev = cfg.evaluation
    names = size_bin_names(ev.size_edges)
    images = read_table(out_dir / "images.csv")
    components = read_table(out_dir / "components.csv")
    states = load_histograms(out_dir / "histograms.npz")
    configs = list(dict.fromkeys(images["config"]))

    per_category, thresholds = category_metrics(images, states, configs, cfg)
    overall = macro_average(per_category, names)
    detected = detections(components, thresholds)
    strata = strata_table(detected, configs, names)
    wide = strata.pivot(index="config", columns="size_bin", values="detect_rate")
    wide = wide[list(dict.fromkeys(strata["size_bin"]))].add_prefix("detect_")  # pivot sorts bins alphabetically
    overall = overall.merge(wide.reset_index(), on="config", how="left")
    boot = bootstrap(images, detected, configs, names, ev.bootstrap_samples, cfg.seed)

    tables = {"summary": overall, "summary_categories": per_category, "summary_strata": strata, "bootstrap": boot}
    if (out_dir / "localization.csv").exists():  # absent from runs made before results version 2
        regions = read_table(out_dir / "localization.csv")
        tables["summary_localization"] = localization_summary(regions, ev.min_regions)
        tables["summary_coverage"] = coverage_curve(regions, names, ev.pixel_fpr)
        tables["hypotheses"] = hypothesis_tests(regions, ev.pixel_fpr, ev.min_regions, ev.bootstrap_samples, cfg.seed)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    return tables
