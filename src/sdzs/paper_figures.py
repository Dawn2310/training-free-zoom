"""Paper tables and figures from the saved outputs of the final round (CPU only, nothing is encoded).

* :func:`category_gains`: Top-4 minus the full view per category (XS+S sIoU), with the
  paired image bootstrap of the main analysis restricted to one category at a time.
* :func:`size_policy_table` and :func:`plot_size_policy`: macro sIoU per size and window policy.
* :func:`replay` and :func:`plot_examples`: qualitative zoom examples rebuilt from the saved
  score grids, thresholded at the category's 1% pixel-FPR thresholds of the evaluation.

:func:`build` reads every detector and dataset of the final round and writes the results to
``runs/final/paper/``. Examples are chosen by a stated rule (:func:`pick_example`), not by eye.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image

from .config import Config, EvalConfig, ZoomConfig
from .data.staging import dataset_frame, stage_prepared
from .data.store import ImageStore
from .evaluate import load_histograms, read_table
from .final_round import METHOD, RUNS, SEED, _saved, stage_config
from .hypotheses import FULL, TOPK, _Bootstrap, _in_group, _macro, _row
from .metrics import threshold_at_fpr
from .report import DATASET_NAMES, INK, INK_2, SERIES, SURFACE, _legend, _save, _style
from .sizes import defect_regions, size_bin_index, size_bin_names
from .utils import RunPaths, get_logger, save_json
from .zoom import encode_full, encode_windows, fuse_policy, layout_boxes

EV = EvalConfig()
OUT = "final/paper"
GAIN_SAMPLES = 10_000
SOURCES = (  # detector, method, dataset, stage of the final round that evaluated it
    ("AnomalyCLIP", "anomalyclip", "mvtec", "mechanism"),
    ("AnomalyCLIP", "anomalyclip", "visa", "mechanism"),
    ("AnomalyCLIP", "anomalyclip", "mpdd", "validation"),
    ("VisualAD", "visualad", "mvtec", "mechanism"),
    ("VisualAD", "visualad", "visa", "mechanism"),
    ("VisualAD", "visualad", "mpdd", "validation"),
)
POLICIES = {"full@0": "Full image", "grid@4": "Grid-4", "random@4": "Random-4", "topk@4": "Top-4"}
POLICY_STYLE = {  # colour follows the policy in every panel; the full view is the neutral reference
    "full@0": {"color": INK_2, "linestyle": (0, (3, 2)), "marker": "D"},
    "grid@4": {"color": SERIES[2], "linestyle": "-", "marker": "s"},
    "random@4": {"color": SERIES[1], "linestyle": "-", "marker": "^"},
    "topk@4": {"color": SERIES[0], "linestyle": "-", "marker": "o"},
}
TRUTH, PREDICTION, SELECTED, CANDIDATE = SERIES[2], SERIES[1], SERIES[0], "#c2c2c2"


def _at(regions: pd.DataFrame, ev: EvalConfig = EV) -> pd.DataFrame:
    return regions[np.isclose(regions["fpr"], ev.pixel_fpr)]


# --------------------------------------------------------------------------- inputs


def output_dir(cfg: Config, method: str, dataset: str, stage: str, visualad_run: str | None = None) -> Path | None:
    """Evaluation folder of one source: ``runs/final/<stage>`` for AnomalyCLIP, NB07's run for VisualAD.

    Without ``visualad_run`` the VisualAD run is found by its ``<stage>/eval/visualad/<dataset>``
    folder; None when absent, an error when several runs match.
    """
    if method == METHOD:
        out = RunPaths(cfg.paths.runs / RUNS[stage]).evaluation(method, dataset)
        return out if (out / "localization.csv").exists() else None
    if visualad_run:
        out = RunPaths(cfg.paths.runs / visualad_run / stage).evaluation(method, dataset)
        return out if (out / "localization.csv").exists() else None
    found = sorted(p.parent for p in cfg.paths.runs.glob(f"**/{stage}/eval/{method}/{dataset}/localization.csv"))
    if len(found) > 1:
        raise FileNotFoundError(f"Several {method} runs for {dataset}: {found}; set visualad_run")
    return found[0] if found else None


# --------------------------------------------------------------------------- per-category gains


def category_gains(regions: pd.DataFrame, samples: int = GAIN_SAMPLES, seed: int = SEED, *,
                   group: str = "XS+S", min_regions: int = EV.min_regions) -> pd.DataFrame:
    """Top-4 minus full view per eligible category, then the macro over them (last row, ``category`` = "all").

    Each category is resampled by its own images on the draws of the main analysis, so the
    macro row equals the Top-4 gain of the final-round report.
    """
    at = _at(regions)
    at = at[at["config"].isin([FULL, TOPK])].assign(hit=lambda t: (t["coverage"] > 0).astype(float))
    boot = _Bootstrap(at, min_regions, samples, seed)
    eligible = sorted(boot.categories(FULL, group))
    small = _in_group(at[at["config"] == FULL], group)
    rows = []
    for name, keep in [*[(c, {c}) for c in eligible], ("all", set(eligible))]:
        full, topk = (boot.macro(config, group, "siou", keep) for config in (FULL, TOPK))
        test = _row("", "", topk - full)
        rows.append({"category": name, "regions": int(small["category"].isin(keep).sum()),
                     "images": int(small.loc[small["category"].isin(keep), "image_id"].nunique()),
                     "full": full[0], "topk": topk[0], "delta": test["delta"], "ci_low": test["ci_low"],
                     "ci_high": test["ci_high"], "p": test["p"],
                     "hit_full": boot.macro(FULL, group, "hit", keep)[0],
                     "hit_topk": boot.macro(TOPK, group, "hit", keep)[0]})
    return pd.DataFrame(rows)


def gain_summary(gains: pd.DataFrame) -> pd.DataFrame:
    """Per detector and dataset: categories, how many gain, and how many with an interval above zero."""
    per = gains[gains["category"] != "all"]
    return per.groupby(["detector", "dataset"], sort=False).agg(
        categories=("category", "size"), positive=("delta", lambda d: int((d > 0).sum())),
        ci_above_zero=("ci_low", lambda d: int((d > 0).sum())), ci_below_zero=("ci_high", lambda d: int((d < 0).sum())),
        smallest=("delta", "min"), largest=("delta", "max")).reset_index()


def _points(value: float) -> str:
    return "—" if pd.isna(value) else f"{100 * value:+.2f}"


def gain_markdown(gains: pd.DataFrame) -> str:
    """Per-category table for the paper, in points, the macro of each block in bold."""
    lines = ["| Detector | Dataset | Category | Regions | Full image | Top-4 | Top-4 − full image [95% CI] |",
             "|---|---|---|---:|---:|---:|---:|"]
    for row in gains.itertuples():
        macro = row.category == "all"
        name = "**All eligible (macro)**" if macro else str(row.category).replace("_", " ")
        delta = f"{_points(row.delta)} [{_points(row.ci_low)}, {_points(row.ci_high)}]"
        cells = [row.detector, DATASET_NAMES.get(row.dataset, row.dataset), name, str(row.regions),
                 f"{100 * row.full:.2f}", f"{100 * row.topk:.2f}", f"**{delta}**" if macro else delta]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- sIoU by size and policy


def size_policy_table(regions: pd.DataFrame, min_regions: int = EV.min_regions) -> pd.DataFrame:
    """Macro sIoU per size and policy (categories with at least ``min_regions`` regions of that size)."""
    at = _at(regions)
    rows = []
    for config in POLICIES:
        of_config = at[at["config"] == config]
        if of_config.empty:
            continue
        for size in size_bin_names(EV.size_edges):
            siou, categories = _macro(_in_group(of_config, size), "siou", min_regions)
            rows.append({"config": config, "size": size, "siou": siou, "categories": categories,
                         "regions": len(_in_group(of_config, size))})
    return pd.DataFrame(rows)


def plot_size_policy(table: pd.DataFrame, path: Path) -> Figure:
    """One panel per detector (rows) and dataset (columns); sizes on x, macro sIoU in points on y."""
    detectors = list(dict.fromkeys(table["detector"]))
    datasets = list(dict.fromkeys(table["dataset"]))
    sizes = size_bin_names(EV.size_edges)
    fig = Figure(figsize=(7.0, 2.1 * len(detectors) + 0.5), layout="constrained")
    axes = fig.subplots(len(detectors), len(datasets), squeeze=False, sharex=True)
    top = float(np.nanmax(table["siou"])) * 100
    for r, detector in enumerate(detectors):
        for c, dataset in enumerate(datasets):
            ax = axes[r][c]
            _style(ax)
            panel = table[(table["detector"] == detector) & (table["dataset"] == dataset)]
            for config, style in POLICY_STYLE.items():
                rows = panel[panel["config"] == config].set_index("size").reindex(sizes)
                y = np.where(rows["categories"].fillna(0) > 0, rows["siou"] * 100, np.nan)
                ax.plot(range(len(sizes)), y, color=style["color"], linestyle=style["linestyle"],
                        linewidth=2.0 if config == TOPK else 1.25, marker=style["marker"], markersize=5,
                        markerfacecolor=style["color"], markeredgecolor=SURFACE, markeredgewidth=0.8,
                        label=POLICIES[config], zorder=3 if config == TOPK else 2)
            ax.set_xticks(range(len(sizes)), sizes)
            ax.set_ylim(0, top * 1.08)
            ax.set_title(f"{detector}, {DATASET_NAMES.get(dataset, dataset)}", fontsize=8, color=INK, loc="left")
            if c == 0:
                ax.set_ylabel("sIoU (points)", fontsize=7, color=INK_2)
            if r == len(detectors) - 1:
                ax.set_xlabel("Defect size", fontsize=7, color=INK_2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    _legend(fig, handles, labels, len(labels))
    return _save(fig, path)


# --------------------------------------------------------------------------- qualitative examples


def pick_example(regions: pd.DataFrame, quantile: float, min_regions: int = EV.min_regions) -> tuple[str, float]:
    """Image at the ``quantile`` of the per-image change in mean XS+S sIoU (Top-4 minus full view).

    Only images with XS+S regions in eligible categories count; ties go to the first image id.
    """
    small = _in_group(_at(regions), "XS+S")
    counts = small[small["config"] == FULL].groupby("category").size()
    small = small[small["category"].isin(counts[counts >= min_regions].index)]
    per_image = small[small["config"].isin([FULL, TOPK])].pivot_table(index="image_id", columns="config",
                                                                       values="siou", aggfunc="mean")
    change = (per_image[TOPK] - per_image[FULL]).dropna().reset_index(name="change")
    change = change.sort_values(["change", "image_id"], kind="stable").reset_index(drop=True)
    row = change.iloc[int(round(quantile * (len(change) - 1)))]
    return str(row["image_id"]), float(row["change"])


@dataclass
class Example:
    """Everything one row of the example figure shows, at the prepared image size."""

    image_id: str
    title: str
    image: np.ndarray  # (H, W, 3) uint8
    labels: np.ndarray  # defect regions, 0 = background
    small: np.ndarray  # bool, the XS+S regions
    base: np.ndarray  # full-view logits
    boxes: np.ndarray  # (16, 4) candidate windows, x0 y0 x1 y1
    windows: list[int]  # the Top-4 windows
    predictions: dict[str, np.ndarray]  # config -> thresholded map at the 1% pixel FPR
    siou: dict[str, float] = field(default_factory=dict)  # config -> mean sIoU of the image's XS+S regions


@torch.no_grad()
def replay(adapter, store: ImageStore, index: int, out_dir: Path, zoom: ZoomConfig, ev: EvalConfig = EV,
           title: str = "") -> Example:
    """Rebuild the full view and Top-4 of one image exactly as the evaluation fused and thresholded them.

    ``adapter`` serves the saved grids (a read-only :class:`~sdzs.methods.saved.SavedAdapter`);
    the windows come from ``images.csv`` and the thresholds from ``histograms.npz`` of ``out_dir``.
    """
    row = store.row(index)
    image_id, category = row["image_id"], row["category"]
    adapter.set_category(row["dataset"], category)
    adapter.set_image(image_id)
    image = store.load_uint8(index)
    mask = store.eval_mask(index).numpy()
    labels, count = defect_regions(mask, ev.region_merge)
    chosen = read_table(out_dir / "images.csv").set_index(["image_id", "config"]).loc[(image_id, TOPK), "windows"]
    windows = [int(w) for w in str(chosen).split()]
    base, _ = encode_full(adapter, image, ev.prob_eps)
    boxes = layout_boxes(image.shape[1], image.shape[2], zoom.grid, zoom.overlap)
    views = encode_windows(adapter, image, base, boxes, windows, zoom, ev.prob_eps)
    maps = {FULL: base, TOPK: fuse_policy(views, windows, zoom, "topk", adapter.feature_grid)}
    states = load_histograms(out_dir / "histograms.npz")[category]
    predictions = {config: (scores >= threshold_at_fpr(states[config], ev.pixel_fpr)).cpu().numpy()
                   for config, scores in maps.items()}
    area = np.bincount(labels.ravel(), minlength=count + 1)[1:] / labels.size
    small_ids = np.flatnonzero(np.atleast_1d(size_bin_index(area, ev.size_edges)) < 2) + 1
    return Example(image_id=image_id, title=title, image=image.permute(1, 2, 0).numpy(), labels=labels,
                   small=np.isin(labels, small_ids), base=base.cpu().numpy(),
                   boxes=boxes[:zoom.grid ** 2].numpy(), windows=windows, predictions=predictions)


def _focus(example: Example, share: float = 0.3, margin: float = 0.4) -> tuple[int, int, int, int]:
    """Square around the XS+S regions (or every region), at least ``share`` of the shorter side,
    with ``margin`` of their extent added so that no region touches the edge."""
    target = example.small if example.small.any() else example.labels > 0
    height, width = target.shape
    ys, xs = np.nonzero(target)
    if not len(ys):
        return 0, 0, width, height
    extent = max(int(np.ptp(ys)), int(np.ptp(xs)))
    side = max(int(share * min(height, width)), int((1 + margin) * extent) + 32)
    side = min(side, height, width)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    y0 = int(np.clip(cy - side // 2, 0, height - side))
    x0 = int(np.clip(cx - side // 2, 0, width - side))
    return x0, y0, x0 + side, y0 + side


def _boxes(ax, boxes: np.ndarray, colour: str, width: float, style: str = "-") -> None:
    for x0, y0, x1, y1 in boxes:
        ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, edgecolor=colour,
                               linewidth=width, linestyle=style))


def _overlay(ax, example: Example, prediction: np.ndarray | None) -> None:
    ax.imshow(example.image, interpolation="nearest")
    if prediction is not None:
        layer = np.zeros((*prediction.shape, 4))
        layer[prediction] = (*_rgb(PREDICTION), 0.55)
        ax.imshow(layer, interpolation="nearest")
    ax.contour((example.labels > 0).astype(float), levels=[0.5], colors=[TRUTH], linewidths=1.0)


def _rgb(colour: str) -> tuple[float, float, float]:
    value = colour.lstrip("#")
    return tuple(int(value[i:i + 2], 16) / 255 for i in (0, 2, 4))


def plot_examples(examples: list[Example], path: Path) -> Figure:
    """Rows of (a) image and defect, (b) full-view map with the candidate and chosen windows,
    (c) full view and (d) Top-4 at the 1% pixel FPR, (c) and (d) enlarged around the small defects."""
    fig = Figure(figsize=(7.0, 1.85 * len(examples) + 0.45), layout="constrained")
    axes = fig.subplots(len(examples), 4, squeeze=False)
    for r, example in enumerate(examples):
        x0, y0, x1, y1 = _focus(example)
        a, b, c, d = axes[r]
        _overlay(a, example, None)
        _boxes(a, example.boxes[example.windows], SELECTED, 1.2)
        _boxes(a, np.array([[x0, y0, x1, y1]]), INK, 0.8, (0, (2, 2)))
        b.imshow(example.base, cmap="Greys", interpolation="nearest")
        _boxes(b, example.boxes, CANDIDATE, 0.5, (0, (2, 2)))
        _boxes(b, example.boxes[example.windows], SELECTED, 1.2)
        for ax, config, name in ((c, FULL, "Full image"), (d, TOPK, "Top-4")):
            _overlay(ax, example, example.predictions[config])
            if config == TOPK:
                _boxes(ax, example.boxes[example.windows], SELECTED, 1.2)
            ax.set_xlim(x0 - 0.5, x1 - 0.5)
            ax.set_ylim(y1 - 0.5, y0 - 0.5)
            siou = example.siou.get(config)
            ax.set_title(name if siou is None else f"{name}: sIoU {siou:.2f}", fontsize=7, color=INK, loc="left")
        a.set_title("Image, Top-4 windows", fontsize=7, color=INK, loc="left")
        a.set_ylabel(example.title.replace(": ", "\n", 1), fontsize=7, color=INK)
        b.set_title("Full-view map", fontsize=7, color=INK, loc="left")
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#c2c2c2")
                spine.set_linewidth(0.5)
    handles = [Line2D([], [], color=TRUTH, linewidth=1.0), Patch(facecolor=PREDICTION, alpha=0.55),
               Line2D([], [], color=SELECTED, linewidth=1.2), Line2D([], [], color=CANDIDATE, linewidth=0.8,
                                                                  linestyle=(0, (2, 2))),
               Line2D([], [], color=INK, linewidth=0.8, linestyle=(0, (2, 2)))]
    labels = ["Annotated defect", "Prediction at 1% pixel FPR", "Top-4 window", "Candidate window",
              "Enlarged area"]
    _legend(fig, handles, labels, len(labels))
    return _save(fig, path)


# --------------------------------------------------------------------------- everything


def replay_example(cfg: Config, method: str, dataset: str, stage: str, out_dir: Path, image_id: str,
                   title: str) -> Example:
    """:func:`replay` for one evaluated image, from the saved grids of the final round on the CPU."""
    run = stage_config(cfg, stage)
    frame = dataset_frame(cfg, dataset)
    index = int(np.flatnonzero(frame["image_id"].to_numpy() == image_id)[0])
    stage_prepared(cfg, [dataset])
    adapter = _saved(run, method, torch.device("cpu"), read_only=True)
    return replay(adapter, ImageStore(frame, cfg.paths.prepared_local), index, out_dir, run.zoom, EV, title)


def export_panels(example: Example, folder: Path) -> None:
    """Plain panels of the method diagram at the prepared image size:
    the image, its full-view map, and the Top-4 prediction whole and enlarged around the small defects."""
    folder.mkdir(parents=True, exist_ok=True)
    low, high = float(example.base.min()), float(example.base.max())
    scaled = (example.base - low) / max(high - low, 1e-12)
    overlay = example.image.astype(float)
    mask = example.predictions[TOPK]
    overlay[mask] = 0.45 * overlay[mask] + 0.55 * 255 * np.array(_rgb(PREDICTION))
    x0, y0, x1, y1 = _focus(example)
    panels = {"image": example.image, "full_view_map": 255 * colormaps["Greys"](scaled)[..., :3],
              "prediction_full": overlay, "prediction": overlay[y0:y1, x0:x1]}
    for name, panel in panels.items():
        Image.fromarray(np.asarray(panel).round().astype(np.uint8)).save(folder / f"{name}.png")


def _first(table: pd.DataFrame, keys: tuple[str, ...] = ("detector", "dataset")) -> pd.DataFrame:
    return table[[*keys, *[c for c in table.columns if c not in keys]]]


def build(cfg: Config, *, visualad_run: str | None = None, quantiles: tuple[float, ...] = (0.75, 0.10),
          example_method: str = METHOD, samples: int = GAIN_SAMPLES) -> dict[str, pd.DataFrame]:
    """Per-category gains, sIoU by size and policy, and the example figures, in ``runs/final/paper/``."""
    root = cfg.paths.runs / OUT
    root.mkdir(parents=True, exist_ok=True)
    log = get_logger()
    gains, sizes, missing, sources = [], [], [], []
    for detector, method, dataset, stage in SOURCES:
        out = output_dir(cfg, method, dataset, stage, visualad_run)
        if out is None:
            missing.append(f"{detector}/{dataset}")
            log.warning("No %s results for %s: skipped", detector, dataset)
            continue
        regions = read_table(out / "localization.csv")
        log.info("%s, %s: per-category gains with %d draws", detector, dataset, samples)
        gains.append(category_gains(regions, samples).assign(detector=detector, dataset=dataset))
        sizes.append(size_policy_table(regions).assign(detector=detector, dataset=dataset))
        sources.append({"detector": detector, "dataset": dataset, "folder": str(out)})
        if method == example_method:
            sources[-1].update(method=method, stage=stage, regions=regions, out=out)
    if not gains:
        raise FileNotFoundError(f"No evaluation outputs found under {cfg.paths.runs}")
    tables = {"category_gains": _first(pd.concat(gains, ignore_index=True)),
              "size_policy": _first(pd.concat(sizes, ignore_index=True))}
    tables["gain_summary"] = gain_summary(tables["category_gains"])
    for name, table in tables.items():
        table.to_csv(root / f"{name}.csv", index=False)
    (root / "category_gains.md").write_text(gain_markdown(tables["category_gains"]), encoding="utf-8")
    plot_size_policy(tables["size_policy"], root / "fig_size_policy")

    chosen = []
    for quantile in quantiles:
        examples = []
        for source in [s for s in sources if "method" in s]:
            image_id, change = pick_example(source["regions"], quantile)
            title = f"{DATASET_NAMES.get(source['dataset'], source['dataset'])}: {image_id.split('/', 1)[1]}"
            example = replay_example(cfg, source["method"], source["dataset"], source["stage"], source["out"],
                                     image_id, title)
            at = _in_group(_at(source["regions"]), "XS+S")
            mine = at[at["image_id"] == image_id]
            example.siou = {config: float(mine.loc[mine["config"] == config, "siou"].mean()) for config in (FULL, TOPK)}
            examples.append(example)
            chosen.append({"quantile": quantile, "detector": source["detector"], "dataset": source["dataset"],
                           "image_id": image_id, "change": change})
        if examples:
            plot_examples(examples, root / f"fig_zoom_examples_q{round(100 * quantile):02d}")
    tables["examples"] = pd.DataFrame(chosen)
    tables["examples"].to_csv(root / "examples.csv", index=False)
    save_json({"missing": missing, "sources": [{k: s[k] for k in ("detector", "dataset", "folder")} for s in sources],
               "samples": samples, "seed": SEED, "quantiles": list(quantiles)}, root / "paper.json")
    return tables

