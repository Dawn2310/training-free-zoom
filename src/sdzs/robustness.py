"""Exploratory robustness checks replayed from the saved score grids (protocol section 12, 29/12/2026).

Every map is rendered again from the grids that the earlier runs kept on Drive, so one pass
covers many settings without the encoder:

* smoothing: a detector blurs its own square map, so a crop is blurred ``MAGNIFICATION``
  times less than the full view once pasted into the image. ``full_fine`` gives the full view
  the blur of a crop, ``full_raw`` none, ``topk_wide`` and ``low_wide`` give crops the blur of
  the full view;
* false-positive rates from 0.1% to 5% for the main configurations;
* fusion weight ``lam``, and where all 16 windows are saved: the fraction that scores a window,
  the four central windows and five seeds of the random windows.

The GPU is needed for the rendering speed and for :func:`extra_size`, which times the input
sizes between the locked one and the next candidate and evaluates the largest that is as fast
as Top-4. No check changes a locked setting.
"""

from __future__ import annotations

import contextlib
import json
import time
import zlib
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from .config import Config, EvalConfig, ZoomConfig
from .data.staging import dataset_frame, stage_prepared
from .data.store import EvalDataset, ImageStore
from .evaluate import _check_saved, _data_hash, _slowest_rate, load_histograms, read_table, save_histograms
from .final_round import (DEVELOPMENT, HIRES, HIRES_SIZES, LATENCY_MINUTES, ROOT, SAMPLES, SEED, SWEEP_MINUTES,
                          VALIDATION, _evaluate, _free, _record_encodes, _saved, _timed, matched_size, stage_config)
from .fusion_study import _MasksOnly, categories
from .geometry import box_iou
from .hypotheses import FULL, TOPK, _Bootstrap, _row
from .latency import summarize_latency
from .localization import region_localization
from .methods.saved import SavedAdapter
from .metrics import (PixelHistogram, aupro, aupro_threshold_sweep, image_ap, image_auroc, pixel_ap, pixel_auroc,
                      threshold_at_fpr)
from .sizes import size_bin_index
from .utils import RunPaths, default_device, get_logger, gpu_kind, load_json, resolve_workers, save_json
from .zoom import (encode_full, encode_windows, fuse, grid_order, layout_boxes, random_order, select, topk_mean,
                   window_scores)

OUT = "robustness"
METHOD, OTHER = "anomalyclip", "visualad"
EV, ZOOM = EvalConfig(), ZoomConfig()
BUDGET = 4
MAGNIFICATION = 1 + (ZOOM.grid - 1) * (1 - ZOOM.overlap)  # image side / window side = 3.1
SIGMA = 4.0  # both detectors, in pixels of their square input
INPUT_SIDE = 518
FINE, WIDE = SIGMA / MAGNIFICATION, SIGMA * MAGNIFICATION
BLOCKS = tuple((w, w + 1, w + ZOOM.grid, w + ZOOM.grid + 1)  # 2 x 2 neighbours; their IoU (0.18) exceeds the limit
               for w in range(ZOOM.grid * (ZOOM.grid - 1)) if w % ZOOM.grid < ZOOM.grid - 1)
CENTRAL = BLOCKS[len(BLOCKS) // 2]
FPRS = (0.001, 0.005, 0.01, 0.02, 0.05)
SENSITIVITY = ("full", "topk", "random", "low")  # evaluated at every rate, like the full view at larger sizes
REPLAY_TOLERANCE = 0.005  # sIoU of one category against the stored run


@dataclass(frozen=True)
class Variant:
    """One way to build a map from saved grids; the defaults are the locked settings."""

    policy: str = "topk"  # full, center, block or a policy of :mod:`sdzs.zoom`
    base_sigma: float = SIGMA  # blur of a map used alone; windows are always chosen and fused on the locked one
    crop_sigma: float = SIGMA
    lam: float = ZOOM.lam
    frac: float = ZOOM.window_score_frac  # 0 stands for the maximum
    seed: int = ZOOM.seed


VARIANTS = {
    "full": Variant("full"), "full_fine": Variant("full", base_sigma=FINE), "full_raw": Variant("full", base_sigma=0.0),
    "topk": Variant(), "topk_wide": Variant(crop_sigma=WIDE),
    "low": Variant("topk_low"), "low_wide": Variant("topk_low", crop_sigma=WIDE),
    "random": Variant("random"), "grid": Variant("grid"),
    "lam1": Variant(lam=1.0), "lam2": Variant(lam=2.0), "lam8": Variant(lam=8.0),
}
DENSE_VARIANTS = {  # they may select any of the 16 windows
    "center": Variant("center"), **{f"random_s{seed}": Variant("random", seed=seed) for seed in range(1, 5)},
    "frac01": Variant(frac=0.01), "frac05": Variant(frac=0.05), "frac_max": Variant(frac=0.0),
}
RANDOM_SEEDS = ("random", *(name for name in DENSE_VARIANTS if name.startswith("random_s")))
STORED = {"full": FULL, "topk": TOPK, "random": "random@4", "grid": "grid@4", "low": "topk_low@4"}


@dataclass(frozen=True)
class Job:
    """Replay of one saved evaluation with other settings."""

    name: str  # folder of the results
    detector: str
    dataset: str
    method: str  # key of the adapter options in ``settings``
    settings: Config
    variants: dict[str, Variant]
    stored: Path | None  # evaluation folder that the replay must reproduce; None when there is none
    stored_names: dict[str, str]  # variant -> its configuration in that folder
    live: bool = False  # encode the views that were never saved, and save them
    categories: tuple[str, ...] | None = None  # default: the test categories of the dataset


# --------------------------------------------------------------------------- maps


@contextlib.contextmanager
def smoothing(adapter: SavedAdapter, sigma: float) -> Iterator[None]:
    """Render the maps of ``adapter`` with another Gaussian; the grids and their folder do not change."""
    method, locked = adapter.method, adapter.method.sigma
    method.sigma = sigma
    try:
        yield
    finally:
        method.sigma = locked


def best_block(scores: torch.Tensor) -> tuple[int, ...]:
    """The 2 x 2 block of neighbouring windows with the highest total score; the first one wins ties."""
    return max(BLOCKS, key=lambda block: float(scores[list(block)].sum()))


class Replay:
    """The map of every variant for one image."""

    def __init__(self, adapter: SavedAdapter, variants: dict[str, Variant]):
        self.adapter, self.variants = adapter, variants
        self.zoomed = {name: variant for name, variant in variants.items() if variant.policy != "full"}
        self.layouts: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, list[int]]] = {}
        self.encodes: dict[str, int] = {}  # encoder passes of every variant for the latest image

    def _windows(self, base: torch.Tensor, image_id: str) -> tuple[torch.Tensor, dict[str, tuple[int, ...]]]:
        size, n = tuple(base.shape), ZOOM.grid ** 2
        if size not in self.layouts:
            boxes = layout_boxes(*size, ZOOM.grid, ZOOM.overlap)
            self.layouts[size] = boxes, box_iou(boxes[:n]), grid_order(boxes[:n])
        boxes, iou, spread = self.layouts[size]
        scores = {frac: window_scores(base, boxes[:n], frac).cpu() for frac in {v.frac for v in self.zoomed.values()}}
        index = zlib.crc32(image_id.encode())

        def choose(v: Variant) -> tuple[int, ...]:
            if v.policy == "center":
                return CENTRAL
            if v.policy == "block":
                return best_block(scores[v.frac])
            return select(v.policy, BUDGET, scores=scores[v.frac], iou=iou, iou_limit=ZOOM.iou_limit, grid=spread,
                          random_order=random_order(n, v.seed, index))[0]

        return boxes, {name: choose(v) for name, v in self.zoomed.items()}

    def maps(self, image: torch.Tensor, image_id: str) -> Iterator[tuple[str, torch.Tensor]]:
        """With a read-only adapter ``image`` gives the size only, and a view that was never encoded raises an error."""
        self.adapter.set_image(image_id)
        bases = {}
        for sigma in {SIGMA, *(v.base_sigma for v in self.variants.values())}:
            with smoothing(self.adapter, sigma):
                bases[sigma] = encode_full(self.adapter, image, EV.prob_eps)[0]
        views, windows = {}, {}
        if self.zoomed:
            boxes, windows = self._windows(bases[SIGMA], image_id)
            for sigma in {v.crop_sigma for v in self.zoomed.values()}:
                needed = sorted({w for name, v in self.zoomed.items() if v.crop_sigma == sigma for w in windows[name]})
                with smoothing(self.adapter, sigma):
                    views[sigma] = encode_windows(self.adapter, image, bases[SIGMA], boxes, needed, ZOOM, EV.prob_eps)
        self.encodes = {name: 1 + len(windows.get(name, ())) for name in self.variants}
        for name, variant in self.variants.items():
            if name in windows:
                yield name, fuse(views[variant.crop_sigma], windows[name], variant.lam)
            else:
                yield name, bases[variant.base_sigma]


# --------------------------------------------------------------------------- one category


def rates(name: str) -> tuple[float, ...]:
    is_hires = name.startswith("hr") and not name.endswith("_fine")
    return FPRS if name in SENSITIVITY or is_hires else (EV.pixel_fpr,)


def replay_category(replay: Replay, store: ImageStore, indices: list[int], device: torch.device,
                    workers: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    """Regions, image scores and histograms; the second pass thresholds the maps of defective images."""
    data = EvalDataset(store, EV.region_merge)

    def samples(selected: list[int]) -> Iterator[tuple[str, dict, np.ndarray]]:
        """Image id, labels and the size stratum of every region."""
        for sample in DataLoader(Subset(data, selected), batch_size=None, num_workers=workers):
            labels = sample["labels"].numpy()
            area = np.bincount(labels.ravel(), minlength=sample["n_components"] + 1)[1:]
            yield store.frame.at[sample["index"], "image_id"], sample, size_bin_index(area / labels.size, EV.size_edges)

    hists = {name: PixelHistogram(EV.hist_bins, *EV.logit_range, len(EV.size_edges) + 1, device)
             for name in replay.variants}
    scores = []
    for image_id, sample, strata in samples(indices):
        labels, standard = (sample[key].to(device).long().reshape(-1) for key in ("labels", "std_labels"))
        of_region = torch.zeros(sample["n_components"] + 1, dtype=torch.long, device=device)
        of_region[1:] = torch.as_tensor(strata, dtype=torch.long, device=device)
        sizes = torch.bincount(labels, minlength=len(of_region))
        standard_sizes = torch.bincount(standard, minlength=sample["n_std"] + 1)
        for name, fused in replay.maps(sample["image"].to(device), image_id):
            hists[name].update(fused.reshape(-1), labels, sizes, of_region, standard, standard_sizes)
            scores.append({"image_id": image_id, "config": name,
                           "image_label": int(store.frame.at[sample["index"], "image_label"]),
                           "image_score": float(topk_mean(fused, EV.image_score_frac)),
                           "encodes": replay.encodes[name]})
    states = {name: hist.state() for name, hist in hists.items()}
    thresholds = {name: {fpr: threshold_at_fpr(state, fpr) for fpr in rates(name)} for name, state in states.items()}

    tables = []
    defective = [i for i in indices if int(store.frame.at[i, "image_label"]) == 1]
    for image_id, sample, strata in samples(defective):
        labels, count = sample["labels"].numpy(), sample["n_components"]
        if not count:
            continue
        for name, fused in replay.maps(sample["image"].to(device), image_id):
            for fpr, threshold in thresholds[name].items():
                table = region_localization((fused >= threshold).cpu().numpy(), labels, count)
                tables.append(table.assign(image_id=image_id, stratum=strata, config=name, fpr=fpr))
    columns = ["image_id", "component", "stratum", "config", "fpr", "area_px", "coverage", "osr", "siou"]
    regions = pd.concat(tables, ignore_index=True)[columns] if tables else pd.DataFrame(columns=columns)
    return regions, pd.DataFrame(scores), states


def replay_error(regions: pd.DataFrame, stored: pd.DataFrame, names: dict[str, str]) -> float:
    """Largest difference in mean sIoU at 1% between the replay of one category and the stored run."""
    keys = ["config", "image_id", "component"]
    ours = regions[np.isclose(regions["fpr"], EV.pixel_fpr) & regions["config"].isin(list(names))]
    theirs = stored[np.isclose(stored["fpr"], EV.pixel_fpr) & stored["config"].isin(list(names.values()))]
    theirs = theirs.assign(config=theirs["config"].map({value: key for key, value in names.items()}))
    both = ours[[*keys, "siou"]].merge(theirs[[*keys, "siou"]], on=keys, how="outer", validate="one_to_one",
                                       suffixes=("", "_stored"))
    if both.isna().any().any() or set(both["config"]) != set(names):
        raise RuntimeError("The replay covers other regions than the stored evaluation")
    means = both.groupby("config")[["siou", "siou_stored"]].mean()
    return float((means["siou"] - means["siou_stored"]).abs().max())


def run_job(job: Job, adapter: SavedAdapter, store: ImageStore, folder: Path, device: torch.device,
            deadline: float | None = None, make: Callable[..., Replay] | None = None) -> bool:
    """Replay every category of ``store``; finished ones are skipped, False when the deadline stops it.

    ``make`` builds the replay of a category from ``(adapter, variants, store, indices, device, workers)``.
    """
    frame, log = store.frame, get_logger()
    names = list(dict.fromkeys(frame["category"]))
    folder.mkdir(parents=True, exist_ok=True)
    fingerprint = json.loads(json.dumps({
        "method": adapter.fingerprint(), "variants": {name: asdict(v) for name, v in job.variants.items()},
        "fprs": FPRS, "evaluation": asdict(EV)}))
    hashes = {name: _data_hash(frame[frame["category"] == name]) for name in names}
    _check_saved(folder, fingerprint, hashes)
    todo = [name for name in names if not (folder / f"{name}.json").exists()]
    stored = read_table(job.stored / "localization.csv") if todo and job.stored else None
    workers = resolve_workers(job.settings.data.num_workers)
    for name in todo:
        indices = frame.index[frame["category"] == name].tolist()
        if deadline is not None and time.time() + len(indices) * _slowest_rate(folder) > deadline:
            log.warning("Not enough time left for %s/%s/%s: run again to resume", job.name, job.dataset, name)
            return False
        started = time.time()
        adapter.set_category(job.dataset, name)
        replay = (make(adapter, job.variants, store, indices, device, workers) if make
                  else Replay(adapter, job.variants))
        regions, scores, states = replay_category(replay, store, indices, device, workers)
        adapter.flush()
        error = (0.0 if stored is None
                 else replay_error(regions, stored[stored["category"] == name], job.stored_names))
        if error > REPLAY_TOLERANCE:
            raise RuntimeError(f"{job.name}/{job.dataset}/{name}: sIoU differs from {job.stored} by {error:.4f}")
        regions.assign(category=name).to_csv(folder / f"{name}_regions.csv", index=False)
        scores.assign(category=name).to_csv(folder / f"{name}_images.csv", index=False)
        save_histograms(folder / f"{name}_hist.npz", {name: states})
        seconds = time.time() - started
        save_json({"images": len(indices), "seconds": seconds, "replay_error": error, "fingerprint": fingerprint,
                   "data_hash": hashes[name], "score_space": adapter.score_space}, folder / f"{name}.json")
        log.info("%s/%s/%s: %d images in %.1f min, replay error %.5f", job.name, job.dataset, name, len(indices),
                 seconds / 60, error)
    return True


# --------------------------------------------------------------------------- jobs


def _stage(dataset: str) -> str:
    return "validation" if dataset == VALIDATION else "mechanism"


def _categories(cfg: Config, dataset: str) -> list[str] | None:
    return None if dataset == VALIDATION else categories(cfg, dataset, holdout=True)


def detector_jobs(cfg: Config) -> list[Job]:
    """Both detectors on the test sets of the paper; VisualAD kept all 16 windows only on MPDD."""
    jobs = []
    for dataset in (*DEVELOPMENT, VALIDATION):
        for method, run in ((METHOD, ROOT), (OTHER, OTHER)):
            dense = method == METHOD or dataset == VALIDATION
            jobs.append(Job(method, method, dataset, method, stage_config(cfg, _stage(dataset)),
                            {**VARIANTS, **(DENSE_VARIANTS if dense else {})},
                            RunPaths(cfg.paths.runs / run / _stage(dataset)).evaluation(method, dataset), STORED))
    return jobs


def hires_jobs(cfg: Config, size: int, runs: dict[str, str]) -> list[Job]:
    """The full view at ``size`` px, as evaluated in ``runs[dataset]``, also with the blur of a crop."""
    name = f"hr{size}"
    fine = SIGMA * size / INPUT_SIDE / MAGNIFICATION
    variants = {name: Variant("full"), f"{name}_fine": Variant("full", base_sigma=fine)}
    return [Job(name, METHOD, dataset, HIRES, stage_config(cfg, _stage(dataset), size=size), variants,
                RunPaths(cfg.paths.runs / run).evaluation(HIRES, dataset), {name: FULL})
            for dataset, run in runs.items()]


def _folder(cfg: Config, job: Job, out: str = OUT) -> Path:
    return cfg.paths.runs / out / "replay" / job.name / job.dataset


def _run_jobs(cfg: Config, jobs: list[Job], deadline: float | None, out: str = OUT,
              make: Callable[..., Replay] | None = None) -> bool:
    device = default_device()
    for job in jobs:
        frame = dataset_frame(cfg, job.dataset, list(job.categories or ()) or _categories(cfg, job.dataset))
        stage_prepared(cfg, [job.dataset])
        adapter = _saved(job.settings, job.method, device, read_only=not job.live)
        store = (ImageStore if job.live else _MasksOnly)(frame, cfg.paths.prepared_local)
        if not run_job(job, adapter, store, _folder(cfg, job, out), device, deadline, make):
            return False
        if job.live:
            get_logger().info("%s/%s: %d views encoded in this session", job.name, job.dataset, adapter.encoded)
        _free()
    return True


# --------------------------------------------------------------------------- GPU measurements


def measure_development_latency(cfg: Config, deadline: float | None) -> bool:
    """Full view, Top-4 and every window on MVTec AD and VisA, all timed in one session."""
    root = cfg.paths.runs / OUT
    for dataset in DEVELOPMENT:
        path = root / f"latency_{dataset}.csv"
        if path.exists():
            continue
        if deadline is not None and time.time() + LATENCY_MINUTES * 60 > deadline:
            return False
        stage_prepared(cfg, [dataset])
        store = ImageStore(dataset_frame(cfg, dataset), cfg.paths.prepared_local)
        table = _timed(stage_config(cfg, "mechanism"), store, default_device(), METHOD,
                       [("topk", 0), ("topk", BUDGET), ("topk", ZOOM.grid ** 2)])
        _free()
        root.mkdir(parents=True, exist_ok=True)
        summarize_latency(table).assign(dataset=dataset, gpu=gpu_kind()).to_csv(path, index=False)
    return True


def extra_size(cfg: Config, locked: int, deadline: float | None) -> dict | None:
    """Largest input size above ``locked`` and below the next candidate that is as fast as Top-4 on the pilot images.

    The locked size stays the one of H14. None when too little time is left.
    """
    root = cfg.paths.runs / OUT
    path = root / "extra_size.json"
    if path.exists():
        return load_json(path)
    if deadline is not None and time.time() + SWEEP_MINUTES * 60 > deadline:
        return None
    following = min((size for size in HIRES_SIZES if size > locked), default=locked + 98)
    sizes = tuple(range(locked + 14, following, 14))
    table, chosen, stopped = matched_size(cfg, sizes)
    root.mkdir(parents=True, exist_ok=True)
    table.to_csv(root / "extra_size_latency.csv", index=False)
    result = {"locked": locked, "candidates": sizes, "chosen": chosen, "stopped": stopped, "gpu": gpu_kind(),
              "p50_s": {str(size): float(p50) for size, p50 in table.groupby("size")["seconds"].median().items()}}
    save_json(result, path)
    return result


def _extra_runs(size: int) -> dict[str, str]:
    return dict.fromkeys((*DEVELOPMENT, VALIDATION), f"{OUT}/hires_{size}")


def evaluate_extra_size(cfg: Config, size: int, deadline: float | None) -> bool:
    """Encode the full view at ``size`` px on the test sets of the paper."""
    device = default_device()
    run = replace(stage_config(cfg, "mechanism", size=size), run_name=f"{OUT}/hires_{size}")
    adapter = _saved(run, HIRES, device)
    try:
        return all(_evaluate(run, HIRES, adapter, dataset, _categories(cfg, dataset), device, deadline)
                   for dataset in (*DEVELOPMENT, VALIDATION))
    finally:
        _record_encodes(run, HIRES, adapter)
        del adapter
        _free()


# --------------------------------------------------------------------------- tables


def compare(regions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Macro sIoU of every configuration and its difference from Top-4 and from the full view.

    Paired bootstrap at the thresholds of the full data, as for the hypotheses of the paper.
    """
    levels, contrasts = [], []
    for fpr, table in regions.groupby("fpr"):
        boot = _Bootstrap(table, EV.min_regions, SAMPLES, SEED)
        for size in ("XS+S", "L"):
            siou = {config: boot.macro(config, size, "siou") for config in boot.by_config}
            if set(RANDOM_SEEDS) <= set(siou):
                siou["random_mean"] = np.mean([siou[config] for config in RANDOM_SEEDS], axis=0)
            levels += [{"fpr": fpr, "size": size, "config": config, "siou": values[0]}
                       for config, values in siou.items()]
            pairs = [("topk", "full")]
            for config in siou:
                if config not in ("topk", "full"):
                    pairs += [("topk", config), (config, "full")]
            if {"topk_wide", "low_wide"} <= set(siou):
                pairs.append(("topk_wide", "low_wide"))
            if {"block", "center"} <= set(siou):
                pairs.append(("block", "center"))
            contrasts += [{**_row(size, f"{a} - {b}", siou[a] - siou[b]), "fpr": fpr} for a, b in pairs]
    return pd.DataFrame(levels), pd.DataFrame(contrasts).rename(columns={"hypothesis": "size"})


def standard_metrics(folder: Path, category: str) -> pd.DataFrame:
    """Standard metrics (%) of every variant; the image score is read from the map."""
    states = load_histograms(folder / f"{category}_hist.npz")[category]
    images = read_table(folder / f"{category}_images.csv")
    probability = load_json(folder / f"{category}.json")["score_space"] == "prob"
    rows = []
    for config, state in states.items():
        of_config = images[images["config"] == config]
        labels, scores = of_config["image_label"].to_numpy(), of_config["image_score"].to_numpy()
        values = {"image_auroc": image_auroc(labels, scores), "image_ap": image_ap(labels, scores),
                  "pixel_auroc": pixel_auroc(state), "pixel_ap": pixel_ap(state),
                  "aupro_exact": aupro(state, EV.aupro_fpr_limit),
                  "aupro_official": aupro_threshold_sweep(state, probability=probability)}
        rows.append({"category": category, "config": config, **{key: 100 * value for key, value in values.items()}})
    return pd.DataFrame(rows)


def build(cfg: Config, jobs: list[Job], out: str = OUT) -> dict[str, pd.DataFrame]:
    """Tables of the finished ``jobs`` in ``runs/<out>/``; the full view at other sizes joins its detector."""
    root = cfg.paths.runs / out
    parts: dict[str, list[pd.DataFrame]] = {"levels": [], "contrasts": [], "standard": []}
    for detector, dataset in dict.fromkeys((job.detector, job.dataset) for job in jobs):
        folders = [_folder(cfg, job, out) for job in jobs if (job.detector, job.dataset) == (detector, dataset)]
        regions = pd.concat([read_table(path) for folder in folders for path in sorted(folder.glob("*_regions.csv"))],
                            ignore_index=True)
        levels, contrasts = compare(regions)
        standard = pd.concat([standard_metrics(folder, path.stem) for folder in folders
                              for path in sorted(folder.glob("*.json"))], ignore_index=True)
        for name, table in (("levels", levels), ("contrasts", contrasts), ("standard", standard)):
            parts[name].append(table.assign(detector=detector, dataset=dataset))
    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in parts.items()}
    tables["standard_macro"] = tables["standard"].groupby(["detector", "dataset", "config"], sort=False).mean(
        numeric_only=True).reset_index()
    for name, table in tables.items():
        table.to_csv(root / f"{name}.csv", index=False)
    return tables


def package(cfg: Config) -> Path:
    """Tables, replayed regions and the VisualAD results that were never downloaded, in one archive."""
    runs = cfg.paths.runs
    root = runs / OUT
    files = [path for pattern in ("*.csv", "*.json", "replay/*/*/*_regions.csv", "replay/*/*/*_images.csv",
                                  "replay/*/*/*.json", "hires_*/eval/*/*/localization.csv")
             for path in sorted(root.glob(pattern))]
    for dataset in (*DEVELOPMENT, VALIDATION):
        folder = RunPaths(runs / OTHER / _stage(dataset)).evaluation(OTHER, dataset)
        files += [path for name in ("hypotheses", "summary", "images", "localization")
                  if (path := folder / f"{name}.csv").exists()]
    target = root / "robustness.zip"
    partial = target.with_suffix(".tmp")
    with ZipFile(partial, "w", ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(runs))
    partial.replace(target)
    return target


def run(cfg: Config, deadline: float | None = None) -> dict[str, pd.DataFrame] | None:
    """Every check in order of importance; None when the deadline stopped it (run again to resume)."""
    locked = load_json(cfg.paths.runs / ROOT / "hires.json")["chosen"]
    jobs = detector_jobs(cfg)
    if locked:
        runs = {dataset: f"{ROOT}/{_stage(dataset)}" for dataset in (*DEVELOPMENT, VALIDATION)}
        jobs += hires_jobs(cfg, locked, runs)
    if not _run_jobs(cfg, jobs, deadline):
        return None
    tables = build(cfg, jobs)
    package(cfg)  # the main results are safe before the GPU measurements
    if locked:
        extra = extra_size(cfg, locked, deadline)
        if extra is None:
            return None
        if size := extra["chosen"]:
            more = hires_jobs(cfg, size, _extra_runs(size))
            if not evaluate_extra_size(cfg, size, deadline) or not _run_jobs(cfg, more, deadline):
                return None
            tables = build(cfg, [*jobs, *more])
    if not measure_development_latency(cfg, deadline):
        return None
    package(cfg)
    return tables
