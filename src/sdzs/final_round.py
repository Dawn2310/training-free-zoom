"""Final round of the study (protocol section 14): what the zoom recovers, and its last controls.

One stage per call of :func:`run_stage` (notebook 06). A stage stopped by the deadline
resumes at its first unfinished category when it is run again.

* ``dev`` (CPU): replay of the saved grids of the 21 non-pilot categories of MVTec AD and
  VisA with 3 + 1, 3 + random, the locked ``adaptive@4`` and the uniform sharpening range.
* ``mechanism`` (GPU): the same categories with shrunken crops (the 2 x 2 design),
  quadrants, 3 + 1 and 3 + random; only the new views are encoded.
* ``hires`` (GPU): the input size matched to the latency of ``topk@4``, chosen on the pilot
  categories and locked once, then the full view at that size on the 21 categories.
* ``check`` (CPU): defect regions per size of the validation set, before any detector.
* ``validation`` (GPU): every configuration on the validation set, the full view at the locked
  size, then the latency.
* ``report`` (CPU): H11 to H14 with 10,000 bootstrap draws and the decision rules of 14.5.

:func:`run_all` checks the validation sets first, then runs the remaining steps in order.
It records finished steps in ``done.json`` and applies the BTAD fallback of 14.4 itself.
"""

from __future__ import annotations

import gc
import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import Config, EvalConfig, ZoomConfig
from .data.staging import dataset_frame, stage_prepared
from .data.store import ImageStore
from .evaluate import evaluate_dataset, read_table, summarize
from .fusion_study import PILOT, categories
from .hypotheses import DETAIL, EXPLORE, FULL, FULLHR, QUAD, TOPK, _in_group, _macro, final_round_tests
from .latency import measure_latency, summarize_latency
from .methods.saved import SavedAdapter
from .pipeline import make_adapter, prepare_data
from .sizes import defect_regions, size_bin_index, size_bin_names
from .utils import RunPaths, default_device, get_logger, gpu_kind, load_json, save_json
from .zoom import BLEND_POLICIES

ROOT = "final"
VALIDATION, FALLBACK = "mpdd", "btad"  # protocol 14.4, changed on 16/12/2026
DEVELOPMENT = ("mvtec", "visa")
METHOD, HIRES = "anomalyclip", "anomalyclip_hr"
HIRES_SIZES = (616, 714, 812, 910, 1036, 1134, 1246)  # multiples of the patch size 14
SAMPLES, SEED = 10_000, 42
EV = EvalConfig()  # locked evaluation settings of every analysis below
MIN_CATEGORIES = 3  # with at least min_regions XS+S regions, for conclusions on the validation set
TOLERANCE = 0.0005
ZOOM27 = {"mvtec": {FULL: 0.1503, TOPK: 0.2256}, "visa": {FULL: 0.0749, TOPK: 0.1177}}  # sIoU of XS+S, section 12
POLICIES = {
    "dev": ["topk", "explore", "detail", "sharp", "adaptive", *BLEND_POLICIES],
    "mechanism": ["topk", "random", "grid", "topk_low", "random_low", "quad", "explore", "detail"],
    "validation": ["topk", "random", "grid", "oracle", "topk_low", "random_low", "quad", "explore", "detail", "sharp",
            "adaptive"],
}
RUNS = {"dev": f"{ROOT}/dev", "mechanism": f"{ROOT}/mechanism", "validation": f"{ROOT}/validation"}
LATENCY_RUNS = [("topk", 0), ("topk", 4), ("detail", 4), ("topk", 16)]
STAGES = ("dev", "mechanism", "hires", "check", "validation", "report")
GPU_STAGES = ("mechanism", "hires", "validation")
SWEEP_MINUTES = LATENCY_MINUTES = 30  # time a measurement needs before the deadline
REPORT_MINUTES = 60  # time the report needs before the deadline in run_all
CHECK_MINUTES = 20  # preparation and region counts cannot checkpoint mid-archive


# --------------------------------------------------------------------------- settings


def stage_config(cfg: Config, stage: str, *, size: int | None = None) -> Config:
    """Locked settings of a stage (protocol 14.7); ``size``: the full view alone at that input size."""
    methods = cfg.methods
    if size is not None:
        zoom = ZoomConfig(budgets=[], include_all=False)
        options = {**cfg.methods.get(METHOD, {}), "adapter": METHOD, "image_size": size, "batch_size": 1}
        methods = {**cfg.methods, HIRES: options}
    elif stage == "validation":
        zoom = ZoomConfig(budgets=[1, 2, 4], baseline_budgets=[4], policies=list(POLICIES[stage]), include_all=True)
    else:
        zoom = ZoomConfig(budgets=[4], baseline_budgets=[4], policies=list(POLICIES[stage]), include_all=False)
    return replace(cfg, run_name=RUNS[stage], zoom=zoom, evaluation=EvalConfig(), methods=methods, seed=SEED)


def _run(cfg: Config, stage: str) -> RunPaths:
    return RunPaths(cfg.paths.runs / RUNS[stage])


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _saved(cfg: Config, method: str, device: torch.device, *, read_only: bool = False) -> SavedAdapter:
    adapter = SavedAdapter(make_adapter(cfg, method), cfg.paths.encodings, read_only=read_only)
    adapter.setup(device)
    return adapter


def _record_encodes(run: Config, method: str, adapter: SavedAdapter) -> None:
    """Views encoded in this session, appended to ``encoded.json`` of the stage (protocol 14.8)."""
    path = RunPaths.from_config(run).root / "encoded.json"
    sessions = load_json(path) if path.exists() else []
    sessions.append({"method": method, "encoded": adapter.encoded, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    save_json(sessions, path)
    get_logger().info("%s: %d views encoded in this session", method, adapter.encoded)


def encoded_views(cfg: Config, stage: str) -> pd.DataFrame:
    """New encodes per method over every session of a stage."""
    path = _run(cfg, stage).root / "encoded.json"
    sessions = pd.DataFrame(load_json(path) if path.exists() else [], columns=["method", "encoded", "time"])
    return sessions.groupby("method", as_index=False).agg(encoded=("encoded", "sum"), sessions=("time", "count"))


def _evaluate(cfg: Config, method: str, adapter: SavedAdapter, dataset: str, names: list[str] | None,
              device: torch.device, deadline: float | None) -> bool:
    frame = dataset_frame(cfg, dataset, names)
    if names is not None and set(frame["category"]) != set(names):
        raise ValueError(f"{dataset}: missing categories {sorted(set(names) - set(frame['category']))}")
    stage_prepared(cfg, [dataset])
    out = RunPaths.from_config(cfg).evaluation(method, dataset)
    if not evaluate_dataset(adapter, ImageStore(frame, cfg.paths.prepared_local), cfg, out, device, deadline):
        return False
    summarize(out, cfg)
    return True


# --------------------------------------------------------------------------- stages


def dev(cfg: Config, deadline: float | None) -> bool:
    """CPU replay of the saved grids; RGB images are read for the detail scores, nothing is encoded."""
    run = stage_config(cfg, "dev")
    cpu = torch.device("cpu")
    adapter = _saved(run, METHOD, cpu, read_only=True)
    return all(_evaluate(run, METHOD, adapter, dataset, categories(cfg, dataset, holdout=True), cpu, deadline)
               for dataset in DEVELOPMENT)


def mechanism(cfg: Config, deadline: float | None) -> bool:
    run = stage_config(cfg, "mechanism")
    device = default_device()
    adapter = _saved(run, METHOD, device)
    try:
        return all(_evaluate(run, METHOD, adapter, dataset, categories(cfg, dataset, holdout=True), device, deadline)
                   for dataset in DEVELOPMENT)
    finally:
        _record_encodes(run, METHOD, adapter)  # shrunken crops and quadrants are new views


def _timed(cfg: Config, store: ImageStore, device: torch.device, method: str,
           runs: list[tuple[str, int]]) -> pd.DataFrame:
    """Latency of ``runs`` with a freshly loaded model (the official code rewrites its positional embedding)."""
    adapter = make_adapter(cfg, method)
    try:
        adapter.setup(device)
        return measure_latency(adapter, store, cfg, device, runs=runs).assign(size=adapter.input_size)
    finally:
        del adapter


def sweep_sizes(target: float, time_size: Callable[[int], pd.DataFrame | None],
                sizes: tuple[int, ...] = HIRES_SIZES) -> tuple[int | None, str, list[pd.DataFrame]]:
    """Largest candidate whose median latency stays within ``target`` (protocol 14.2).

    Candidates are timed in increasing order; the sweep stops at the first one slower than
    the target or out of memory (``time_size`` returns None).
    """
    chosen, tables = None, []
    for size in sizes:
        table = time_size(size)
        if table is None:
            return chosen, f"out of memory at {size} px", tables
        tables.append(table)
        if float(table["seconds"].median()) > target:
            return chosen, f"{size} px is slower than topk@4", tables
        chosen = size
    return chosen, "every candidate is within the target", tables


def matched_size(cfg: Config, sizes: tuple[int, ...] = HIRES_SIZES) -> tuple[pd.DataFrame, int | None, str]:
    """Time ``topk@4`` and the full view at ``sizes`` on the pilot images: timings, chosen size, why it stopped."""
    device = default_device()
    if device.type != "cuda":
        raise RuntimeError("The matched-latency size is measured on the GPU (protocol 14.2)")
    frame = pd.concat([dataset_frame(cfg, dataset, names) for dataset, names in PILOT.items()], ignore_index=True)
    stage_prepared(cfg, list(PILOT))
    store = ImageStore(frame, cfg.paths.prepared_local)
    reference = _timed(stage_config(cfg, "mechanism"), store, device, METHOD, [("topk", 4)])
    _free()

    def time_size(size: int) -> pd.DataFrame | None:
        try:
            timing = _timed(stage_config(cfg, "mechanism", size=size), store, device, HIRES, [("topk", 0)])
        except torch.cuda.OutOfMemoryError:
            timing = None
        _free()  # after the handler: the traceback no longer holds the model
        return timing

    chosen, stopped, tables = sweep_sizes(float(reference["seconds"].median()), time_size, sizes)
    return pd.concat([reference, *tables], ignore_index=True), chosen, stopped


def hires_size(cfg: Config, deadline: float | None) -> dict | None:
    """Input size matched to the latency of ``topk@4`` (protocol 14.2), locked in ``runs/final/hires.json``.

    None when the deadline leaves too little time; the stored choice is read back afterwards.
    """
    root = cfg.paths.runs / ROOT
    lock = root / "hires.json"
    if lock.exists():
        return load_json(lock)
    if deadline is not None and time.time() + SWEEP_MINUTES * 60 > deadline:
        get_logger().warning("Not enough time left to choose the input size: run again")
        return None
    table, chosen, stopped = matched_size(cfg)
    root.mkdir(parents=True, exist_ok=True)
    table.to_csv(root / "hires_latency.csv", index=False)
    by_size = table.groupby("size")
    target = float(table.loc[table["config"] == TOPK, "seconds"].median())
    result = {"protocol": "14.2", "gpu": gpu_kind(), "images": int(table["image_id"].nunique()),
              "topk_p50_s": target, "chosen": chosen, "stopped": stopped, "candidates": list(HIRES_SIZES),
              "p50_s": {str(s): float(v) for s, v in by_size["seconds"].median().items()},
              "p95_s": {str(s): float(v) for s, v in by_size["seconds"].quantile(0.95).items()},
              "peak_vram_mb": {str(s): float(v) for s, v in by_size["peak_vram_mb"].max().items()}}
    with lock.open("x", encoding="utf-8") as handle:  # chosen once, never again
        json.dump(result, handle, indent=2)
    return result


def hires(cfg: Config, deadline: float | None) -> bool:
    lock = hires_size(cfg, deadline)
    if lock is None:
        return False
    if lock["chosen"] is None:
        get_logger().warning("No input size is as fast as topk@4: H14 is not tested (protocol 14.2)")
        return True
    run = stage_config(cfg, "mechanism", size=lock["chosen"])
    device = default_device()
    adapter = _saved(run, HIRES, device)
    try:
        return all(_evaluate(run, HIRES, adapter, dataset, categories(cfg, dataset, holdout=True), device, deadline)
                   for dataset in DEVELOPMENT)
    finally:
        _record_encodes(run, HIRES, adapter)


def count_regions(store: ImageStore, ev: EvalConfig = EV) -> pd.DataFrame:
    """Defect regions per category and size, counted as the evaluation counts them (prepared size)."""
    frame = store.frame
    names = size_bin_names(ev.size_edges)
    rows = []
    for i in frame.index[frame["image_label"].astype(int) == 1]:
        labels, count = defect_regions(store.eval_mask(int(i)).numpy(), ev.region_merge)
        area = np.bincount(labels.ravel(), minlength=count + 1)[1:] / labels.size
        rows += [(frame.at[i, "category"], names[s]) for s in np.atleast_1d(size_bin_index(area, ev.size_edges))]
    table = pd.DataFrame(rows, columns=["category", "size"])
    counts = pd.crosstab(table["category"], table["size"]).reindex(
        index=sorted(frame["category"].unique()), columns=names, fill_value=0)
    counts["XS+S"] = counts[names[0]] + counts[names[1]]
    counts["eligible"] = counts["XS+S"] >= ev.min_regions
    return counts.rename_axis("category").reset_index()


def _eligibility_path(cfg: Config, dataset: str):
    return cfg.paths.runs / ROOT / f"eligibility_{dataset}.csv"


def supports_conclusions(counts: pd.DataFrame) -> bool:
    """At least ``MIN_CATEGORIES`` categories with enough XS+S regions (protocol 14.4)."""
    return int(counts["eligible"].sum()) >= MIN_CATEGORIES


def eligibility(cfg: Config, dataset: str) -> tuple[pd.DataFrame, bool]:
    """Region counts of ``dataset`` (saved once) and whether it supports conclusions (protocol 14.4).

    Prepares the dataset from its archive on Drive first if NB00 has not.
    """
    path = _eligibility_path(cfg, dataset)
    if path.exists():
        counts = pd.read_csv(path, dtype={"category": str})
    else:
        prepare_data(cfg, [dataset])  # skipped when already prepared
        stage_prepared(cfg, [dataset])
        counts = count_regions(ImageStore(dataset_frame(cfg, dataset), cfg.paths.prepared_local))
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp.csv")
        counts.to_csv(partial, index=False)
        partial.replace(path)
    return counts, supports_conclusions(counts)


def latency_summary(cfg: Config, dataset: str) -> pd.DataFrame | None:
    """Latency of ``dataset`` as ``validation`` measured it, on the protocol's T4 if several GPUs were used."""
    folder = RunPaths.from_config(stage_config(cfg, "validation")).latency
    paths = sorted(folder.glob(f"{METHOD}_{dataset}_*_summary.csv"), key=lambda p: ("_T4_" not in p.name, p.name))
    return pd.read_csv(paths[0]) if paths else None


def validation_latency(cfg: Config, dataset: str, size: int | None, deadline: float | None) -> pd.DataFrame | None:
    """p50, p95 and VRAM of full@0, topk@4, detail@4, all@16 and fullhr@0 on ``dataset`` (batch 1)."""
    run = stage_config(cfg, "validation")
    folder = RunPaths.from_config(run).latency
    path = folder / f"{METHOD}_{dataset}_{gpu_kind()}_summary.csv"
    if path.exists():
        return pd.read_csv(path)
    if deadline is not None and time.time() + LATENCY_MINUTES * 60 > deadline:
        get_logger().warning("Not enough time left to measure latency on %s: run again", dataset)
        return None
    stage_prepared(run, [dataset])
    store = ImageStore(dataset_frame(run, dataset), run.paths.prepared_local)
    device = default_device()
    tables = [_timed(run, store, device, METHOD, LATENCY_RUNS)]
    _free()
    if size:
        hr = _timed(stage_config(cfg, "validation", size=size), store, device, HIRES, [("topk", 0)])
        tables.append(hr.assign(config=FULLHR))
        _free()
    table = pd.concat(tables, ignore_index=True)
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / f"{METHOD}_{dataset}_{gpu_kind()}.csv", index=False)
    summary = summarize_latency(table)
    summary.to_csv(path, index=False)
    return summary


def validate(cfg: Config, deadline: float | None, dataset: str = VALIDATION, *, descriptive: bool = False) -> bool:
    """Validation set: every configuration, then the full view at the locked size, then latency.

    ``descriptive``: run a set that supports too few categories, for per-category results only.
    """
    counts, eligible = eligibility(cfg, dataset)
    if not eligible and not descriptive:
        raise RuntimeError(f"{dataset}: fewer than {MIN_CATEGORIES} categories with enough XS+S regions "
                           f"(protocol 14.4):\n{counts.to_string(index=False)}\nRun {FALLBACK} instead, or set "
                           "descriptive=True for per-category results only.")
    lock = cfg.paths.runs / ROOT / "hires.json"
    if not lock.exists():
        raise RuntimeError("Run the hires stage first: it locks the input size of fullhr@0")
    size = load_json(lock)["chosen"]
    device = default_device()
    runs = [(stage_config(cfg, "validation"), METHOD)]
    if size:
        runs.append((stage_config(cfg, "validation", size=size), HIRES))
    for run, method in runs:
        adapter = _saved(run, method, device)
        try:
            finished = _evaluate(run, method, adapter, dataset, None, device, deadline)
        finally:
            _record_encodes(run, method, adapter)
            del adapter
            _free()
        if not finished:
            return False
    return validation_latency(cfg, dataset, size, deadline) is not None


# --------------------------------------------------------------------------- tables


def stage_regions(cfg: Config, stage: str, dataset: str) -> pd.DataFrame | None:
    """Regions of a stage, with the full view at the locked size (if evaluated) as ``fullhr@0``."""
    run = _run(cfg, stage)
    path = run.evaluation(METHOD, dataset) / "localization.csv"
    if not path.exists():
        return None
    regions = read_table(path)
    high = run.evaluation(HIRES, dataset) / "localization.csv"
    if stage == "dev" or not high.exists():
        return regions
    extra = read_table(high)
    extra = extra[extra["config"] == FULL].assign(config=FULLHR)
    keys = ["image_id", "component", "stratum"]

    def region_keys(table: pd.DataFrame) -> pd.DataFrame:
        at = table[np.isclose(table["fpr"], EV.pixel_fpr)]
        return at[keys].sort_values(keys).reset_index(drop=True)

    if not region_keys(regions[regions["config"] == FULL]).equals(region_keys(extra)):
        raise ValueError(f"{dataset}: the full view at the locked size covers other regions than {path}")
    return pd.concat([regions, extra], ignore_index=True)


def _standard(cfg: Config, stage: str, dataset: str) -> pd.DataFrame:
    """Standard metrics per configuration from the summaries (the full view at the locked size as fullhr@0)."""
    run = _run(cfg, stage)
    columns = ["config", "image_auroc", "pixel_auroc", "aupro", "aupro_at_0.05", "pixel_ap"]
    frames = []
    for method in (METHOD, HIRES):
        path = run.evaluation(method, dataset) / "summary.csv"
        if path.exists():
            table = read_table(path)[columns]
            frames.append(table if method == METHOD else table[table["config"] == FULL].assign(config=FULLHR))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def config_metrics(cfg: Config, stage: str, dataset: str, regions: pd.DataFrame) -> pd.DataFrame:
    """Per configuration: sIoU and hit rate of XS+S, coverage of L (macro), and the standard metrics."""
    return region_metrics(regions).merge(_standard(cfg, stage, dataset), on="config", how="left")


def region_metrics(regions: pd.DataFrame) -> pd.DataFrame:
    """Category-macro localization metrics at the locked false-positive rate."""
    at = regions[np.isclose(regions["fpr"], EV.pixel_fpr)].assign(hit=lambda t: (t["coverage"] > 0).astype(float))
    rows = []
    for config, group in at.groupby("config", sort=False):
        small, large = _in_group(group, "XS+S"), _in_group(group, "L")
        siou, n_small = _macro(small, "siou", EV.min_regions)
        coverage, n_large = _macro(large, "coverage", EV.min_regions)
        rows.append({"config": config, "siou_xs_s": siou, "hit_xs_s": _macro(small, "hit", EV.min_regions)[0],
                     "coverage_l": coverage, "categories_xs_s": n_small, "categories_l": n_large,
                     "regions_xs_s": len(small), "regions_l": len(large)})
    return pd.DataFrame(rows)


def window_changes(cfg: Config, stage: str, dataset: str) -> pd.DataFrame:
    """How often explore@4 and detail@4 take another window than topk@4, and the XS+S regions that moves."""
    out = _run(cfg, stage).evaluation(METHOD, dataset)
    return window_changes_from_output(out)


def window_changes_from_output(out: Path) -> pd.DataFrame:
    """Compare the crop choices and defect coverage of the fourth-window policies."""
    images = read_table(out / "images.csv")
    windows = images.pivot(index="image_id", columns="config", values="windows")
    components = read_table(out / "components.csv")
    keys = ["image_id", "component"]
    covered = components.pivot_table(index=keys, columns="config", values="covered_frac")
    small = components[(components["config"] == FULL) & (components["stratum"] < 2)].set_index(keys).index
    regions = read_table(out / "localization.csv")
    at = regions[np.isclose(regions["fpr"], EV.pixel_fpr)]
    touched = at.pivot_table(index=keys, columns="config", values="coverage") > 0
    rows = []
    for config in (EXPLORE, DETAIL):
        if config not in windows:
            continue
        moved_in = covered.loc[small, config] > covered.loc[small, TOPK]
        moved_out = covered.loc[small, config] < covered.loc[small, TOPK]
        new = touched.loc[small, config] & ~touched.loc[small, TOPK]
        lost = touched.loc[small, TOPK] & ~touched.loc[small, config]
        rows.append({"config": config, "images": len(windows),
                     "changed_share": float((windows[config] != windows[TOPK]).mean()), "regions_xs_s": len(small),
                     "moved_in": int(moved_in.sum()), "moved_in_newly_touched": int((moved_in & new).sum()),
                     "moved_out": int(moved_out.sum()), "moved_out_lost": int((moved_out & lost).sum()),
                     "newly_touched": int(new.sum()), "lost": int(lost.sum())})
    return pd.DataFrame(rows)


def replication(cfg: Config) -> pd.DataFrame:
    """full@0 and topk@4 of ``dev`` and ``mechanism`` against zoom27 (protocol 14.8)."""
    rows = []
    for stage in ("dev", "mechanism"):
        for dataset, expected in ZOOM27.items():
            regions = stage_regions(cfg, stage, dataset)
            if regions is None:
                continue
            at = regions[np.isclose(regions["fpr"], EV.pixel_fpr)]
            for config, value in expected.items():
                ours = _macro(_in_group(at[at["config"] == config], "XS+S"), "siou", EV.min_regions)[0]
                rows.append({"stage": stage, "dataset": dataset, "config": config, "siou_xs_s": ours,
                             "zoom27": value, "matches": abs(ours - value) <= TOLERANCE})
    return pd.DataFrame(rows, columns=["stage", "dataset", "config", "siou_xs_s", "zoom27", "matches"])


def blend_table(cfg: Config) -> pd.DataFrame:
    """Uniform sharpening range against the locked adaptive@4, as differences from topk@4 (protocol 14.5)."""
    rows = []
    for dataset in DEVELOPMENT:
        regions = stage_regions(cfg, "dev", dataset)
        if regions is None:
            continue
        metrics = config_metrics(cfg, "dev", dataset, regions).set_index("config")
        for config in ["adaptive@4", "sharp@4", *[f"{name}@4" for name in BLEND_POLICIES]]:
            if config not in metrics.index:
                continue
            delta = metrics.loc[config] - metrics.loc[TOPK]
            rows.append({"dataset": dataset, "config": config, "d_siou_xs_s": delta["siou_xs_s"],
                         "d_aupro": delta["aupro"], "d_coverage_l": delta["coverage_l"],
                         "d_pixel_ap": delta["pixel_ap"]})
    return pd.DataFrame(rows)


def _contrast(tests: pd.DataFrame, contrast: str) -> pd.Series | None:
    rows = tests[tests["contrast"] == contrast]
    return rows.iloc[0] if len(rows) else None


def decide(tests: dict[str, pd.DataFrame], metrics: dict[str, pd.DataFrame], latency: pd.DataFrame | None,
           dataset: str) -> dict:
    """Decision rules of protocol 14.5 for AnomalyCLIP; None marks a condition that cannot be checked yet."""
    if dataset not in tests:
        return {"dataset": dataset, "status": "the validation set is not evaluated yet"}
    main, scores = tests[dataset], metrics[dataset].set_index("config")
    gain = _contrast(main, f"sIoU of XS+S: {DETAIL} - {TOPK}")
    coverage = _contrast(main, f"coverage of L: {DETAIL} - {TOPK}")
    h13 = main.loc[main["hypothesis"] == "H13", "holds"]
    aupro = (scores.loc[DETAIL, "aupro"] - scores.loc[TOPK, "aupro"]
             if {DETAIL, TOPK} <= set(scores.index) and "aupro" in scores else np.nan)
    conditions = {
        "gain_at_least_1_point": None if gain is None else bool(gain["delta"] >= 0.01),
        "h13_holds": bool(h13.iloc[0]) if len(h13) else None,
        "aupro_loss_at_most_0.5": None if np.isnan(aupro) else bool(aupro >= -0.005),
        # Not checkable without a category of 10 L regions: reported only (protocol 14.5).
        "coverage_l_loss_at_most_2": (True if coverage is None or np.isnan(coverage["delta"])
                                      else bool(coverage["delta"] >= -0.02)),
        "latency_at_most_1.10": None,
        "not_below_zero_on_development": None,
    }
    if latency is not None and {DETAIL, TOPK} <= set(latency["config"]):
        p50 = latency.set_index("config")["p50"]
        conditions["latency_at_most_1.10"] = bool(p50[DETAIL] <= 1.10 * p50[TOPK])
    development = [_contrast(tests[d], f"sIoU of XS+S: {DETAIL} - {TOPK}") for d in DEVELOPMENT if d in tests]
    if len(development) == len(DEVELOPMENT) and all(row is not None for row in development):
        conditions["not_below_zero_on_development"] = all(bool(row["ci_high"] >= 0) for row in development)
    values = list(conditions.values())
    adopt = False if False in values else (None if None in values else True)
    highres = _contrast(main, f"sIoU of XS+S: {TOPK} - {FULLHR}")
    quad = _contrast(main, f"sIoU of XS+S: {QUAD} - {TOPK}")
    return {"dataset": dataset, "conditions_3_plus_1": conditions, "adopt_3_plus_1": adopt,
            "g3_higher_resolution_wins": None if highres is None else bool(highres["ci_high"] < 0),
            "quad_beats_topk": None if quad is None else bool(quad["ci_low"] > 0)}


def _by_category(regions: pd.DataFrame) -> pd.DataFrame:
    """Section 14.4: only descriptive region metrics per category on an ineligible dataset."""
    selected = regions[np.isclose(regions["fpr"], EV.pixel_fpr)].copy()
    selected["hit"] = selected["coverage"].gt(0).astype(float)
    by_size = selected.groupby(["category", "config", "stratum"], as_index=False).agg(
        regions=("siou", "size"), siou=("siou", "mean"), hit=("hit", "mean"), coverage=("coverage", "mean"))
    by_size["size"] = by_size.pop("stratum").map(dict(enumerate(size_bin_names(EV.size_edges))))
    return by_size


def report(cfg: Config, dataset: str = VALIDATION) -> dict[str, pd.DataFrame]:
    """Every table of the final round with ``dataset`` as the validation set.

    Written to ``runs/final/report_<dataset>_<table>.csv`` and ``decision_<dataset>.json``, so
    a descriptive MPDD report and a BTAD fallback (protocol 14.4) can both be kept.
    """
    root = cfg.paths.runs / ROOT
    eligible = _eligibility_path(cfg, dataset)
    counts = pd.read_csv(eligible, dtype={"category": str}) if eligible.exists() else None
    descriptive = counts is not None and not supports_conclusions(counts)
    tables: dict[str, list[pd.DataFrame]] = {}
    tests, metrics = {}, {}
    for name, stage in [*[(d, "mechanism") for d in DEVELOPMENT], (dataset, "validation")]:
        regions = stage_regions(cfg, stage, name)
        if regions is None:
            if name == dataset:
                raise RuntimeError(f"Missing localization.csv for {dataset}: finish validation before reporting")
            continue
        if name == dataset and descriptive:
            tables["by_category"] = [_by_category(regions).assign(dataset=name)]
            continue
        get_logger().info("%s: H11-H14 with %d bootstrap draws", name, SAMPLES)
        tests[name] = final_round_tests(regions, EV.pixel_fpr, EV.min_regions, SAMPLES, SEED)
        metrics[name] = config_metrics(cfg, stage, name, regions)
        for key, table in (("tests", tests[name]), ("metrics", metrics[name]),
                           ("window_changes", window_changes(cfg, stage, name))):
            tables.setdefault(key, []).append(table.assign(dataset=name))
    out = {key: pd.concat(parts, ignore_index=True) for key, parts in tables.items()}
    out["replication"] = replication(cfg)
    out["blend"] = blend_table(cfg)
    hypotheses = _run(cfg, "validation").evaluation(METHOD, dataset) / "hypotheses.csv"
    if not descriptive and hypotheses.exists():  # H5 to H10 on the validation set (section 13.3, 1,000 draws)
        out["validation_h5_h10"] = pd.read_csv(hypotheses)
    latency = latency_summary(cfg, dataset)  # measured on the GPU; the report runs on the CPU
    if latency is not None:
        out["validation_latency"] = latency
    if counts is not None:
        out["eligibility"] = counts
    if descriptive:
        decision = {"dataset": dataset, "status": "descriptive_only",
                    "eligible_categories": int(counts["eligible"].sum()),
                    "required_categories": MIN_CATEGORIES, "adopt_3_plus_1": None}
    else:
        decision = decide(tests, metrics, latency, dataset)
    root.mkdir(parents=True, exist_ok=True)
    for name, table in out.items():
        table.to_csv(root / f"report_{dataset}_{name}.csv", index=False)
    (root / f"decision_{dataset}.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    out["decision"] = pd.json_normalize(decision)
    return out


def overview(cfg: Config, stage: str) -> dict[str, pd.DataFrame]:
    """Quick tables after an evaluation stage: replication of zoom27, new encodes, metrics per configuration."""
    out = {"replication": replication(cfg)}
    evaluated = "mechanism" if stage == "hires" else stage
    if evaluated != "dev":
        out["encoded_views"] = encoded_views(cfg, evaluated)
    for dataset in [VALIDATION, FALLBACK] if stage == "validation" else DEVELOPMENT:
        regions = stage_regions(cfg, evaluated, dataset)
        if regions is not None:
            out[f"metrics_{dataset}"] = config_metrics(cfg, evaluated, dataset, regions)
    if stage == "dev":
        out["blend"] = blend_table(cfg)
    return out


def run_stage(cfg: Config, stage: str, deadline: float | None = None, dataset: str = VALIDATION,
              descriptive: bool = False) -> dict[str, pd.DataFrame] | None:
    """Run one stage; None when the deadline stopped it (run it again to resume).

    Raises when ``full@0`` or ``topk@4`` of ``dev`` or ``mechanism`` differs from zoom27 (protocol 14.8).
    """
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {STAGES}")
    if stage == "check":
        tables = {"eligibility": eligibility(cfg, dataset)[0]}
    elif stage == "report":
        tables = report(cfg, dataset)
    else:
        steps = {"dev": dev, "mechanism": mechanism, "hires": hires}
        finished = (validate(cfg, deadline, dataset, descriptive=descriptive) if stage == "validation"
                    else steps[stage](cfg, deadline))
        if not finished:
            return None
        tables = overview(cfg, stage)
        check = tables["replication"]
        if stage in ("dev", "mechanism") and not check["matches"].all():
            raise RuntimeError("full@0 or topk@4 differs from zoom27 by more than 0.0005 (protocol 14.8): stop and "
                               f"find the cause before reading any result\n{check.to_string(index=False)}")
    _mark_done(cfg, stage, dataset)
    return tables


# --------------------------------------------------------------------------- every step in order


def step_key(stage: str, dataset: str = VALIDATION) -> str:
    """Name of a step in ``done.json``; the steps on a validation set carry its name."""
    return f"{stage}_{dataset}" if stage in ("check", "validation", "report") else stage


def done_steps(cfg: Config) -> dict[str, str]:
    """Finished steps and when they finished."""
    path = cfg.paths.runs / ROOT / "done.json"
    return load_json(path) if path.exists() else {}


def _mark_done(cfg: Config, stage: str, dataset: str) -> None:
    done = done_steps(cfg)
    done[step_key(stage, dataset)] = time.strftime("%Y-%m-%d %H:%M:%S")
    path = cfg.paths.runs / ROOT / "done.json"
    partial = path.with_suffix(".tmp.json")
    save_json(done, partial)
    partial.replace(path)


def plan(cfg: Config) -> list[tuple[str, str, bool]]:
    """Steps of the round as ``(stage, dataset, descriptive)``, as far as the region counts decide them.

    Protocol 14.4: MPDD supports conclusions with enough eligible categories; otherwise it is
    run for per-category results only and BTAD follows as the validation set.
    """
    steps = [(stage, VALIDATION, False) for stage in ("dev", "mechanism", "hires")]
    for dataset in (VALIDATION, FALLBACK):
        steps.append(("check", dataset, False))
        path = _eligibility_path(cfg, dataset)
        if not path.exists():
            break
        supported = supports_conclusions(pd.read_csv(path, dtype={"category": str}))
        steps += [("validation", dataset, not supported), ("report", dataset, False)]
        if supported:
            break
    return steps


def _needs(stage: str, dataset: str) -> list[str]:
    if stage == "mechanism":
        return ["dev"]
    if stage == "hires":
        return ["mechanism"]
    if stage == "validation":
        return ["dev", "mechanism", "hires", step_key("check", dataset)]
    if stage == "report":
        return ["dev", "mechanism", step_key("validation", dataset)]
    return []


def _ready_steps(cfg: Config, on_gpu: bool) -> tuple[list, list]:
    """Check the datasets before spending GPU time, then respect the protocol prerequisites."""
    done = done_steps(cfg)
    todo = [step for step in plan(cfg) if step_key(step[0], step[1]) not in done
            or (step[0] == "check" and not _eligibility_path(cfg, step[1]).exists())]
    ready = [step for step in todo if all(need in done for need in _needs(step[0], step[1]))
             and (on_gpu or step[0] not in GPU_STAGES)]
    ready.sort(key=lambda step: 0 if step[0] == "check" else 1 if step[0] in GPU_STAGES else 2)
    return todo, ready


def run_all(cfg: Config, deadline: float | None = None, *, on_gpu: bool | None = None,
            on_step: Callable[[str, dict[str, pd.DataFrame]], None] | None = None
            ) -> tuple[list[tuple[str, dict[str, pd.DataFrame]]], str]:
    """Every step not done yet, until the round is finished or the session cannot go on.

    Returns the tables of each step finished in this session and why it stopped: ``finished``,
    ``deadline`` (run again to resume) or ``gpu`` (the steps left need the GPU).
    """
    on_gpu = torch.cuda.is_available() if on_gpu is None else on_gpu
    finished = []
    while True:
        todo, ready = _ready_steps(cfg, on_gpu)
        if not todo:
            return finished, "finished"
        if not ready:
            return finished, "gpu"
        stage, dataset, descriptive = ready[0]
        minutes = {"report": REPORT_MINUTES, "check": CHECK_MINUTES}.get(stage, 0)
        if deadline is not None and time.time() + minutes * 60 > deadline:
            return finished, "deadline"
        get_logger().info("Step %s (descriptive=%s)", step_key(stage, dataset), descriptive)
        tables = run_stage(cfg, stage, deadline, dataset, descriptive)
        if tables is None:
            return finished, "deadline"
        key = step_key(stage, dataset)
        finished.append((key, tables))
        if on_step is not None:
            on_step(key, tables)
