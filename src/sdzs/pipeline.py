"""Stages run by the notebooks and the command line (``python -m sdzs``).

Each stage reads and writes Google Drive (``cfg.paths``) and can be run again: finished
work is detected and skipped.
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from . import report
from .config import Config
from .data.manifest import discover
from .data.prepare import pack_prepared, prepare_dataset
from .data.staging import (copy_if_changed, dataset_frame, extract_raw, find_archives, load_components, load_manifest,
                           stage_prepared)
from .data.store import ImageStore
from .diagnose import diagnose, metric_sensitivity
from .evaluate import evaluate_dataset, read_table, summarize
from .hypotheses import ALL, FULL, TOPK, hypothesis_tests, localization_summary, pilot_decision
from .latency import latency_ratio, measure_latency, summarize_latency
from .methods import build_adapter
from .methods.base import Adapter, GridAdapter
from .methods.published import GATED, OUR_COLUMNS, PUBLISHED, TOLERANCE
from .methods.saved import SavedAdapter
from .pilot import category_mix, choose_categories
from .simulation import chance_table, localization_table
from .sizes import size_bin_index, size_bin_names
from .utils import RunPaths, default_device, get_logger, gpu_kind, load_json, resolve_workers, save_json

# Time set aside for the latency of one dataset (55 images x 28 encodes); about 14 min at the evaluation rate.
H10_MINUTES = 20


# --------------------------------------------------------------------------- data (CPU)


def _chosen(cfg: Config, datasets: list[str] | None) -> list[str]:
    """``None`` means every dataset of the config; an empty list means none."""
    return list(cfg.data.datasets) if datasets is None else list(datasets)


def available_datasets(cfg: Config, datasets: list[str] | None = None) -> list[str]:
    """Datasets whose archive(s) are on Drive (see :func:`sdzs.data.staging.find_archives`)."""
    return [d for d in _chosen(cfg, datasets) if find_archives(cfg, d)]


def prepare_data(cfg: Config, datasets: list[str] | None = None, force: bool = False) -> dict[str, dict]:
    """Extract, check and prepare each dataset once (protocol section 4).

    Writes ``prepared/<dataset>.tar``, ``manifest_<dataset>.csv``,
    ``components_<dataset>.csv`` and ``stats_<dataset>.json`` to Drive.
    """
    log = get_logger()
    store = cfg.paths.prepared_store
    store.mkdir(parents=True, exist_ok=True)
    root = cfg.paths.prepared_local
    summary = {}
    for dataset in _chosen(cfg, datasets):
        stats_file = store / f"stats_{dataset}.json"
        stats = load_json(stats_file) if stats_file.exists() else {}
        current = stats.get("region_merge") == cfg.evaluation.region_merge  # older stats lack the region rule
        if current and (store / f"{dataset}.tar").exists() and not force:
            log.info("%s: already prepared (force=True to redo)", dataset)
            summary[dataset] = stats
            continue
        stats_file.unlink(missing_ok=True)
        (store / f"{dataset}.tar").unlink(missing_ok=True)
        raw = extract_raw(cfg, dataset)
        records = discover(dataset, raw)
        log.info("%s: %d test images found", dataset, len(records))
        frame, components, stats = prepare_dataset(dataset, records, root, cfg.data.max_side,
                                                   resolve_workers(cfg.data.num_workers), cfg.evaluation.size_edges,
                                                   cfg.evaluation.region_merge)
        for name, table in ((f"manifest_{dataset}.csv", frame), (f"components_{dataset}.csv", components)):
            table.to_csv(root / name, index=False)
            shutil.copyfile(root / name, store / name)
        local_tar = pack_prepared(root, dataset, Path(cfg.paths.local_root) / "archives" / f"{dataset}.tar")
        copy_if_changed(local_tar, store / f"{dataset}.tar")
        local_tar.unlink()
        (root / f".staged_{dataset}").touch()  # the prepared files are already on local disk
        shutil.rmtree(raw, ignore_errors=True)
        save_json(stats, stats_file)  # written last: marks the dataset as prepared
        log.info("%s: %d usable images, %d unusable, %d duplicate groups", dataset, int(frame["usable"].sum()),
                 len(stats["unusable"]), len(stats["duplicate_images"]))
        summary[dataset] = stats
    return summary


def data_statistics(cfg: Config, datasets: list[str] | None = None) -> pd.DataFrame:
    """E0: images and defect regions per size bin and dataset (native resolution), plus Figure 1.

    ``raw_components`` counts the plain 8-connected components before region merging.
    """
    edges = cfg.evaluation.size_edges
    names = size_bin_names(edges)
    rows, areas = [], {}
    for dataset in _chosen(cfg, datasets):
        manifest = load_manifest(cfg, dataset)
        usable = manifest[manifest["usable"].astype(str).str.lower() == "true"]
        regions = load_components(cfg, dataset)
        area = regions["area_frac"].to_numpy(dtype=float)
        stats = load_json(cfg.paths.prepared_store / f"stats_{dataset}.json")
        areas[dataset] = area
        counts = np.bincount(size_bin_index(area, edges), minlength=len(names))
        row = {"dataset": dataset, "categories": usable["category"].nunique(), "images": len(usable),
               "normal": int((usable["image_label"] == 0).sum()), "defect": int((usable["image_label"] == 1).sum()),
               "unusable": len(manifest) - len(usable), "regions": len(area),
               "raw_components": sum(c["raw_components"] for c in stats["categories"].values()),
               "median_area_pct": 100 * float(np.median(area)) if len(area) else np.nan,
               "min_side": int(usable[["height", "width"]].min().min()),
               "max_side": int(usable[["height", "width"]].max().max())}
        for name, count in zip(names, counts, strict=True):
            row[f"n_{name}"] = int(count)
            row[f"share_{name}"] = count / max(len(area), 1)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(cfg.paths.prepared_store / "size_statistics.csv", index=False)
    report.size_distribution_figure(areas, edges, RunPaths.from_config(cfg).figures / "size_distribution")
    return table


# --------------------------------------------------------------------------- methods (GPU)


def make_adapter(cfg: Config, method: str) -> Adapter:
    """Adapter of ``method`` built with the options in ``cfg.methods[method]``.

    The option ``adapter`` names the registered adapter when ``method`` is a variant, e.g.
    ``{"anomalyclip_1036": {"adapter": "anomalyclip", "image_size": 1036}}`` for E3.
    """
    options = dict(cfg.methods.get(method, {}))
    adapter = build_adapter(options.pop("adapter", method), options)
    adapter.code_root, adapter.cache_root = cfg.paths.third_party, cfg.paths.weights_cache
    return adapter


def evaluate(cfg: Config, method: str, datasets: list[str] | None = None, categories: list[str] | None = None,
             deadline: float | None = None) -> dict[str, bool]:
    """E1/E2/E4: evaluate ``method`` with every zoom configuration; True per finished dataset.

    An unfinished dataset (deadline reached) resumes at its first unfinished category
    when the stage is run again.
    """
    log = get_logger()
    datasets = _chosen(cfg, datasets)
    stage_prepared(cfg, datasets)
    device = default_device()
    adapter = make_adapter(cfg, method)
    if cfg.save_encodings and isinstance(adapter, GridAdapter):
        adapter = SavedAdapter(adapter, cfg.paths.encodings)
    adapter.setup(device)
    run = RunPaths.from_config(cfg)
    finished: dict[str, bool] = {}
    for dataset in datasets:
        store = ImageStore(dataset_frame(cfg, dataset, categories), cfg.paths.prepared_local)
        out_dir = run.evaluation(method, dataset)
        finished[dataset] = evaluate_dataset(adapter, store, cfg, out_dir, device, deadline)
        if not finished[dataset]:
            break
        summary = summarize(out_dir, cfg)["summary"].set_index("config")
        log.info("%s on %s:\n%s", method, dataset, summary.filter(regex="auroc|aupro|pixel_ap$|detect_").round(3))
    return finished


def reproduction_check(cfg: Config, method: str, datasets: list[str] | None = None) -> pd.DataFrame:
    """Gate G1: full-view results of ``method`` against its published numbers (in points).

    ``passes`` is set for the gated metrics (``published.GATED``) only: within
    ``published.TOLERANCE`` of the paper.
    """
    reference = PUBLISHED.get(cfg.methods.get(method, {}).get("adapter", method), {})
    run = RunPaths.from_config(cfg)
    rows = []
    for dataset in _chosen(cfg, datasets):
        path = run.evaluation(method, dataset) / "summary.csv"
        if dataset not in reference or not path.exists():
            continue
        ours = pd.read_csv(path).set_index("config").loc[FULL]
        for metric, value in reference[dataset].items():
            score = 100 * float(ours[OUR_COLUMNS[metric]])
            rows.append({"dataset": dataset, "metric": metric, "ours": score, "published": value,
                         "delta": score - value,
                         "passes": abs(score - value) <= TOLERANCE if metric in GATED else None})
    table = pd.DataFrame(rows, columns=["dataset", "metric", "ours", "published", "delta", "passes"])
    table.to_csv(run.root / f"reproduction_{method}.csv", index=False)
    return table


def _saved_tables(cfg: Config, method: str, datasets: list[str] | None, prefix: str,
                  analyse: Callable[[Path, Config], dict[str, pd.DataFrame]]) -> dict[str, pd.DataFrame]:
    """Apply ``analyse`` to each finished evaluation and write ``<prefix>_<method>_<table>.csv``."""
    run = RunPaths.from_config(cfg)
    collected: dict[str, list[pd.DataFrame]] = {}
    for dataset in _chosen(cfg, datasets):
        out_dir = run.evaluation(method, dataset)
        if not (out_dir / "meta.json").exists():
            get_logger().warning("%s on %s: no finished evaluation in %s", method, dataset, run.root)
            continue
        for name, table in analyse(out_dir, cfg).items():
            collected.setdefault(name, []).append(table.assign(dataset=dataset))
    tables = {name: pd.concat(parts, ignore_index=True) for name, parts in collected.items()}
    for name, table in tables.items():
        table.to_csv(run.root / f"{prefix}_{method}_{name}.csv", index=False)
    return tables


def size_diagnosis(cfg: Config, method: str, datasets: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Exploratory tables on the size effect (:mod:`sdzs.diagnose`), from saved results; CPU only."""
    return _saved_tables(cfg, method, datasets, "diagnosis", diagnose)


def metric_analysis(cfg: Config, method: str, datasets: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Size effect against hit rule, FPR and area (protocol section 13), from saved results; CPU only."""
    tables = _saved_tables(cfg, method, datasets, "sensitivity", metric_sensitivity)
    if tables:
        report.area_figure(tables["area"], RunPaths.from_config(cfg).figures / f"area_{method}")
    return tables


def validate_metrics(cfg: Config) -> dict[str, pd.DataFrame]:
    """Synthetic validation of the localization and chance-adjusted metrics; CPU only."""
    run = RunPaths.from_config(cfg)
    tables = {"localization": localization_table(), "chance": chance_table(seed=cfg.seed)}
    for name, table in tables.items():
        table.to_csv(run.root / f"simulation_{name}.csv", index=False)
    report.simulation_figure(tables["localization"], run.figures / "simulation")
    return tables


def pilot_categories(cfg: Config, datasets: list[str]) -> dict[str, dict[str, str]]:
    """Categories of the zoom pilot per dataset, from the prepared masks only."""
    chosen = {}
    for dataset in datasets:
        mix = category_mix(load_components(cfg, dataset), dataset_frame(cfg, dataset), cfg.evaluation.size_edges[1])
        chosen[dataset] = choose_categories(mix)
    save_json(chosen, RunPaths.from_config(cfg).root / "pilot_categories.json")
    return chosen


def localization_results(cfg: Config, method: str, datasets: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Localization tables and hypothesis tests of finished evaluations (protocol section 13)."""
    names = ("summary_localization", "summary_coverage", "hypotheses")
    tables = _saved_tables(cfg, method, datasets, "section13",
                           lambda out_dir, _: {name: pd.read_csv(out_dir / f"{name}.csv") for name in names})
    if tables:
        report.coverage_figure(tables["summary_coverage"], RunPaths.from_config(cfg).figures / f"coverage_{method}")
    return tables


def holdout_results(cfg: Config, method: str, pilot: dict[str, list[str]]) -> dict[str, pd.DataFrame]:
    """Section 13 tables without the pilot categories: the main zoom conclusions (protocol 13.6).

    ``pilot`` maps each dataset to its pilot categories. Writes ``holdout_<method>_<table>.csv``;
    a dataset without a finished evaluation is skipped.
    """
    run = RunPaths.from_config(cfg)
    ev = cfg.evaluation
    collected: dict[str, list[pd.DataFrame]] = {}
    for dataset, excluded in pilot.items():
        out_dir = run.evaluation(method, dataset)
        if not (out_dir / "meta.json").exists():
            get_logger().warning("%s on %s: no finished evaluation in %s", method, dataset, run.root)
            continue
        regions = read_table(out_dir / "localization.csv")
        regions = regions[~regions["category"].isin(excluded)]
        if regions.empty:
            raise ValueError(f"{method} on {dataset}: no category outside the pilot in {out_dir}")
        get_logger().info("%s on %s: %d categories outside the pilot", method, dataset, regions["category"].nunique())
        tables = {"summary_localization": localization_summary(regions, ev.min_regions),
                  "hypotheses": hypothesis_tests(regions, ev.pixel_fpr, ev.min_regions, ev.bootstrap_samples,
                                                 cfg.seed)}
        for name, table in tables.items():
            collected.setdefault(name, []).append(table.assign(dataset=dataset))
    out = {name: pd.concat(parts, ignore_index=True) for name, parts in collected.items()}
    for name, table in out.items():
        table.to_csv(run.root / f"holdout_{method}_{name}.csv", index=False)
    return out


def pilot_result(cfg: Config, tables: dict[str, pd.DataFrame], datasets: list[str]) -> dict:
    """Locked decision of the zoom pilot from the tables of :func:`localization_results`."""
    tests = tables["hypotheses"]
    tests = tests[tests["dataset"].isin(datasets)]

    def gain(hypothesis: str) -> float:
        values = tests.loc[tests["hypothesis"] == hypothesis, "delta"]
        return float(values.mean(skipna=False)) if len(values) == len(datasets) else float("nan")

    gain_topk, gain_all = gain("H7"), gain("all windows")
    pooled = tables["summary_localization"]
    pooled = pooled[(pooled["size"] == "XS+S") & np.isclose(pooled["fpr"], cfg.evaluation.pixel_fpr)]
    hits = pooled.set_index(["dataset", "config"])["hit_rate"]
    hit_change = float(np.mean([hits[d, TOPK] - hits[d, FULL] for d in datasets]))
    result = {"gain_points": {TOPK: 100 * gain_topk, ALL: 100 * gain_all}, "hit_rate_change": hit_change,
              "trade_off": gain_topk > 0 > hit_change, "decision": pilot_decision(gain_topk, gain_all)}
    save_json(result, RunPaths.from_config(cfg).root / "pilot_result.json")
    return result


def latency(cfg: Config, method: str, dataset: str, n_images: int = 50, warmup: int = 5) -> pd.DataFrame:
    """E5: latency per budget at batch size 1; files are tagged with the GPU type."""
    stage_prepared(cfg, [dataset])
    store = ImageStore(dataset_frame(cfg, dataset), cfg.paths.prepared_local)
    device = default_device()
    adapter = make_adapter(cfg, method)
    adapter.setup(device)
    table = measure_latency(adapter, store, cfg, device, n_images, warmup)
    out = RunPaths.from_config(cfg).latency
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{method}_{dataset}_{gpu_kind()}"
    table.to_csv(out / f"{stem}.csv", index=False)
    summary = summarize_latency(table)
    summary.to_csv(out / f"{stem}_summary.csv", index=False)
    return summary


def h10_latency(cfg: Config, method: str, datasets: list[str], deadline: float | None = None) -> pd.DataFrame | None:
    """Latency condition of H10 per dataset: median of topk@4 at most 1/3 of all@16 (protocol 13.3).

    Uses the method itself, never saved grids. A dataset already measured on this GPU type is
    read back, so a later call resumes; None when ``deadline`` (epoch seconds) leaves too little
    time for the next dataset. Writes ``latency/h10_<method>_<gpu>.csv`` once all are measured.
    """
    folder = RunPaths.from_config(cfg).latency
    rows = []
    for dataset in datasets:
        measured = folder / f"{method}_{dataset}_{gpu_kind()}_summary.csv"
        if measured.exists():
            summary = pd.read_csv(measured)
        elif deadline is not None and time.time() + H10_MINUTES * 60 > deadline:
            get_logger().warning("Not enough time left to measure latency on %s: run again to resume", dataset)
            return None
        else:
            summary = latency(cfg, method, dataset)
        p50 = summary.set_index("config")["p50"]
        ratio = latency_ratio(summary, TOPK, ALL)
        rows.append({"dataset": dataset, "gpu": gpu_kind(), f"{TOPK}_p50_s": p50[TOPK], f"{ALL}_p50_s": p50[ALL],
                     "ratio": ratio, "holds": ratio <= 1 / 3})
    out = pd.DataFrame(rows)
    out.to_csv(folder / f"h10_{method}_{gpu_kind()}.csv", index=False)
    return out


def build_report(cfg: Config) -> dict[str, pd.DataFrame]:
    """Headline table and figures over every method and dataset evaluated in the run."""
    return report.write_report(RunPaths.from_config(cfg), cfg.evaluation.size_edges)
