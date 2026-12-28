"""Run the VisualAD replication specified in protocol section 14."""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import torch

from .config import Config, ZoomConfig
from .data.staging import dataset_frame, stage_prepared
from .data.store import ImageStore
from .evaluate import read_table
from .final_round import (
    DEVELOPMENT, EV, LATENCY_MINUTES, LATENCY_RUNS, SAMPLES, SEED, VALIDATION, _evaluate, _free,
    _record_encodes, _saved, _timed, region_metrics, stage_config, window_changes_from_output,
)
from .fusion_study import categories
from .hypotheses import final_round_tests
from .latency import summarize_latency
from .methods.published import GATED
from .methods.saved import SavedAdapter
from .pipeline import reproduction_check
from .utils import RunPaths, default_device, get_logger, gpu_kind, save_json

METHOD = "visualad"
FAMILY = ("H11", "H12", "H13")


def passes_gate(table: pd.DataFrame) -> bool:
    rows = table[table["metric"].isin(GATED)]
    expected = {(dataset, metric) for dataset in DEVELOPMENT for metric in GATED}
    return (len(rows) == len(expected) and set(zip(rows["dataset"], rows["metric"], strict=True)) == expected
            and rows["passes"].eq(True).all())


def _package(root: Path, files: list[Path]) -> Path:
    target = root / "nb07_visualad_results.zip"
    partial = target.with_suffix(".tmp")
    with ZipFile(partial, "w", ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(root))
    partial.replace(target)
    return target


def _save_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    frame.to_csv(partial, index=False)
    partial.replace(path)


def _settings(cfg: Config, stage: str) -> Config:
    return replace(stage_config(cfg, stage), run_name=f"{cfg.run_name}/{stage}")


def _evaluate_stages(cfg: Config, deadline: float | None) -> tuple[str, list[Path]]:
    device = default_device()
    gate_zoom = ZoomConfig(budgets=[], policies=[], include_all=False)
    gate = replace(cfg, run_name=f"{cfg.run_name}/g1", seed=SEED, evaluation=EV, zoom=gate_zoom)
    adapter = _saved(gate, METHOD, device)
    try:
        return _evaluate_with_gate(cfg, gate, adapter, device, deadline)
    finally:
        _record_encodes(cfg, METHOD, adapter)
        del adapter
        _free()


def _evaluate_with_gate(cfg: Config, gate: Config, adapter: SavedAdapter, device: torch.device,
                        deadline: float | None) -> tuple[str, list[Path]]:
    root = RunPaths.from_config(cfg).root
    for dataset in DEVELOPMENT:
        if not _evaluate(gate, METHOD, adapter, dataset, categories(cfg, dataset), device, deadline):
            return "resume", []
    scores = reproduction_check(gate, METHOD, list(DEVELOPMENT))
    print(scores.to_string(index=False), flush=True)
    passed = bool(passes_gate(scores))
    save_json({"passed": passed, "method": adapter.fingerprint()}, root / "gate.json")
    files = [root / "gate.json", RunPaths.from_config(gate).root / "reproduction_visualad.csv"]
    if not passed:
        return "g1_failed", files

    for dataset in (*DEVELOPMENT, VALIDATION):
        validation = dataset == VALIDATION
        settings = _settings(cfg, "validation" if validation else "mechanism")
        names = None if validation else categories(cfg, dataset, holdout=True)
        out = RunPaths.from_config(settings).evaluation(METHOD, dataset)
        metrics = root / f"metrics_{dataset}.csv"
        tests = root / f"tests_{dataset}.csv"
        changes = root / f"windows_{dataset}.csv"
        if not all(path.exists() for path in (metrics, tests, changes)):
            if not _evaluate(settings, METHOD, adapter, dataset, names, device, deadline):
                return "resume", files
            regions = read_table(out / "localization.csv")
            frames = (region_metrics(regions).merge(read_table(out / "summary.csv"), on="config"),
                      final_round_tests(regions, EV.pixel_fpr, EV.min_regions, SAMPLES, SEED, family=FAMILY),
                      window_changes_from_output(out))
            for path, frame in zip((metrics, tests, changes), frames, strict=True):
                _save_table(frame, path)
        files.extend([metrics, tests, changes])
        if validation:
            files.append(out / "hypotheses.csv")
    return "finished", files


def _latency(cfg: Config, deadline: float | None) -> list[Path]:
    folder = RunPaths.from_config(_settings(cfg, "validation")).latency
    raw = folder / f"{METHOD}_{VALIDATION}_{gpu_kind()}.csv"
    summary = raw.with_stem(raw.stem + "_summary")
    if not raw.exists():
        if deadline is not None and time.time() + LATENCY_MINUTES * 60 > deadline:
            get_logger().info("Run again to measure VisualAD latency on %s", VALIDATION)
            return []
        stage_prepared(cfg, [VALIDATION])
        store = ImageStore(dataset_frame(cfg, VALIDATION), cfg.paths.prepared_local)
        table = _timed(_settings(cfg, "validation"), store, default_device(), METHOD, LATENCY_RUNS)
        _save_table(table, raw)
    _save_table(summarize_latency(read_table(raw)), summary)
    return [raw, summary]


def run(cfg: Config, deadline: float | None = None) -> str:
    """Evaluate VisualAD with the locked NB06 settings and save a separate results archive."""
    root = RunPaths.from_config(cfg).root
    root.mkdir(parents=True, exist_ok=True)
    for dataset in (*DEVELOPMENT, VALIDATION):
        for name in (f"{dataset}.tar", f"manifest_{dataset}.csv"):
            if not (path := cfg.paths.prepared_store / name).is_file():
                raise FileNotFoundError(f"{path} is missing. Prepare {dataset} before running NB07.")
    if dataset_frame(cfg, VALIDATION)["category"].nunique() != 6:
        raise ValueError("MPDD manifest must include all six product categories")
    status, files = _evaluate_stages(cfg, deadline)
    if status == "resume":
        return status
    files.append(root / "encoded.json")
    if status == "g1_failed":
        print(_package(root, files), flush=True)
        return status
    latency = _latency(cfg, deadline)
    if not latency:
        return "resume"
    files.extend(latency)
    prior = cfg.paths.runs / "final" / "report_mpdd_tests.csv"
    if prior.is_file():
        old = pd.read_csv(prior)
        current = pd.read_csv(root / "tests_mpdd.csv")
        comparison = pd.concat([old[old["dataset"] == "mpdd"].assign(detector="AnomalyCLIP"),
                                current.assign(detector="VisualAD", dataset="mpdd")])
        comparison = comparison[comparison["hypothesis"].isin(FAMILY)]
        path = root / "compare_mpdd.csv"
        _save_table(comparison, path)
        files.append(path)
    print(_package(root, files), flush=True)
    return "finished"
