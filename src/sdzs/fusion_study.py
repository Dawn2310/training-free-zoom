"""CPU replay of the preregistered fusion study (protocol 13.12)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import Config, EvalConfig, ZoomConfig
from .data.staging import dataset_frame, stage_prepared
from .data.store import ImageStore
from .evaluate import evaluate_dataset, read_table, summarize
from .hypotheses import FULL, TOPK, _Bootstrap, _in_group, _macro, _row
from .methods.saved import SavedAdapter
from .pipeline import make_adapter
from .utils import RunPaths
from .zoom import FUSION_POLICIES

PILOT = {"mvtec": ["screw", "tile", "capsule"], "visa": ["macaroni1", "pcb4", "chewinggum"]}
COUNTS = {"mvtec": 15, "visa": 12}
SOURCE = "pilot_refine_controls"
CONTROLS = [FULL, TOPK, "sharp@0", "sharp@4"]
TRIALS = [f"{policy}@4" for policy in FUSION_POLICIES]
REGION = ["category", "image_id", "component", "stratum", "area_px"]
METRICS = ["siou_small_macro", "hit_small_pooled", "coverage_L_macro", "aupro", "aupro_at_0.05", "pixel_ap"]


def categories(cfg: Config, dataset: str, *, holdout: bool = False) -> list[str]:
    names = set(dataset_frame(cfg, dataset)["category"])
    if len(names) != COUNTS[dataset] or not names.issuperset(PILOT[dataset]):
        raise ValueError(f"Unexpected {dataset} categories: {sorted(names)}")
    return sorted(names.difference(PILOT[dataset]) if holdout else names)


class _MasksOnly(ImageStore):
    def load_uint8(self, i: int) -> torch.Tensor:
        # Only the view dimensions are read by SavedAdapter. No RGB decoding or encoding.
        return torch.zeros(1, dtype=torch.uint8).expand(3, int(self.frame.at[i, "prep_height"]),
                                                      int(self.frame.at[i, "prep_width"]))


def replay(cfg: Config, phase: str, policies: list[str], deadline: float | None) -> bool:
    run = replace(cfg, run_name=f"fusion/{phase}", data=replace(cfg.data, num_workers=0),
                  zoom=ZoomConfig(budgets=[4], policies=policies, include_all=False),
                  evaluation=EvalConfig(sensitivity_fprs=[]), seed=42)
    cpu = torch.device("cpu")
    adapter = SavedAdapter(make_adapter(run, "anomalyclip"), cfg.paths.encodings, read_only=True)
    adapter.setup(cpu)
    for ds, pilot in PILOT.items():
        names = categories(cfg, ds, holdout=True) if phase == "confirm" else pilot
        frame = dataset_frame(cfg, ds, names)
        if set(frame.category) != set(names):
            raise ValueError(f"Missing categories in {ds}")
        out = RunPaths.from_config(run).evaluation("anomalyclip", ds)
        if any(p.stem not in names for p in (out / "parts").glob("*.json")):
            raise ValueError(f"Unexpected categories in {out}")
        stage_prepared(run, [ds])
        store = _MasksOnly(frame, run.paths.prepared_local)
        if not evaluate_dataset(adapter, store, run, out, cpu, deadline, crossed=phase == "diagnose"):
            return False
        summarize(out, run)
    return True


def regions_at_one_percent(out: Path, names: list[str]) -> pd.DataFrame:
    regions = read_table(out / "localization.csv")
    rows = regions[np.isclose(regions.fpr, 0.01) & regions.config.isin(names)].copy()
    if rows.empty or rows[REGION + ["coverage", "siou"]].isna().any().any():
        raise ValueError(f"Incomplete localization data in {out}")
    keys = rows.set_index(REGION + ["config"], verify_integrity=True).index
    if set(rows.config) != set(names) or len(keys) != len(rows.drop_duplicates(REGION)) * len(names):
        raise ValueError(f"Unpaired regions in {out}")
    rows["hit"] = (rows.coverage > 0).astype(float)
    return rows


def contrasts(regions: pd.DataFrame, selected: str = TOPK) -> pd.DataFrame:
    boot = _Bootstrap(regions, min_regions=10, samples=1000, seed=42)
    rows = []
    for aggregation, estimator in [("macro", boot.macro), ("pooled", boot.pooled)]:
        for metric in ["siou", "hit"]:
            full, top, sharp0, sharp4 = [estimator(c, "XS+S", metric) for c in CONTROLS]
            for label, diff in [("topk@4 - sharp@0", top - sharp0),
                                ("interaction", (sharp4 - top) - (sharp0 - full))]:
                summary = _row("exploratory", label, diff)
                rows.append(dict(aggregation=aggregation, metric=metric, **summary))
        if selected != TOPK:
            for group, column in [("XS+S", "siou"), ("XS+S", "hit"), ("L", "coverage")]:
                diff = estimator(selected, group, column) - estimator(TOPK, group, column)
                summary = _row("exploratory", f"{selected} - {TOPK}", diff)
                rows.append(dict(aggregation=aggregation, metric=column, **summary))
    return pd.DataFrame(rows).drop(columns=["hypothesis", "p"])


def metrics(out: Path, regions: pd.DataFrame) -> pd.DataFrame:
    standard = read_table(out / "summary.csv").set_index("config", verify_integrity=True)
    rows = []
    for config, group in regions.groupby("config", sort=False):
        small = _in_group(group, "XS+S")
        large = _in_group(group, "L")
        siou, ns = _macro(small, "siou", 10)
        coverage, nl = _macro(large, "coverage", 10)
        rows.append({"config": config, "siou_small_macro": siou, "hit_small_pooled": small.hit.mean(),
                     "hit_small_macro": _macro(small, "hit", 10)[0], "coverage_L_macro": coverage,
                     "coverage_L_pooled": large.coverage.mean(), "categories_small": ns, "categories_L": nl,
                     "regions_small": len(small), "regions_L": len(large)})
    return pd.DataFrame(rows).join(standard[["aupro", "aupro_at_0.05", "pixel_ap"]], on="config")


def check_replay(source: Path, replayed: Path) -> pd.DataFrame:
    """F0 checks the exact GPU run underlying the printed log, before rounding."""
    def plan(out: Path) -> pd.Series:
        images = read_table(out / "images.csv")
        selected = images[images.config.isin(CONTROLS)]
        return selected.set_index(["category", "image_id", "config"], verify_integrity=True).windows.fillna(
            "").sort_index()

    if not plan(source).equals(plan(replayed)):
        raise ValueError("F0: image IDs or selected windows differ from GPU")
    gpu, cpu = (regions_at_one_percent(p, CONTROLS) for p in (source, replayed))
    keys = REGION + ["config"]
    if not gpu.set_index(keys).index.sort_values().equals(cpu.set_index(keys).index.sort_values()):
        raise ValueError("F0: region keys differ from GPU")
    reference = metrics(source, gpu).set_index("config")[METRICS]
    actual = metrics(replayed, cpu).set_index("config")[METRICS]
    diff = actual - reference
    if not np.isfinite(diff.to_numpy()).all() or (diff.abs() > 0.0005).any().any():
        raise ValueError(f"F0: CPU minus GPU outside tolerance or missing values\n{diff.to_string()}")
    return diff.reset_index()


def decompose(regions: pd.DataFrame) -> pd.DataFrame:
    """F4. Swap the two thresholds on the same L regions, then average the two paths."""
    large = _in_group(regions, "L")
    full, top = (large[large.config == c].set_index(REGION, verify_integrity=True).sort_index()
                 for c in [FULL, TOPK])
    if full.empty or not full.index.equals(top.index):
        raise ValueError("F4 requires paired L regions")
    rows = pd.DataFrame({"C00": full.coverage, "C10": top.other_coverage, "C01": full.other_coverage,
                         "C11": top.coverage, "t0": full.threshold, "t1": top.threshold,
                         "logit_delta": top.mean_logit - full.mean_logit})
    if not np.isfinite(rows.to_numpy()).all():
        raise ValueError("F4: incomplete crossed thresholds")
    rows["map_effect"] = ((rows.C10 - rows.C00) + (rows.C11 - rows.C01)) / 2
    rows["threshold_effect"] = ((rows.C01 - rows.C00) + (rows.C11 - rows.C10)) / 2
    rows["delta"] = rows.C11 - rows.C00
    by_cat = rows.groupby(level="category")
    result = by_cat.mean()
    result["regions"] = by_cat.size()
    eligible = result[result.regions >= 10]
    if not eligible.empty:
        result.loc["macro"] = eligible.mean()
        result.loc["macro", "regions"] = eligible.regions.sum()
    return result.reset_index()


def diagnose(cfg: Config) -> dict[str, pd.DataFrame]:
    tables = {"F0_cpu_minus_gpu": [], "F4_coverage": [], "pilot_ci": []}
    for ds in PILOT:
        source = cfg.paths.runs / SOURCE / "eval" / "anomalyclip" / ds
        out = cfg.paths.runs / "fusion/diagnose/eval/anomalyclip" / ds
        tables["F0_cpu_minus_gpu"].append(check_replay(source, out).assign(dataset=ds))
        tables["pilot_ci"].append(contrasts(regions_at_one_percent(source, CONTROLS)).assign(dataset=ds))
    for ds in PILOT:
        out = cfg.paths.runs / "fusion/diagnose/eval/anomalyclip" / ds
        tables["F4_coverage"].append(decompose(regions_at_one_percent(out, CONTROLS)).assign(dataset=ds))
    return {key: pd.concat(parts, ignore_index=True) for key, parts in tables.items()}


def assess(table: pd.DataFrame, trials: list[str]) -> pd.DataFrame:
    """Never use VisA L to accept or reject a formula, even if it is missing."""
    scores = table.set_index(["dataset", "config"], verify_integrity=True)
    rows = []
    for name in trials:
        row = {"config": name}
        for ds in PILOT:
            delta = scores.loc[(ds, name)] - scores.loc[(ds, TOPK)]
            row[f"{ds}_siou"] = delta.siou_small_macro
            row[f"{ds}_aupro"] = delta.aupro
            row[f"{ds}_L"] = delta.coverage_L_macro
        needed = [value for key, value in row.items() if key not in ("config", "visa_L")]
        if not np.isfinite(needed).all():
            raise ValueError(f"Missing selection metric for {name}")
        row["gain"] = (row["mvtec_siou"] + row["visa_siou"]) / 2
        row["passes"] = (row["gain"] > 0 and row["mvtec_L"] >= -0.02 - 1e-12
                         and min(row["mvtec_aupro"], row["visa_aupro"]) >= -0.005 - 1e-12)
        rows.append(row)
    return pd.DataFrame(rows)


def winner(decisions: pd.DataFrame) -> str:
    passed = decisions[decisions.passes]
    if passed.empty:
        return TOPK
    return str(passed.loc[passed.gain.idxmax(), "config"])


def _publish(root: Path, tables: dict[str, pd.DataFrame]) -> None:
    for name, table in tables.items():
        table.to_csv(root / f"{name}.csv", index=False)


def run_study(cfg: Config, phase: str, deadline: float | None = None) -> dict[str, pd.DataFrame]:
    """One explicit phase per call. An empty dict signals a resumable deadline."""
    if phase not in ("diagnose", "select", "confirm"):
        raise ValueError(f"Unknown phase: {phase}")
    root = cfg.paths.runs / "fusion"
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "locked.json"
    if phase == "diagnose":
        if not replay(cfg, phase, ["topk", "sharp"], deadline):
            return {}
        tables = diagnose(cfg)
        _publish(root, tables)
        return tables

    if phase == "select":
        if lock.exists():
            raise FileExistsError(f"Selection already locked in {lock}. Use confirm.")
        if not (root / "F4_coverage.csv").exists():
            raise RuntimeError("Run diagnose and review F4 before selection")
        diagnose(cfg)  # verify the current files again, even after a resumed notebook
        trials = TRIALS
        policies = ["topk", *FUSION_POLICIES]
    else:
        with lock.open(encoding="utf-8") as handle:
            decision = json.load(handle)
        chosen = decision["selected"]
        if decision["protocol"] != "13.12" or decision["pilot"] != PILOT or decision["trials"] != TRIALS:
            raise ValueError("Invalid fusion lock")
        saved = pd.read_csv(root / "select_deltas.csv")
        if saved.config.tolist() != TRIALS or winner(saved) != chosen:
            raise ValueError("Locked formula differs from pilot selection")
        trials = [] if chosen == TOPK else [chosen]
        policies = ["topk", "sharp", *[name.partition("@")[0] for name in trials]]

    if not replay(cfg, phase, policies, deadline):
        return {}
    names = [*CONTROLS, *trials] if phase == "confirm" else [FULL, TOPK, *trials]
    results, intervals = [], []
    for ds in PILOT:
        out = root / phase / "eval" / "anomalyclip" / ds
        regions = regions_at_one_percent(out, names)
        results.append(metrics(out, regions).assign(dataset=ds))
        if phase == "confirm":
            intervals.append(contrasts(regions, chosen).assign(dataset=ds))
    scores = pd.concat(results, ignore_index=True)
    tables = {f"{phase}_metrics": scores}
    if intervals:
        tables["confirm_ci"] = pd.concat(intervals, ignore_index=True)
    if trials:
        tables[f"{phase}_deltas"] = assess(scores, trials)
    _publish(root, tables)
    if phase == "select":
        decision = {"protocol": "13.12", "selected": winner(tables["select_deltas"]), "pilot": PILOT, "trials": TRIALS}
        with lock.open("x", encoding="utf-8") as handle:
            json.dump(decision, handle, indent=2)
    return tables
