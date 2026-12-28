"""Comparison with published zero-shot results under the usual protocol (protocol section 12, 28/12/2026).

Published tables average every category of a dataset and report image AUROC and AP, pixel
AUROC and AP, and AUPRO. The saved evaluations already cover that, except VisualAD with Top-4
on the six pilot categories: :func:`complete_visualad` encodes only those (GPU). The tables
are descriptive. They add no hypothesis and choose no setting.

* ``comparison``: published methods, then each detector alone and with Top-4.
* ``gains``: Top-4 minus the full view, with the image score read from the map on both sides.
* ``reproduction``: our full view against the detector's own paper.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from .config import Config, EvalConfig, ZoomConfig
from .evaluate import category_metrics, load_histograms, read_table
from .final_round import DEVELOPMENT, SEED, _evaluate, _record_encodes, _saved
from .fusion_study import COUNTS, PILOT
from .hypotheses import FULL, TOPK
from .methods.published import LITERATURE
from .metrics import aupro_threshold_sweep
from .paper_figures import export_panels, output_dir, replay_example
from .report import DATASET_NAMES
from .utils import RunPaths, default_device, load_json, save_json

OUT = "standard"
PILOT_RUN = f"{OUT}/visualad_pilot"
PANELS = "architecture_panels"
DIAGRAM_IMAGE = "mpdd/bracket_black/scratches/020"  # the MPDD image of the typical-gain figure
CATEGORIES = {**COUNTS, "mpdd": 6}
CONFIGS = [FULL, TOPK]
METRICS = {"image_auroc": "Image AUROC", "image_ap": "Image AP", "pixel_auroc": "Pixel AUROC", "aupro": "AUPRO",
           "pixel_ap": "Pixel AP"}
SOURCES = (  # detector, method, dataset, runs that together hold every category once
    ("AnomalyCLIP", "anomalyclip", "mvtec", ("zoom27",)),
    ("AnomalyCLIP", "anomalyclip", "visa", ("zoom27",)),
    ("AnomalyCLIP", "anomalyclip", "mpdd", ("final/validation",)),
    ("VisualAD", "visualad", "mvtec", ("visualad/mechanism", PILOT_RUN)),
    ("VisualAD", "visualad", "visa", ("visualad/mechanism", PILOT_RUN)),
    ("VisualAD", "visualad", "mpdd", ("visualad/validation",)),
)


def complete_visualad(cfg: Config, deadline: float | None = None) -> bool:
    """Evaluate VisualAD with Top-4 on the pilot categories; False when the deadline stopped it."""
    settings = replace(cfg, run_name=PILOT_RUN, seed=SEED, evaluation=EvalConfig(),
                       zoom=ZoomConfig(budgets=[4], policies=["topk"], include_all=False))
    device = default_device()
    adapter = _saved(settings, "visualad", device)
    try:
        return all(_evaluate(settings, "visualad", adapter, dataset, PILOT[dataset], device, deadline)
                   for dataset in DEVELOPMENT)
    finally:
        _record_encodes(settings, "visualad", adapter)


def evaluation_folders(cfg: Config, *, pending: str | None = None) -> dict[tuple[str, str], list[Path]]:
    """Folders of every detector and dataset, without those of the ``pending`` run; an error lists the missing ones."""
    folders = {(detector, dataset): [RunPaths(cfg.paths.runs / run).evaluation(method, dataset) for run in runs
                                    if run != pending]
               for detector, method, dataset, runs in SOURCES}
    missing = [str(folder) for group in folders.values() for folder in group if not (folder / "meta.json").exists()]
    if missing:
        raise FileNotFoundError("No finished evaluation in:\n" + "\n".join(missing))
    return folders


def dataset_metrics(folders: list[Path], n_categories: int) -> pd.DataFrame:
    """Standard metrics (%) per category and configuration, over evaluations with disjoint categories."""
    images, states, spaces = [], {}, set()
    for folder in folders:
        saved = load_histograms(folder / "histograms.npz")
        if repeated := sorted(states.keys() & saved.keys()):
            raise ValueError(f"{folder}: categories evaluated twice: {repeated}")
        states.update({category: {config: by_config[config] for config in CONFIGS}
                       for category, by_config in saved.items()})
        images.append(read_table(folder / "images.csv"))
        spaces.add(load_json(folder / "meta.json")["score_space"])
    if len(states) != n_categories or len(spaces) != 1:
        raise ValueError(f"Expected {n_categories} categories in one score space, got {sorted(states)} in {spaces}")
    table, _ = category_metrics(pd.concat(images, ignore_index=True), states, CONFIGS, Config())
    probability = spaces == {"prob"}
    table["aupro_exact"] = table["aupro"]
    table["aupro"] = [aupro_threshold_sweep(states[row.category][row.config], probability=probability)
                      for row in table.itertuples()]
    keep = [*METRICS, "native_image_auroc", "native_image_ap", "aupro_exact"]
    return pd.concat([table[["category", "config"]], 100 * table[keep]], axis=1)


def gains_table(per_category: pd.DataFrame) -> pd.DataFrame:
    """Macro average of both configurations and the number of categories where Top-4 is higher."""
    rows = []
    for (detector, dataset), group in per_category.groupby(["detector", "dataset"], sort=False):
        full, topk = (group[group["config"] == config].set_index("category") for config in CONFIGS)
        for metric in [*METRICS, "aupro_exact"]:
            change = topk[metric] - full[metric]
            rows.append({"detector": detector, "dataset": dataset, "metric": metric, "full": full[metric].mean(),
                         "topk": topk[metric].mean(), "change": change.mean(), "higher": int((change > 0).sum()),
                         "categories": len(change)})
    return pd.DataFrame(rows)


def comparison_table(per_category: pd.DataFrame) -> pd.DataFrame:
    """Published rows, then ours. The detector alone keeps its own image score; Top-4 reads it from the fused map."""
    rows = [{"method": method, "origin": "published", "dataset": dataset, **values[dataset]}
            for method, values in LITERATURE.items() for dataset in CATEGORIES if dataset in values]
    means = per_category.groupby(["detector", "dataset", "config"], sort=False).mean(numeric_only=True)
    for (detector, dataset, config), mean in means.iterrows():
        values = mean[list(METRICS)].to_dict()
        if config == FULL:
            values.update(image_auroc=mean["native_image_auroc"], image_ap=mean["native_image_ap"])
        rows.append({"method": f"{detector} + Top-4" if config == TOPK else detector, "origin": "ours",
                     "dataset": dataset, **values})
    return pd.DataFrame(rows, columns=["method", "origin", "dataset", *METRICS])


def reproduction_table(comparison: pd.DataFrame) -> pd.DataFrame:
    """Our full view minus the value in the detector's own paper, for every metric it reports."""
    long = comparison.melt(["method", "origin", "dataset"], list(METRICS), "metric")
    wide = long.pivot(index=["method", "dataset", "metric"], columns="origin", values="value").dropna()
    return wide.assign(delta=wide["ours"] - wide["published"]).reset_index()


def markdown(comparison: pd.DataFrame) -> str:
    """One table per dataset; a dash marks a metric the paper does not report."""
    blocks = []
    for dataset, group in comparison.groupby("dataset", sort=False):
        lines = [f"**{DATASET_NAMES.get(dataset, dataset)}** ({CATEGORIES[dataset]} categories, %)", "",
                 "| Method | " + " | ".join(METRICS.values()) + " |", "|---|" + "---:|" * len(METRICS)]
        for row in group.to_dict("records"):
            name = row["method"] + (" (our run)" if row["origin"] == "ours" and "+" not in row["method"] else "")
            cells = ["–" if pd.isna(row[metric]) else f"{row[metric]:.1f}" for metric in METRICS]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def run(cfg: Config, deadline: float | None = None) -> dict[str, pd.DataFrame] | None:
    """Check the saved inputs, encode what is missing and build the tables; None when it must be run again."""
    evaluation_folders(cfg, pending=PILOT_RUN)  # fails before any GPU work
    if not complete_visualad(cfg, deadline):
        return None
    out = output_dir(cfg, "anomalyclip", "mpdd", "validation")
    example = replay_example(cfg, "anomalyclip", "mpdd", "validation", out, DIAGRAM_IMAGE, "")
    export_panels(example, cfg.paths.runs / OUT / PANELS)
    return build(cfg)


def build(cfg: Config) -> dict[str, pd.DataFrame]:
    """Write every table to ``runs/standard/`` and pack them in ``standard_table.zip`` (CPU)."""
    root = cfg.paths.runs / OUT
    root.mkdir(parents=True, exist_ok=True)
    folders = evaluation_folders(cfg)
    per_category = pd.concat([dataset_metrics(group, CATEGORIES[dataset]).assign(detector=detector, dataset=dataset)
                              for (detector, dataset), group in folders.items()], ignore_index=True)
    comparison = comparison_table(per_category)
    tables = {"comparison": comparison, "gains": gains_table(per_category),
              "reproduction": reproduction_table(comparison), "per_category": per_category}
    files = [root / f"{name}.csv" for name in tables]
    for path, table in zip(files, tables.values(), strict=True):
        table.to_csv(path, index=False)
    files += [root / "comparison.md", root / "sources.json"]
    files[-2].write_text(markdown(comparison), encoding="utf-8")
    save_json({"published": {method: values["source"] for method, values in LITERATURE.items()},
               "ours": {f"{detector}/{dataset}": [str(folder) for folder in group]
                        for (detector, dataset), group in folders.items()}}, files[-1])
    files += sorted((root / PANELS).glob("*.png"))
    with ZipFile(root / "standard_table.zip", "w", ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(root))
    return tables
