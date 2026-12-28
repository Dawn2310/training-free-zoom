"""Tables and figures across the methods and datasets of one run.

Figures use matplotlib's object API (no global pyplot state) and are saved as PNG and
PDF. Colours follow a fixed, colour-blind-checked categorical order; a dataset, method
or policy always keeps the same colour, whatever else is plotted.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .sizes import DEFAULT_NAMES, size_bin_names
from .utils import RunPaths

INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")

DATASET_NAMES = {"mvtec": "MVTec AD", "visa": "VisA", "btad": "BTAD", "mpdd": "MPDD", "mvtec_ad2": "MVTec AD 2"}
METHOD_NAMES = {"winclip": "WinCLIP", "aprilgan": "APRIL-GAN", "anomalyclip": "AnomalyCLIP", "adaclip": "AdaCLIP",
                "musc": "MuSc", "aaclip": "AA-CLIP", "bayespfl": "Bayes-PFL", "addinov3": "AD-DINOv3"}
POLICIES = ("topk", "random", "grid", "oracle", "refine", "sharp")
HEADLINE_METRICS = ("image_auroc", "pixel_auroc", "aupro", "pixel_ap")


def _colour(key: str, order: tuple[str, ...] | list[str]) -> str:
    """Colour of an entity by its fixed position in ``order`` (unknown keys go after it)."""
    position = list(order).index(key) if key in order else len(order)
    return SERIES[position % len(SERIES)]


def _ordered(values, known: dict[str, str]) -> list[str]:
    """Keys of ``known`` present in ``values``, in their fixed order, then any others alphabetically."""
    present = set(values)
    return [k for k in known if k in present] + sorted(present - set(known))


def _style(ax: Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.75)
    ax.tick_params(colors=INK_2, labelcolor=INK_2, labelsize=7, length=3, width=0.75)
    ax.grid(axis="y", color=GRID, linewidth=0.75, linestyle="-")
    ax.set_axisbelow(True)
    ax.set_facecolor(SURFACE)


def _line(ax: Axes, x, y, colour: str, label: str | None = None) -> None:
    ax.plot(x, y, color=colour, linewidth=1.5, solid_capstyle="round", solid_joinstyle="round", marker="o",
            markersize=6, markerfacecolor=colour, markeredgecolor=SURFACE, markeredgewidth=1.5, label=label)


def _legend(fig: Figure, handles, labels, columns: int) -> None:
    fig.legend(handles, labels, loc="outside upper center", ncols=columns, frameon=False, fontsize=7,
               labelcolor=INK_2, handlelength=1.8)


def _save(fig: Figure, path: Path) -> Figure:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=300, facecolor=SURFACE)
    fig.savefig(path.with_suffix(".pdf"), facecolor=SURFACE)
    return fig


# --------------------------------------------------------------------------- tables


def collect(run: RunPaths, table: str = "summary") -> pd.DataFrame:
    """One summary table (``summary``, ``summary_strata``, ``bootstrap``...) over every method and dataset."""
    frames = []
    for path in sorted((run.root / "eval").glob(f"*/*/{table}.csv")):
        frame = pd.read_csv(path, dtype={"category": str, "config": str, "size_bin": str})
        frames.append(frame.assign(method=path.parent.parent.name, dataset=path.parent.name))
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out[["method", "dataset", *[c for c in out.columns if c not in ("method", "dataset")]]]


def headline(summary: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Full view, top-k budgets and all windows per method and dataset (RQ1 and RQ3).

    ``gain_vs_all``: share of the all-window gain in small-defect detection that a
    configuration recovers (H3 asks for >= 0.5 at K <= 4).
    """
    small = f"detect_{names[0]}+{names[1]}"
    policy = summary["config"].str.split("@").str[0]
    table = summary[policy.isin(["full", "topk", "refine", "sharp", "all"])].copy()
    columns = [c for c in (*HEADLINE_METRICS, *[f"detect_{n}" for n in names], small) if c in table.columns]
    table = table[["method", "dataset", "config", *columns]].reset_index(drop=True)
    if small in table.columns:
        key = ["method", "dataset"]
        rows = pd.MultiIndex.from_frame(table[key])
        base = table[table["config"] == "full@0"].set_index(key)[small].reindex(rows).to_numpy()
        dense = table[table["config"].str.startswith("all@")].set_index(key)[small].reindex(rows).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            table["gain_vs_all"] = np.where(dense != base, (table[small].to_numpy() - base) / (dense - base), np.nan)
    return table


# --------------------------------------------------------------------------- figures


def size_distribution_figure(areas: dict[str, np.ndarray], edges: list[float], path: Path) -> Figure:
    """Figure 1 (E0): cumulative share of defect regions by relative area, per dataset."""
    names = size_bin_names(edges)
    fig = Figure(figsize=(3.5, 2.6), layout="constrained")
    ax = fig.subplots()
    order = list(DATASET_NAMES)
    handles = []
    for dataset, area in areas.items():
        if len(area) == 0:
            continue
        pct = np.sort(np.asarray(area, dtype=float)) * 100
        share = np.arange(1, len(pct) + 1) / len(pct) * 100
        (handle,) = ax.step(pct, share, where="post", color=_colour(dataset, order), linewidth=1.5)
        handles.append((handle, f"{DATASET_NAMES.get(dataset, dataset)} ({len(pct):,})"))
    ax.set_xscale("log")
    cuts = [100 * e for e in edges]
    for cut in cuts:
        ax.axvline(cut, color=AXIS, linewidth=0.75, zorder=0)
    lo, hi = ax.get_xlim()
    bounds = [lo, *cuts, hi]
    for name, a, b in zip(names, bounds[:-1], bounds[1:], strict=True):
        ax.text(np.sqrt(a * b), 1.0, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7, color=INK_2)
    ax.set_ylim(0, 100)
    ax.set_xlabel("defect area (% of image, log scale)", fontsize=7, color=INK_2)
    ax.set_ylabel("regions at or below (%)", fontsize=7, color=INK_2)
    _style(ax)
    ax.legend([h for h, _ in handles], [label for _, label in handles], loc="lower right", frameon=False,
              fontsize=6.5, labelcolor=INK_2)
    return _save(fig, path)


def detection_by_size_figure(strata: pd.DataFrame, names: list[str], path: Path, config: str = "full@0") -> Figure:
    """Figure 2 (E2, RQ1): detection rate per size bin at pixel FPR 1%, one panel per dataset."""
    data = strata[(strata["config"] == config) & strata["size_bin"].isin(names)]
    datasets, methods = _ordered(data["dataset"], DATASET_NAMES), _ordered(data["method"], METHOD_NAMES)
    fig = Figure(figsize=(1.6 * len(datasets) + 0.3, 2.3), layout="constrained")
    axes = fig.subplots(1, len(datasets), sharey=True, squeeze=False)[0]
    x = np.arange(len(names))
    for ax, dataset in zip(axes, datasets, strict=True):
        for method in methods:
            rows = data[(data["dataset"] == dataset) & (data["method"] == method)].set_index("size_bin")
            if rows.empty:
                continue
            _line(ax, x, 100 * rows.reindex(names)["detect_rate"].to_numpy(), _colour(method, list(METHOD_NAMES)),
                  METHOD_NAMES.get(method, method))
        ax.set_xticks(x, names)
        ax.set_title(DATASET_NAMES.get(dataset, dataset), fontsize=8, color=INK)
        ax.set_ylim(0, 100)
        _style(ax)
    axes[0].set_ylabel("components detected (%)", fontsize=7, color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    _legend(fig, handles, labels, min(len(labels), 5))
    return _save(fig, path)


def area_figure(curve: pd.DataFrame, path: Path, min_regions: int = 10) -> Figure:
    """Detection rate against the relative defect area under the two hit rules, one panel per dataset."""
    datasets = _ordered(curve["dataset"], DATASET_NAMES)
    fig = Figure(figsize=(2.4 * len(datasets) + 0.3, 2.4), layout="constrained")
    axes = fig.subplots(1, len(datasets), sharey=True, squeeze=False)[0]
    for ax, dataset in zip(axes, datasets, strict=True):
        rows = curve[(curve["dataset"] == dataset) & (curve["n"] >= min_regions)]
        ax.set_xscale("log")
        _line(ax, rows["area_pct"], 100 * rows["detect_any"], SERIES[0], "any pixel")
        _line(ax, rows["area_pct"], 100 * rows["detect_half"], SERIES[1], "at least half of the pixels")
        ax.set_title(DATASET_NAMES.get(dataset, dataset), fontsize=8, color=INK)
        ax.set_xlabel("defect area (% of image)", fontsize=7, color=INK_2)
        ax.set_ylim(0, 100)
        _style(ax)
    axes[0].set_ylabel("regions detected (%)", fontsize=7, color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    _legend(fig, handles, labels, len(labels))
    return _save(fig, path)


def coverage_figure(curve: pd.DataFrame, path: Path, config: str = "full@0") -> Figure:
    """Share of regions covered at least to each level, one line per size stratum and one panel per dataset."""
    curve = curve[curve["config"] == config]
    datasets = _ordered(curve["dataset"], DATASET_NAMES)
    fig = Figure(figsize=(2.4 * len(datasets) + 0.3, 2.4), layout="constrained")
    axes = fig.subplots(1, len(datasets), sharey=True, squeeze=False)[0]
    for ax, dataset in zip(axes, datasets, strict=True):
        for colour, size in zip(SERIES, DEFAULT_NAMES, strict=False):
            rows = curve[(curve["dataset"] == dataset) & (curve["size_bin"] == size)]
            if len(rows):
                _line(ax, 100 * rows["level"], 100 * rows["share"], colour, size)
        ax.set_title(DATASET_NAMES.get(dataset, dataset), fontsize=8, color=INK)
        ax.set_xlabel("required coverage of the region (%)", fontsize=7, color=INK_2)
        ax.set_ylim(0, 100)
        _style(ax)
    axes[0].set_ylabel("regions detected (%)", fontsize=7, color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    _legend(fig, handles, labels, len(labels))
    return _save(fig, path)


def coverage_effects_figure(table: pd.DataFrame, path: Path) -> Figure:
    """Signed F4 decomposition, with the number of L regions entering each estimate."""
    rows = table.reset_index(drop=True)
    fig = Figure(figsize=(6.5, 0.5 * len(rows) + 1.0), layout="constrained")
    ax = fig.subplots()
    keys = ["map_effect", "threshold_effect", "delta"]
    labels = ["Map", "Threshold", "Net change"]
    limit = max(1.0, 100 * rows[keys].abs().max().max())
    for shift, key, label, color in zip([-0.24, 0, 0.24], keys, labels, [SERIES[0], SERIES[1], INK], strict=True):
        bars = ax.barh(rows.index + shift, 100 * rows[key], height=0.19, color=color, label=label)
        ax.bar_label(bars, fmt="%+.2f", fontsize=7, padding=3, color=INK)
    ticks = [f"{DATASET_NAMES[r.dataset]}  /  {r.category}  (n={int(r.regions)})" for r in rows.itertuples()]
    ax.set_yticks(rows.index, ticks)
    ax.invert_yaxis()
    ax.set_xlim(-1.35 * limit, 1.35 * limit)
    ax.axvline(0, lw=0.8, color=INK_2)
    ax.set_xlabel("Change in L coverage at 1% pixel FPR, topk@4 minus full@0 (percentage points)", fontsize=8)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.75)
    for tick, category in zip(ax.get_yticklabels(), rows.category, strict=True):
        if category == "macro":
            tick.set_fontweight("bold")
            tick.set_color(INK)
    _legend(fig, *ax.get_legend_handles_labels(), len(keys))
    return _save(fig, path)


def simulation_figure(table: pd.DataFrame, path: Path) -> Figure:
    """Mean sIoU over the synthetic shapes by size, for the same error in pixels or in proportion."""
    errors = {"dilate 8 px": "dilated by 8 px", "dilate 10%": "dilated by 10% of diameter",
              "patch grid": "marked on the 37 x 37 patch grid"}
    means = table.pivot_table(index="error", columns="size_bin", values="siou")
    sizes = list(dict.fromkeys(table["size_bin"]))
    fig = Figure(figsize=(3.5, 2.6), layout="constrained")
    ax = fig.subplots()
    for colour, (error, label) in zip(SERIES, errors.items(), strict=False):
        _line(ax, np.arange(len(sizes)), means.loc[error, sizes].to_numpy(), colour, label)
    ax.set_xticks(np.arange(len(sizes)), sizes)
    ax.set_ylim(0, 1)
    ax.set_ylabel("mean sIoU", fontsize=7, color=INK_2)
    _style(ax)
    _legend(fig, *ax.get_legend_handles_labels(), 1)
    return _save(fig, path)


def budget_figure(strata: pd.DataFrame, size_bin: str, path: Path) -> Figure:
    """Figure 3 (E4, RQ3): detection rate of one size bin against the zoom budget K.

    One panel per method (rows) and dataset (columns); one line per policy, all starting
    from the full view at K = 0; the all-window reference is the dark point at the right.
    """
    data = strata[strata["size_bin"] == size_bin].copy()
    data["policy"] = data["config"].str.split("@").str[0]
    data["k"] = data["config"].str.split("@").str[1].astype(int)
    budgets = sorted(set(data["k"]))
    position = {k: i for i, k in enumerate(budgets)}
    datasets, methods = _ordered(data["dataset"], DATASET_NAMES), _ordered(data["method"], METHOD_NAMES)
    fig = Figure(figsize=(1.6 * len(datasets) + 0.3, 1.7 * len(methods) + 0.5), layout="constrained")
    axes = fig.subplots(len(methods), len(datasets), sharex=True, sharey=True, squeeze=False)
    for r, method in enumerate(methods):
        for c, dataset in enumerate(datasets):
            ax = axes[r, c]
            cell = data[(data["method"] == method) & (data["dataset"] == dataset)]
            full = cell.loc[cell["policy"] == "full", "detect_rate"]
            for policy in POLICIES:
                rows = cell[cell["policy"] == policy].sort_values("k")
                if rows.empty or full.empty:
                    continue
                ks = rows["k"].tolist()
                rates = rows["detect_rate"].tolist()
                if ks[0] != 0:
                    ks.insert(0, 0)
                    rates.insert(0, full.iloc[0])
                _line(ax, [position[k] for k in ks], 100 * np.array(rates), _colour(policy, POLICIES), policy)
            dense = cell[cell["policy"] == "all"]
            if not dense.empty:
                k = int(dense["k"].iloc[0])
                ax.plot([position[k]], [100 * dense["detect_rate"].iloc[0]], marker="o", markersize=6, color=INK,
                        markeredgecolor=SURFACE, markeredgewidth=1.5, linestyle="none", label="all windows")
            ax.set_xticks(range(len(budgets)), [str(k) for k in budgets])
            ax.set_ylim(0, 100)
            _style(ax)
            if r == 0:
                ax.set_title(DATASET_NAMES.get(dataset, dataset), fontsize=8, color=INK)
            if c == 0:
                ax.set_ylabel(f"{METHOD_NAMES.get(method, method)}\n{size_bin} detected (%)", fontsize=7, color=INK_2)
            if r == len(methods) - 1:
                ax.set_xlabel("zoom budget K", fontsize=7, color=INK_2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    _legend(fig, handles, labels, len(labels))
    return _save(fig, path)


def write_report(run: RunPaths, size_edges: list[float]) -> dict[str, pd.DataFrame]:
    """Headline table and figures 2-3 for every method and dataset evaluated so far."""
    names = size_bin_names(size_edges)
    summary, strata, boot = collect(run, "summary"), collect(run, "summary_strata"), collect(run, "bootstrap")
    if summary.empty:
        raise FileNotFoundError(f"No evaluation summaries under {run.root / 'eval'}")
    table = headline(summary, names)
    run.root.mkdir(parents=True, exist_ok=True)
    summary.to_csv(run.root / "all_summary.csv", index=False)
    strata.to_csv(run.root / "all_strata.csv", index=False)
    boot.to_csv(run.root / "all_bootstrap.csv", index=False)
    table.to_csv(run.root / "headline.csv", index=False)
    detection_by_size_figure(strata, names, run.figures / "detection_by_size")
    budget_figure(strata, f"{names[0]}+{names[1]}", run.figures / "budget_small_defects")
    return {"headline": table, "summary": summary, "strata": strata, "bootstrap": boot}
