"""Localization tables and the tests of hypotheses H5 to H10 (protocol section 13) and H11 to H14 (section 14).

Main estimate of a size group: mean over its regions inside each category, then mean over
the categories with at least ``min_regions`` such regions. Intervals come from a paired
bootstrap over defective images within each category, at the thresholds of the full data.
"""

from __future__ import annotations

import warnings
from collections.abc import Collection

import numpy as np
import pandas as pd

GROUPS = {"XS": (0,), "S": (1,), "M": (2,), "L": (3,), "XS+S": (0, 1), "M+L": (2, 3)}
FULL, TOPK, ALL = "full@0", "topk@4", "all@16"
REFINE = "refine@4"
BASELINES = ("random@4", "grid@4")
COVERAGE_LEVELS = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
MIN_GAIN = 0.01  # smallest gain of ``all`` for which a recovered share is reported


def refinement_references(configs: Collection[str]) -> list[str]:
    """Matched controls for refine@4, including dense fusion with each post-processing rule."""
    candidates = [FULL, TOPK, "sharp@0", "sharp@4"]
    for name in configs:
        if name.startswith("all@"):
            budget = name.split("@")[1]
            candidates.extend([name, f"sharp@{budget}", f"refine@{budget}"])
    return [name for name in dict.fromkeys(candidates) if name in configs and name != REFINE]


def _in_group(table: pd.DataFrame, group: str) -> pd.DataFrame:
    return table[table["stratum"].isin(GROUPS[group])]


def _macro(regions: pd.DataFrame, column: str, min_regions: int) -> tuple[float, int]:
    by_category = regions.groupby("category")[column]
    means = by_category.mean()[by_category.size() >= min_regions]
    return float(means.mean()), len(means)


def localization_summary(table: pd.DataFrame, min_regions: int) -> pd.DataFrame:
    """Coverage, sIoU and over-segmentation per configuration, FPR and size group.

    ``siou`` is the main (macro) estimate; every other column pools the regions.
    """
    rows = []
    for (config, fpr), of_config in table.groupby(["config", "fpr"], sort=False):
        for group in GROUPS:
            regions = _in_group(of_config, group)
            hit = regions[regions["coverage"] > 0]
            siou, categories = _macro(regions, "siou", min_regions)
            rows.append({
                "config": config, "fpr": fpr, "size": group, "regions": len(regions), "categories": categories,
                "siou": siou, "siou_pooled": regions["siou"].mean(), "grid_siou": regions["grid_siou"].mean(),
                "hit_rate": (regions["coverage"] > 0).mean(), "chance_any": regions["chance_any"].mean(),
                "coverage": regions["coverage"].mean(), "precision_hit": hit["local_precision"].mean(),
                "osr_q25": hit["osr"].quantile(0.25), "osr_median": hit["osr"].median(),
                "osr_q75": hit["osr"].quantile(0.75), "osr_p90": hit["osr"].quantile(0.9),
                "merged_share": (hit["merged_regions"] > 0).mean()})
    return pd.DataFrame(rows)


def coverage_curve(table: pd.DataFrame, names: list[str], fpr: float) -> pd.DataFrame:
    """Share of regions whose coverage reaches each level; level 0 stands for "any pixel"."""
    rows = []
    for (config, stratum), regions in table[np.isclose(table["fpr"], fpr)].groupby(["config", "stratum"], sort=False):
        coverage = regions["coverage"].to_numpy()
        rows.append({"config": config, "size_bin": names[stratum], "level": 0.0, "share": (coverage > 0).mean()})
        rows += [{"config": config, "size_bin": names[stratum], "level": level,
                  "share": (coverage >= level - 1e-9).mean()} for level in COVERAGE_LEVELS]
    return pd.DataFrame(rows)


class _Bootstrap:
    """Paired macro estimates of one dataset; element 0 of every sample is the observed value."""

    def __init__(self, table: pd.DataFrame, min_regions: int, samples: int, seed: int):
        self.min_regions = min_regions
        self.by_config = dict(list(table.groupby("config")))
        images = table.drop_duplicates("image_id")[["image_id", "category"]].sort_values(["category", "image_id"])
        self.position = pd.Series(np.arange(len(images)), index=images["image_id"].to_numpy())
        self.members = images.reset_index(drop=True).groupby("category").indices
        rng = np.random.default_rng(seed)
        self.weights = {category: np.vstack([np.ones(len(idx)), rng.multinomial(
            len(idx), np.full(len(idx), 1 / len(idx)), size=samples)]) for category, idx in self.members.items()}

    def categories(self, config: str, group: str) -> set[str]:
        sizes = _in_group(self.by_config[config], group).groupby("category").size()
        return set(sizes[sizes >= self.min_regions].index)

    def _totals(self, config: str, group: str, column: str) -> tuple[np.ndarray, np.ndarray]:
        regions = _in_group(self.by_config[config], group).dropna(subset=[column])
        rows = self.position.loc[regions["image_id"]].to_numpy()
        total = np.bincount(rows, weights=regions[column].to_numpy(dtype=float), minlength=len(self.position))
        count = np.bincount(rows, minlength=len(self.position))
        return total, count

    def pooled(self, config: str, group: str, column: str) -> np.ndarray:
        """Same paired image draws as macro, weighted by number of regions across all categories."""
        total, count = self._totals(config, group, column)
        numerator = sum(self.weights[c] @ total[idx] for c, idx in self.members.items())
        denominator = sum(self.weights[c] @ count[idx] for c, idx in self.members.items())
        return np.divide(numerator, denominator, out=np.full(len(denominator), np.nan), where=denominator > 0)

    def macro(self, config: str, group: str, column: str, keep: set[str] | None = None) -> np.ndarray:
        """Macro mean of ``column``; regions where it is undefined (NaN) are left out."""
        total, count = self._totals(config, group, column)
        means = []
        for category in sorted(self.categories(config, group) if keep is None else keep):
            weights, idx = self.weights[category], self.members[category]
            denominator = weights @ count[idx]
            means.append(np.divide(weights @ total[idx], denominator, out=np.full(len(weights), np.nan),
                                   where=denominator > 0))
        if not means:
            return np.full(len(next(iter(self.weights.values()))), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a resample may miss a group in every category
            return np.nanmean(np.stack(means), axis=0)


def _row(hypothesis: str, contrast: str, samples: np.ndarray) -> dict:
    row = {"hypothesis": hypothesis, "contrast": contrast, "delta": samples[0]}
    resampled = samples[1:][~np.isnan(samples[1:])]
    if np.isnan(samples[0]) or not len(resampled):
        return {**row, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan}
    low, high = np.percentile(resampled, [2.5, 97.5])
    tail = (1 + min((resampled <= 0).sum(), (resampled >= 0).sum())) / (1 + len(resampled))
    return {**row, "ci_low": low, "ci_high": high, "p": min(1.0, 2 * tail)}


def holm_adjust(p: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values of one family (indexed by hypothesis)."""
    ordered = p.sort_values(kind="stable")
    steps = np.minimum(np.maximum.accumulate(ordered.to_numpy() * np.arange(len(ordered), 0, -1)), 1.0)
    return pd.Series(steps, index=ordered.index)


def _family_p(table: pd.DataFrame, family: tuple[str, ...]) -> pd.Series:
    """p-value of each hypothesis of ``family``: the largest of its rows (a gain over every reference)."""
    rows = table[table["hypothesis"].isin(family)]
    return rows.groupby("hypothesis")["p"].agg(lambda p: p.max(skipna=False)).reindex(list(family))


def _holm(table: pd.DataFrame) -> pd.Series:
    """Holm-adjusted p-values of H5, H7 and H9, once all three were tested.

    H9 needs a gain over both baselines, so its p-value is the larger of the two.
    """
    primary = _family_p(table, ("H5", "H7", "H9"))
    if primary.isna().any():
        return pd.Series(np.nan, index=table.index)
    return table["hypothesis"].map(holm_adjust(primary))


def _touched_by_both(table: pd.DataFrame, first: str, second: str) -> pd.Series:
    """Regions touched under both configurations, at a single operating point."""
    hit = (table["coverage"] > 0) & table["config"].isin([first, second])
    return hit.groupby([table["image_id"], table["component"]]).transform("sum") == 2


def hypothesis_tests(table: pd.DataFrame, fpr: float, min_regions: int, samples: int, seed: int) -> pd.DataFrame:
    """Contrasts of H5 to H10 that the evaluated configurations allow, with 95% intervals.

    ``delta`` of the sIoU contrasts is a fraction (0.03 = 3 points). p-values are two-sided.
    """
    table = table[np.isclose(table["fpr"], fpr)].copy()
    table["siou_vs_grid"] = table["siou"] / table["grid_siou"]
    table["log_osr"] = np.log1p(table["osr"])
    table["log_osr_common"] = table["log_osr"].where(_touched_by_both(table, FULL, TOPK))
    available = set(table["config"])
    references = refinement_references(available) if REFINE in available else []
    if references:
        table["hit"] = (table["coverage"] > 0).astype(float)
        for other in references:
            common = _touched_by_both(table, REFINE, other)
            table[f"log_osr_{other}"] = table["log_osr"].where(common)
            table[f"merged_{other}"] = (table["merged_regions"] > 0).astype(float).where(common)
    boot = _Bootstrap(table, min_regions, samples, seed)

    def siou(config: str, group: str) -> np.ndarray:
        return boot.macro(config, group, "siou")

    both = boot.categories(FULL, "XS") & boot.categories(FULL, "L")
    rows = [_row("H5", "sIoU, full view: XS - L", siou(FULL, "XS") - siou(FULL, "L")),
            _row("H5, same categories", "sIoU, full view: XS - L",
                 boot.macro(FULL, "XS", "siou", both) - boot.macro(FULL, "L", "siou", both)),
            _row("H5, against the grid", "sIoU / grid reference, full view: XS - L",
                 boot.macro(FULL, "XS", "siou_vs_grid") - boot.macro(FULL, "L", "siou_vs_grid")),
            _row("H6", "log(1 + OSR) of touched regions, full view: XS - L",
                 boot.macro(FULL, "XS", "log_osr") - boot.macro(FULL, "L", "log_osr")),
            _row("coverage", "coverage, full view: XS - L",
                 boot.macro(FULL, "XS", "coverage") - boot.macro(FULL, "L", "coverage"))]
    if TOPK in boot.by_config:
        gain = siou(TOPK, "XS+S") - siou(FULL, "XS+S")
        rows.append(_row("H7", f"sIoU of XS+S: {TOPK} - {FULL}", gain))
        rows.append(_row("H8", f"sIoU gain of {TOPK}: XS+S minus M+L",
                         gain - (siou(TOPK, "M+L") - siou(FULL, "M+L"))))
        # The two gains of H8 may average different categories; this row keeps the categories with both groups.
        shared = boot.categories(FULL, "XS+S") & boot.categories(FULL, "M+L")
        rows.append(_row("H8, same categories", f"sIoU gain of {TOPK}: XS+S minus M+L",
                         boot.macro(TOPK, "XS+S", "siou", shared) - boot.macro(FULL, "XS+S", "siou", shared)
                         - boot.macro(TOPK, "M+L", "siou", shared) + boot.macro(FULL, "M+L", "siou", shared)))
        # Explanatory: the gain of each stratum, and the coverage of L, which the zoom could lower.
        rows += [_row("gain by size", f"sIoU of {size}: {TOPK} - {FULL}", siou(TOPK, size) - siou(FULL, size))
                 for size in ("XS", "S", "M", "L")]
        rows.append(_row("gain by size", f"coverage of L: {TOPK} - {FULL}",
                         boot.macro(TOPK, "L", "coverage") - boot.macro(FULL, "L", "coverage")))
        if set(BASELINES) <= set(boot.by_config):
            rows += [_row("H9", f"sIoU of XS+S: {TOPK} - {other}", siou(TOPK, "XS+S") - siou(other, "XS+S"))
                     for other in BASELINES]
        if ALL in boot.by_config:
            dense = siou(ALL, "XS+S") - siou(FULL, "XS+S")
            rows.append(_row("all windows", f"sIoU of XS+S: {ALL} - {FULL}", dense))
            if dense[0] >= MIN_GAIN:
                rows.append({"hypothesis": "H10", "contrast": f"share of the gain of {ALL} recovered by {TOPK}",
                             "delta": gain[0] / dense[0]})
        rows.append(_row("OSR, common regions", f"log(1 + OSR) of XS+S touched by both: {TOPK} - {FULL}",
                         boot.macro(TOPK, "XS+S", "log_osr_common") - boot.macro(FULL, "XS+S", "log_osr_common")))
    # Use L separately so an improvement on M cannot conceal loss of coverage on L.
    for other in references:
        for group in ("XS+S", "M+L", "L"):
            for column, metric in (("siou", "sIoU"), ("hit", "hit rate"), ("coverage", "coverage"),
                                   (f"log_osr_{other}", "log(1 + OSR), common hits"),
                                   (f"merged_{other}", "merged share, common hits")):
                delta = boot.macro(REFINE, group, column) - boot.macro(other, group, column)
                rows.append(_row("exploratory", f"{metric} of {group}: {REFINE} - {other}", delta))
    out = pd.DataFrame(rows)
    return out.assign(p_holm=_holm(out))


LOW, RANDOM, RANDOM_LOW = "topk_low@4", "random@4", "random_low@4"
EXPLORE, DETAIL, QUAD, FULLHR = "explore@4", "detail@4", "quad@4", "fullhr@0"
FINAL_FAMILY = ("H11", "H12", "H13", "H14")


def final_round_tests(table: pd.DataFrame, fpr: float, min_regions: int, samples: int, seed: int,
                      family: tuple[str, ...] = FINAL_FAMILY) -> pd.DataFrame:
    """Contrasts of H11 to H14 (protocol 14.3) that the configurations allow, with Holm over ``family``.

    A hypothesis of the family without its configurations counts as p = 1. ``holds``: Holm
    p-value below 0.05 and every contrast of the hypothesis positive. ``delta`` is a fraction.
    """
    table = table[np.isclose(table["fpr"], fpr)].copy()
    table["hit"] = (table["coverage"] > 0).astype(float)
    boot = _Bootstrap(table, min_regions, samples, seed)
    have = set(boot.by_config)

    def q(config: str, group: str = "XS+S", column: str = "siou") -> np.ndarray:
        return boot.macro(config, group, column)

    def contrast(label: str, first: str, second: str, group: str = "XS+S", column: str = "siou") -> dict:
        name = {"siou": "sIoU", "hit": "hit rate", "coverage": "coverage"}[column]
        return _row(label, f"{name} of {group}: {first} - {second}", q(first, group, column) - q(second, group, column))

    rows = []
    if {TOPK, LOW} <= have:
        detail_value = q(TOPK) - q(LOW)
        rows.append(_row("H11", f"sIoU of XS+S: {TOPK} - {LOW}", detail_value))
        if {RANDOM, RANDOM_LOW} <= have:
            rows.append(_row("H12", f"sIoU of XS+S: ({TOPK} - {LOW}) - ({RANDOM} - {RANDOM_LOW})",
                             detail_value - (q(RANDOM) - q(RANDOM_LOW))))
            rows += [contrast("explanatory", LOW, RANDOM_LOW), contrast("explanatory", RANDOM, RANDOM_LOW)]
        if FULL in have:  # the two parts of the zoom gain on the same sample
            rows += [contrast("explanatory", TOPK, FULL), contrast("explanatory", LOW, FULL)]
        rows += [contrast("D by size", TOPK, LOW, size) for size in ("XS", "S", "M", "L")]
        rows.append(contrast("D by size", TOPK, LOW, "XS+S", "hit"))
    if {DETAIL, TOPK, EXPLORE} <= have:
        rows += [contrast("H13", DETAIL, TOPK), contrast("H13", DETAIL, EXPLORE),
                 contrast("explanatory", EXPLORE, TOPK)]
        for other in (TOPK, EXPLORE):
            rows += [contrast("explanatory", DETAIL, other, "XS+S", "hit"),
                     contrast("explanatory", DETAIL, other, "L", "coverage")]
    if {TOPK, FULLHR} <= have:
        rows += [contrast("H14", TOPK, FULLHR), contrast("explanatory", TOPK, FULLHR, "L", "coverage")]
        if FULL in have:
            rows.append(contrast("explanatory", FULLHR, FULL))
    if {QUAD, TOPK} <= have:
        rows += [contrast("explanatory", QUAD, TOPK), contrast("explanatory", QUAD, TOPK, "XS+S", "hit"),
                 contrast("explanatory", QUAD, TOPK, "L", "coverage")]
        if FULL in have:
            rows.append(contrast("explanatory", QUAD, FULL))
    out = pd.DataFrame(rows, columns=["hypothesis", "contrast", "delta", "ci_low", "ci_high", "p"])
    tested = _family_p(out, family).fillna(1.0)  # not computable: stays in the family with p = 1
    adjusted = holm_adjust(tested)
    out["p_holm"] = out["hypothesis"].map(adjusted)
    positive = out[out["hypothesis"].isin(family)].groupby("hypothesis")["delta"].agg(lambda d: bool((d > 0).all()))
    out["holds"] = out["hypothesis"].map(lambda h: bool(adjusted[h] < 0.05 and positive.get(h, False))
                                         if h in family else np.nan)
    return out


def pilot_decision(gain_topk: float, gain_all: float) -> str:
    """Locked decision of the zoom pilot from the sIoU gains of XS+S, averaged over datasets."""
    if np.isnan(gain_topk) or np.isnan(gain_all):
        return "undefined: a gain could not be computed"
    if gain_topk >= 0.03:
        return "expand the zoom experiments"
    if gain_topk >= 0.01:
        return "test one more method on the same categories before deciding"
    if gain_all >= 0.03:
        return "study the limits of the window selection"
    if gain_all < 0.01:
        return "reduce the zoom budget; the paper rests on C1 and C2"
    return "do not expand; record the reason"
