"""Localization summary and tests of H5 to H10 on hand-made regions."""

import numpy as np
import pandas as pd
import pytest

from sdzs import pipeline
from sdzs.config import Config
from sdzs.hypotheses import coverage_curve, hypothesis_tests, localization_summary, pilot_decision
from sdzs.utils import RunPaths

SIOU = {  # (config, stratum) -> sIoU of every region; strata 0 = XS, 3 = L
    "full@0": (0.2, 0.6), "topk@4": (0.4, 0.7), "random@4": (0.25, 0.6), "grid@4": (0.3, 0.6), "all@16": (0.5, 0.7)}


def regions(configs=tuple(SIOU), per_group=12):
    """Two categories with ``per_group`` images each; every image has one XS and one L region."""
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, (2, per_group, 2))
    rows = []
    for config in configs:
        for c, category in enumerate(("a", "b")):
            for i in range(per_group):
                for j, stratum in enumerate((0, 3)):
                    siou = SIOU[config][j] + noise[c, i, j]
                    rows.append({"category": category, "image_id": f"{category}/{i}", "component": j + 1,
                                 "stratum": stratum, "config": config, "fpr": 0.01, "coverage": 0.8, "siou": siou,
                                 "osr": 0.8 / siou - 1, "local_precision": 0.5, "merged_regions": 0,
                                 "grid_siou": 0.4 if stratum == 0 else 0.9, "chance_any": 0.1})
    return pd.DataFrame(rows)


def test_contrasts_and_holm():
    table = hypothesis_tests(regions(), 0.01, 10, 200, 0)
    delta = table.drop_duplicates("hypothesis").set_index("hypothesis")["delta"]
    assert delta["H5"] == pytest.approx(-0.4, abs=0.02)
    assert delta["H5, against the grid"] == pytest.approx(0.2 / 0.4 - 0.6 / 0.9, abs=0.03)
    assert delta["H6"] > 0
    assert delta["H7"] == pytest.approx(0.2)  # the noise is shared, so the paired gain is exact
    assert delta["H8"] == pytest.approx(0.1)
    assert delta["H8, same categories"] == pytest.approx(0.1)  # both categories have both groups
    by_size = table[table["hypothesis"] == "gain by size"].set_index("contrast")["delta"]
    assert by_size["sIoU of XS: topk@4 - full@0"] == pytest.approx(0.2)
    assert by_size["sIoU of L: topk@4 - full@0"] == pytest.approx(0.1)
    assert np.isnan(by_size["sIoU of S: topk@4 - full@0"])  # no S region
    assert by_size["coverage of L: topk@4 - full@0"] == pytest.approx(0.0)
    assert delta["H10"] == pytest.approx(0.2 / 0.3)
    assert delta["OSR, common regions"] < 0
    h9 = table[table["hypothesis"] == "H9"]
    assert h9["delta"].tolist() == pytest.approx([0.15, 0.1])
    assert (h9["p_holm"] >= h9["p"]).all() and h9["p_holm"].max() < 0.05
    assert table.loc[table["hypothesis"] == "H6", "p_holm"].isna().all()


def test_full_view_alone_tests_only_the_size_effect():
    table = hypothesis_tests(regions(["full@0"]), 0.01, 10, 50, 0)
    assert not {"H7", "H8", "H9", "H10"} & set(table["hypothesis"])
    assert table["p_holm"].isna().all()  # the correction needs the three primary hypotheses


def test_h8_on_the_same_categories():
    table = regions(["full@0", "topk@4"])
    # Category c has only L regions, with a gain of 0.4 instead of 0.1.
    extra = table[(table["category"] == "a") & (table["stratum"] == 3)].assign(
        category="c", image_id=lambda t: "c/" + t["image_id"])
    extra.loc[extra["config"] == "full@0", "siou"] -= 0.3
    delta = hypothesis_tests(pd.concat([table, extra]), 0.01, 10, 50, 0).set_index("hypothesis")["delta"]
    assert delta["H8"] == pytest.approx(0.0, abs=1e-9)  # XS+S gain over a, b; M+L gain over a, b, c
    assert delta["H8, same categories"] == pytest.approx(0.1)


def test_categories_with_few_regions_are_left_out():
    table = regions(["full@0"])
    table = table[(table["category"] == "a") | (table["component"] == 2) | table["image_id"].str.endswith("/1")].copy()
    table.loc[(table["category"] == "b") & (table["stratum"] == 0), "siou"] = 1.0
    summary = localization_summary(table, 10).set_index("size")
    assert summary.loc["XS", "categories"] == 1 and summary.loc["L", "categories"] == 2
    assert summary.loc["XS", "siou"] == pytest.approx(0.2, abs=0.02)  # the single region of b is not averaged
    assert summary.loc["XS", "siou_pooled"] > summary.loc["XS", "siou"]
    assert summary.loc["S", "regions"] == 0 and np.isnan(summary.loc["S", "siou"])


def test_coverage_curve():
    table = regions(["full@0"])
    curve = coverage_curve(table, ["XS", "S", "M", "L"], 0.01).set_index(["size_bin", "level"])["share"]
    assert curve["XS", 0.0] == 1 and curve["XS", 0.75] == 1 and curve["XS", 0.9] == 0


def test_holdout_leaves_out_the_pilot_categories(tmp_path):
    cfg = Config()
    cfg.paths.drive_root = str(tmp_path)
    cfg.evaluation.bootstrap_samples = 50
    out = RunPaths.from_config(cfg).evaluation("anomalyclip", "mvtec")
    out.mkdir(parents=True)
    (out / "meta.json").write_text("{}")
    table = regions()
    pilot = table[table["category"] == "a"].assign(category="p", image_id=lambda t: "p/" + t["image_id"], siou=0.9)
    pd.concat([table, pilot]).to_csv(out / "localization.csv", index=False)
    tests = pipeline.holdout_results(cfg, "anomalyclip", {"mvtec": ["p"], "visa": []})["hypotheses"]
    assert set(tests["dataset"]) == {"mvtec"}  # VisA was not evaluated
    # Kept, the pilot category would add a zero gain and pull H7 down to about 0.13.
    assert tests.drop_duplicates("hypothesis").set_index("hypothesis")["delta"]["H7"] == pytest.approx(0.2)
    assert (RunPaths.from_config(cfg).root / "holdout_anomalyclip_hypotheses.csv").exists()


def test_pilot_decision_follows_the_protocol():
    assert pilot_decision(0.031, 0.05).startswith("expand")
    assert pilot_decision(0.02, 0.05).startswith("test one more")
    assert pilot_decision(0.0, 0.04).startswith("study")
    assert pilot_decision(0.0, 0.005).startswith("reduce")
    assert pilot_decision(0.0, 0.02).startswith("do not expand")
    assert pilot_decision(float("nan"), 0.02).startswith("undefined")
