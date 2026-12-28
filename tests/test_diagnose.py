"""Tables that check the size effect, on hand-made results."""

import numpy as np
import pandas as pd
import pytest
import torch

from fakes import BlurAdapter, write_prepared
from sdzs.config import Config
from sdzs.data.store import ImageStore
from sdzs.diagnose import add_role, category_table, image_table, metric_sensitivity, region_table
from sdzs.evaluate import evaluate_dataset, summarize

NAMES = ["XS", "S", "M", "L"]


@pytest.fixture
def tables():
    # image a: a large region and an XS satellite; b: one XS region; c: one S region; n1, n2: normal
    detected = add_role(pd.DataFrame({
        "category": "cat", "image_id": ["a", "a", "b", "c"], "area_px": [5, 900, 6, 40], "stratum": [0, 3, 0, 1],
        "detected": [True, False, False, True], "detected_any": [True, True, False, True]}))
    images = pd.DataFrame({
        "category": "cat", "image_id": ["a", "b", "c", "n1", "n2"], "image_label": [1, 1, 1, 0, 0],
        "stratum": [3, 0, 1, np.nan, np.nan], "native_score": [0.9, 0.3, 0.8, 0.2, 0.4],
        "image_score": [0.9, 0.1, 0.8, 0.2, 0.4]})
    return detected, images


def test_regions_are_split_by_role(tables):
    detected, _ = tables
    assert detected["role"].tolist() == ["other", "largest", "largest", "largest"]
    table = region_table(detected, NAMES).set_index(["regions", "size_bin"])
    assert table.loc[("all", "XS"), "detect_half"] == pytest.approx(0.5)
    assert table.loc[("largest", "XS"), "detect_half"] == 0  # without the satellite
    assert table.loc[("other", "XS"), "n"] == 1
    assert table.loc[("all", "L"), "detect_half"] == 0 and table.loc[("all", "L"), "detect_any"] == 1


def test_image_auroc_by_largest_region(tables):
    table = image_table(tables[1], NAMES).set_index("size_bin")
    assert table.loc["XS", "auroc_native_score"] == pytest.approx(0.5)  # above one of two normal images
    assert table.loc["XS", "auroc_image_score"] == pytest.approx(0.0)
    assert table.loc["L", "auroc_native_score"] == pytest.approx(1.0)
    assert table.loc["M", "images"] == 0 and np.isnan(table.loc["M", "auroc_native_score"])


def test_small_against_large_inside_a_category(tables):
    row = category_table(*tables).iloc[0]
    assert (row["regions_small"], row["regions_large"]) == (3, 1)
    assert row["detect_diff"] == pytest.approx(2 / 3)
    assert row["auroc_diff"] == pytest.approx(-0.25)  # small: 3 of 4 pairs ranked correctly


def test_metric_sensitivity_agrees_with_the_summary(tmp_path):
    items = [{"category": "small", "name": "a", "height": 256, "width": 256, "square": (61, 61, 6)},
             {"category": "small", "name": "b", "height": 256, "width": 256, "square": None},
             {"category": "large", "name": "c", "height": 256, "width": 256, "square": (20, 200, 40)},
             {"category": "large", "name": "d", "height": 256, "width": 256, "square": None}]
    store = ImageStore(write_prepared(tmp_path / "prepared", "toy", items), tmp_path / "prepared")
    cfg = Config()
    cfg.data.num_workers = 0
    cfg.evaluation.hist_bins, cfg.evaluation.bootstrap_samples = 512, 20
    cfg.zoom.budgets, cfg.zoom.include_all = [], False
    assert evaluate_dataset(BlurAdapter(), store, cfg, tmp_path / "eval", torch.device("cpu"))
    summary = summarize(tmp_path / "eval", cfg)["summary"].iloc[0]
    tables = metric_sensitivity(tmp_path / "eval", cfg)
    points = tables["operating_points"].set_index(["fpr", "size_bin"])
    for name in ("XS", "L"):
        assert points.loc[(0.01, name), "detect_half"] == pytest.approx(summary[f"detect_{name}"])
        assert -1e-9 <= points.loc[(0.01, name), "pro"] <= 1 + 1e-9  # a sum of 1 / area over the pixels
    contrast = tables["contrast"].set_index(["fpr", "rule"])
    assert contrast.loc[(0.01, "half"), "delta"] == pytest.approx(summary["detect_XS"] - summary["detect_L"])
    assert tables["area"]["n"].sum() == 2
