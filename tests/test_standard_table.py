"""Comparison with published tables: AUPRO of the released code, merged evaluations, table rows (CPU)."""

import numpy as np
import pandas as pd
import pytest
import torch

from fakes import BlurAdapter, write_prepared
from sdzs import standard_table
from sdzs.config import Config
from sdzs.data.store import ImageStore
from sdzs.evaluate import evaluate_dataset
from sdzs.metrics import PixelHistogram, aupro_threshold_sweep

CPU = torch.device("cpu")
BINS, LIMIT = 256, 4.0


def released_code(maps, masks, max_step=200, expect_fpr=0.3):
    """``cal_pro_score`` of the released AnomalyCLIP code, with one region per mask."""
    low, high = maps.min(), maps.max()
    pros, fprs = [], []
    for threshold in np.arange(low, high, (high - low) / max_step):
        above = maps > threshold
        pros.append(np.mean([a[m].mean() for a, m in zip(above, masks, strict=True) if m.any()]))
        fprs.append(above[~masks].mean())
    pros, fprs = np.array(pros), np.array(fprs)
    keep = fprs < expect_fpr
    fprs = (fprs[keep] - fprs[keep].min()) / (fprs[keep].max() - fprs[keep].min())
    return abs(np.sum(np.diff(fprs) * (pros[keep][1:] + pros[keep][:-1]) / 2))


@pytest.mark.parametrize("probability", [True, False])
def test_threshold_sweep_matches_the_released_code(probability):
    rng = np.random.default_rng(0)
    masks = np.zeros((3, 24, 24), dtype=bool)
    masks[0, 2:8, 3:9], masks[1, 10:20, 10:14] = True, True  # the third image is normal
    index = np.clip(rng.normal(110, 25, masks.shape) + 50 * masks, 0, BINS - 1).astype(int)
    logits = -LIMIT + (index + 0.5) * 2 * LIMIT / BINS  # bin centres: the histogram loses nothing
    hist = PixelHistogram(BINS, -LIMIT, LIMIT, 1, CPU)
    for logit, mask in zip(logits, masks, strict=True):
        labels = torch.from_numpy(mask.astype(np.int64)).reshape(-1)
        sizes = torch.bincount(labels)
        strata = torch.zeros(len(sizes), dtype=torch.long)
        hist.update(torch.from_numpy(logit).reshape(-1), labels, sizes, strata, labels, sizes)
    maps = 1 / (1 + np.exp(-logits)) if probability else logits
    ours = aupro_threshold_sweep(hist.state(), probability=probability)
    assert ours == pytest.approx(released_code(maps, masks), abs=1e-9)


def evaluate_toy(root, category):
    items = [{"category": category, "name": name, "height": 256, "width": 256, "square": square}
             for name, square in (("a", (61, 61, 6)), ("b", (150, 180, 10)), ("c", None), ("d", None))]
    store = ImageStore(write_prepared(root / category, "toy", items), root / category)
    cfg = Config()
    cfg.data.num_workers = 0
    cfg.zoom.budgets, cfg.zoom.include_all, cfg.zoom.policies = [4], False, ["topk"]
    out = root / f"eval_{category}"
    adapter = BlurAdapter()
    adapter.setup(CPU)
    assert evaluate_dataset(adapter, store, cfg, out, CPU)
    return out


def test_evaluations_with_disjoint_categories_are_merged(tmp_path):
    folders = [evaluate_toy(tmp_path, category) for category in ("first", "second")]
    table = standard_table.dataset_metrics(folders, 2)
    assert table.groupby("config")["category"].apply(set).to_dict() == {
        "full@0": {"first", "second"}, "topk@4": {"first", "second"}}
    assert table[list(standard_table.METRICS)].notna().all().all()
    with pytest.raises(ValueError, match="evaluated twice"):
        standard_table.dataset_metrics([folders[0], folders[0]], 2)
    with pytest.raises(ValueError, match="Expected 3 categories"):
        standard_table.dataset_metrics(folders, 3)


def test_comparison_uses_the_detectors_own_image_score_and_reports_gains():
    rows = []
    for category, shift in (("a", 0.0), ("b", 2.0)):
        for config, gain in (("full@0", 0.0), ("topk@4", 1.0 - shift)):
            values = dict.fromkeys(standard_table.METRICS, 80.0 + gain)
            native = 90.0 if config == "full@0" else np.nan
            rows.append({"detector": "AnomalyCLIP", "dataset": "mvtec", "category": category, "config": config,
                         **values, "native_image_auroc": native, "native_image_ap": native, "aupro_exact": 85.0})
    per_category = pd.DataFrame(rows)
    comparison = standard_table.comparison_table(per_category)
    ours = comparison[comparison["origin"] == "ours"].set_index("method")
    assert ours.loc["AnomalyCLIP", "image_auroc"] == 90.0 and ours.loc["AnomalyCLIP", "pixel_auroc"] == 80.0
    assert ours.loc["AnomalyCLIP + Top-4", "image_auroc"] == 80.0  # +1 and -1 cancel
    gains = standard_table.gains_table(per_category).set_index("metric")
    assert gains.loc["aupro", ["change", "higher", "categories"]].tolist() == [0.0, 1, 2]
    check = standard_table.reproduction_table(comparison).set_index("metric")
    assert check.loc["image_auroc", "delta"] == pytest.approx(90.0 - 91.5) and "pixel_ap" not in check.index
    text = standard_table.markdown(comparison)
    assert "| AnomalyCLIP (our run) | 90.0 |" in text and "| FiLo | 91.2 | – | 92.3 | – | – |" in text
