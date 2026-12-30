"""Replay of the saved grids with other smoothing, windows and fusion weights (CPU, fake detector)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from fakes import BlurAdapter, write_prepared
from sdzs import robustness
from sdzs.config import Config, EvalConfig, ZoomConfig
from sdzs.data.store import ImageStore
from sdzs.evaluate import evaluate_dataset, read_table
from sdzs.fusion_study import _MasksOnly
from sdzs.hypotheses import _in_group, _macro
from sdzs.methods.common import gaussian_blur, resize_maps
from sdzs.methods.saved import SavedAdapter
from sdzs.robustness import DENSE_VARIANTS, FPRS, STORED, VARIANTS, Job, Variant

CPU = torch.device("cpu")
SIDE = 128
ITEMS = [{"category": category, "name": name, "height": 256, "width": width, "square": square}
         for category, shift in (("a", 0), ("b", 30))
         for name, width, square in (("1", 256, (61 + shift, 61, 7)), ("2", 256, (150, 100 + shift, 12)),
                                     ("3", 224, (20, 150, 50)), ("4", 224, None), ("5", 256, None))]


class SmoothAdapter(BlurAdapter):
    """Smooths a square map before the resize to the image, as both real detectors do."""

    sigma = 4.0

    def render(self, grids, sizes):
        square = F.interpolate(grids[:, None], size=(SIDE, SIDE), mode="bilinear", align_corners=False)[:, 0]
        return resize_maps(gaussian_blur(square, self.sigma), sizes)


class OfflineAdapter(SmoothAdapter):
    def setup(self, device):
        raise AssertionError("a replay never loads the detector")


@pytest.fixture(name="job")
def fixture_job(tmp_path, monkeypatch):
    """A stored evaluation with all 16 windows and the job that replays it."""
    ev = EvalConfig(hist_bins=512, min_regions=1)
    monkeypatch.setattr(robustness, "EV", ev)
    monkeypatch.setattr(robustness, "SAMPLES", 50)
    cfg = Config(evaluation=ev, zoom=ZoomConfig(budgets=[4], policies=["topk", "random", "grid", "topk_low"]))
    cfg.data.num_workers = 0
    adapter = SavedAdapter(SmoothAdapter(), tmp_path / "encodings")
    adapter.setup(CPU)
    assert evaluate_dataset(adapter, ImageStore(write_prepared(tmp_path, "toy", ITEMS), tmp_path), cfg,
                            tmp_path / "stored", CPU)
    return Job("toy", "toy", "toy", "toy", cfg, {**VARIANTS, **DENSE_VARIANTS}, tmp_path / "stored", STORED)


def replay(job, root, name="replay"):
    adapter = SavedAdapter(OfflineAdapter(), root / "encodings", read_only=True)
    adapter.setup(CPU)
    store = _MasksOnly(write_prepared(root, "toy", ITEMS), root)
    assert robustness.run_job(job, adapter, store, root / name, CPU)
    assert adapter.method.sigma == robustness.SIGMA  # restored after every rendering
    return pd.concat([read_table(path) for path in sorted((root / name).glob("*_regions.csv"))], ignore_index=True)


def siou(regions, config, fpr=0.01):
    of_config = regions[(regions["config"] == config) & np.isclose(regions["fpr"], fpr)]
    return of_config.sort_values(["image_id", "component"])["siou"].to_numpy()


def test_replay_reproduces_the_stored_run_and_varies_one_setting(job, tmp_path):
    regions = replay(job, tmp_path)
    stored = read_table(job.stored / "localization.csv")
    for ours, theirs in STORED.items():
        assert siou(regions, ours) == pytest.approx(siou(stored, theirs), abs=1e-6)
    assert set(regions["config"]) == set(job.variants)
    assert set(regions.loc[regions["config"] == "topk", "fpr"]) == set(FPRS)
    assert set(regions.loc[regions["config"] == "lam1", "fpr"]) == {0.01}
    for changed, reference in (("full_raw", "full"), ("topk_wide", "topk"), ("lam1", "topk")):
        assert not np.allclose(siou(regions, changed), siou(regions, reference))

    levels, contrasts = robustness.compare(regions)
    at = levels[np.isclose(levels["fpr"], 0.01) & (levels["size"] == "XS+S")].set_index("config")["siou"]
    small = _in_group(regions[(regions["config"] == "topk") & np.isclose(regions["fpr"], 0.01)], "XS+S")
    assert at["topk"] == pytest.approx(_macro(small, "siou", 1)[0])
    assert at["random_mean"] == pytest.approx(np.mean([at[name] for name in robustness.RANDOM_SEEDS]))
    gain = contrasts[(contrasts["contrast"] == "topk - full_fine") & (contrasts["size"] == "XS+S")]
    assert gain["delta"].item() == pytest.approx(at["topk"] - at["full_fine"])

    metrics = robustness.standard_metrics(tmp_path / "replay", "a")
    assert set(metrics["config"]) == set(job.variants) and metrics["aupro_official"].notna().all()


def test_finished_categories_are_not_replayed_again(job, tmp_path, monkeypatch):
    first = replay(job, tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(robustness, "replay_category", None)
        assert replay(job, tmp_path).equals(first)
    other = replace(job, variants={"full": Variant("full")}, stored_names={"full": "full@0"})
    with pytest.raises(RuntimeError, match="another setup"):
        replay(other, tmp_path)


def test_replay_stops_when_it_does_not_reproduce_the_stored_run(job, tmp_path):
    swapped = replace(job, stored_names={**STORED, "full": "topk@4", "topk": "full@0"})
    with pytest.raises(RuntimeError, match="differs from"):
        replay(swapped, tmp_path)


def test_a_replay_never_encodes(job, tmp_path):
    adapter = SavedAdapter(OfflineAdapter(), tmp_path / "empty", read_only=True)
    adapter.setup(CPU)
    store = _MasksOnly(write_prepared(tmp_path, "toy", ITEMS), tmp_path)
    with pytest.raises(FileNotFoundError, match="Missing saved view"):
        robustness.run_job(job, adapter, store, tmp_path / "none", CPU)


def test_the_blur_of_a_crop_is_matched_in_image_pixels():
    window = robustness.INPUT_SIDE / robustness.MAGNIFICATION  # side of a window in the full-view input
    assert robustness.SIGMA * window / robustness.INPUT_SIDE == pytest.approx(robustness.FINE)
    assert robustness.WIDE * window / robustness.INPUT_SIDE == pytest.approx(robustness.SIGMA)


def test_jobs_cover_both_detectors_and_the_locked_size():
    cfg = Config()
    jobs = {(job.name, job.dataset): job for job in robustness.detector_jobs(cfg)}
    assert len(jobs) == 6
    assert "center" in jobs["anomalyclip", "visa"].variants and "center" in jobs["visualad", "mpdd"].variants
    assert "center" not in jobs["visualad", "visa"].variants  # its 16 windows were not saved
    hires = robustness.hires_jobs(cfg, 812, {"mpdd": "final/validation"})[0]
    assert hires.stored.parts[-3:] == ("eval", "anomalyclip_hr", "mpdd")
    assert hires.settings.methods["anomalyclip_hr"]["image_size"] == 812
    assert hires.variants["hr812_fine"].base_sigma == pytest.approx(4 * 812 / 518 / 3.1)
    assert robustness.rates("hr812") == FPRS and robustness.rates("hr812_fine") == (0.01,)
