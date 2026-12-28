"""Adapter helpers that run without the authors' code (CPU)."""

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from scipy import ndimage

from sdzs import pipeline
from sdzs.config import Config
from sdzs.methods import ADAPTERS, build_adapter
from sdzs.methods.common import OPENAI_MEAN, OPENAI_STD, gaussian_blur, resize_maps, square_batch
from sdzs.methods.third_party import import_from
from sdzs.utils import RunPaths


@pytest.mark.parametrize("sigma", [1.0, 4.0])
def test_gaussian_blur_matches_scipy(sigma):
    maps = np.random.default_rng(0).random((2, 40, 37))
    ours = gaussian_blur(torch.tensor(maps, dtype=torch.float64), sigma).numpy()
    expected = np.stack([ndimage.gaussian_filter(m, sigma) for m in maps])
    assert np.allclose(ours, expected, atol=1e-10)


def test_square_batch_and_resize():
    images = [torch.full((3, 30, 50), 255, dtype=torch.uint8), torch.zeros(3, 64, 20, dtype=torch.uint8)]
    batch = square_batch(images, 28)
    assert batch.shape == (2, 3, 28, 28)
    white = (1.0 - torch.tensor(OPENAI_MEAN)) / torch.tensor(OPENAI_STD)
    assert torch.allclose(batch[0, :, 5, 5], white, atol=1e-5)
    maps = resize_maps(torch.rand(2, 28, 28), [(30, 50), (64, 20)])
    assert [tuple(m.shape) for m in maps] == [(30, 50), (64, 20)]


def test_anomalyclip_is_registered_without_its_code():
    assert "anomalyclip" in ADAPTERS
    adapter = build_adapter("anomalyclip", {"batch_size": 4})
    assert adapter.batch_size == 4 and adapter.features == [24] and adapter.score_space == "prob"
    with pytest.raises(RuntimeError):
        adapter.predict([torch.zeros(3, 8, 8, dtype=torch.uint8)], [(0.0, 0.0, 1.0, 1.0)])


def test_import_from_prefers_the_given_repository(tmp_path):
    for repo, value in (("a", 1), ("b", 2)):
        (tmp_path / repo).mkdir()
        (tmp_path / repo / "sdzs_probe_module.py").write_text(f"VALUE = {value}\n")
    assert import_from(tmp_path / "a", "sdzs_probe_module")[0].VALUE == 1
    assert import_from(tmp_path / "b", "sdzs_probe_module")[0].VALUE == 2


def test_reproduction_check(tmp_path):
    cfg = Config()
    cfg.paths.drive_root = str(tmp_path)
    cfg.data.datasets = ["mvtec", "visa"]
    out = RunPaths.from_config(cfg).evaluation("anomalyclip", "mvtec")
    out.mkdir(parents=True)
    pd.DataFrame([{"config": "full@0", "native_image_auroc": 0.925, "native_image_ap": 0.95,
                   "pixel_auroc": 0.880, "aupro": 0.80}]).to_csv(out / "summary.csv", index=False)
    table = pipeline.reproduction_check(cfg, "anomalyclip").set_index("metric")
    assert set(table["dataset"]) == {"mvtec"}  # VisA was not evaluated
    assert table.loc["image_auroc", "passes"] and table.loc["image_auroc", "delta"] == pytest.approx(1.0)
    assert not table.loc["pixel_auroc", "passes"]  # 88.0 vs 91.1
    assert pd.isna(table.loc["aupro", "passes"])  # not gated


def test_anomalyclip_rendering_matches_the_official_order():
    """Upsample each class map, combine, smooth, resize: the same map as from the combined grid."""
    adapter = build_adapter("anomalyclip")
    probability = torch.rand(2, 37, 37, 2).softmax(-1)
    upsampled = F.interpolate(probability.permute(0, 3, 1, 2), 518, mode="bilinear")
    official = resize_maps(gaussian_blur((upsampled[:, 1] + 1 - upsampled[:, 0]) / 2, 4.0), [(300, 400), (518, 518)])
    ours = adapter.render((probability[..., 1] + 1 - probability[..., 0]) / 2, [(300, 400), (518, 518)])
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(ours, official, strict=True))
