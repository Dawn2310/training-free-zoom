"""Defect positions and block placement (CPU, fake detector)."""

from dataclasses import replace

import pandas as pd
import pytest
import torch

from fakes import write_prepared
from sdzs import robustness
from sdzs.config import Config
from sdzs.data.store import ImageStore
from sdzs.evaluate import read_table
from sdzs.fusion_study import _MasksOnly
from sdzs.methods.saved import SavedAdapter
from sdzs.placement import PLACEMENTS, placement_jobs, region_positions
from test_robustness import CPU, ITEMS, SmoothAdapter, fixture_job, replay, siou  # noqa: F401  (fixture)


def test_positions_are_measured_against_the_central_windows(tmp_path):
    items = [{"category": "a", "name": name, "height": 256, "width": width, "square": square}
             for name, width, square in (("1", 256, (61, 61, 7)), ("2", 224, (20, 150, 50)), ("3", 256, None))]
    table = region_positions(_MasksOnly(write_prepared(tmp_path, "toy", items), tmp_path)).set_index("image_id")
    assert len(table) == 2  # the normal image has no region
    first, second = table.loc["toy/a/bad/1"], table.loc["toy/a/bad/2"]
    assert first["inside_center"] == 1 and first["stratum"] == 0
    assert (first["cx"], first["cy"]) == pytest.approx((64.5 / 256, 64.5 / 256))
    # The central windows span rows 58 to 198 and columns 51 to 173 of a 256 x 224 image.
    assert second["inside_center"] == pytest.approx(12 * 23 / 2500)
    assert (second["cx"], second["cy"]) == pytest.approx((175 / 224, 45 / 256))


def test_blocks_are_neighbouring_windows_and_the_best_total_wins():
    assert len(robustness.BLOCKS) == 9 and robustness.CENTRAL == (5, 6, 9, 10)
    assert robustness.BLOCKS[0] == (0, 1, 4, 5) and robustness.BLOCKS[-1] == (10, 11, 14, 15)
    scores = torch.zeros(16)
    assert robustness.best_block(scores) == (0, 1, 4, 5)
    scores[[0, 10, 11, 15]] = torch.tensor([2.0, 1.0, 1.0, 1.0])  # the single best window is not in the best block
    assert robustness.best_block(scores) == (10, 11, 14, 15)


def test_a_live_job_encodes_and_keeps_the_missing_views(job, tmp_path):
    job = replace(job, variants=PLACEMENTS, stored_names={"full": "full@0", "topk": "topk@4"}, live=True)
    adapter = SavedAdapter(SmoothAdapter(), tmp_path / "fresh")
    adapter.setup(CPU)
    store = ImageStore(write_prepared(tmp_path, "toy", ITEMS), tmp_path)
    assert robustness.run_job(job, adapter, store, tmp_path / "live", CPU)
    assert adapter.encoded and not adapter.unsaved

    offline = replay(job, tmp_path)  # from the views of the stored evaluation
    live = pd.concat([read_table(path) for path in sorted((tmp_path / "live").glob("*_regions.csv"))],
                     ignore_index=True)
    for config in PLACEMENTS:
        assert siou(live, config) == pytest.approx(siou(offline, config), abs=1e-6)
    _, contrasts = robustness.compare(offline)
    assert {"block - center", "topk - block", "topk - center"} <= set(contrasts["contrast"])


def test_only_visualad_on_the_development_sets_encodes():
    jobs = placement_jobs(Config())
    assert len(jobs) == 6 and all(set(job.variants) == set(PLACEMENTS) for job in jobs)
    assert [(job.method, job.dataset) for job in jobs if job.live] == [("visualad", "mvtec"), ("visualad", "visa")]
    assert [job.live for job in jobs] == sorted(job.live for job in jobs)
