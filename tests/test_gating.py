"""Gated zoom (CPU, fake detector)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from fakes import write_prepared
from sdzs import robustness
from sdzs.config import Config
from sdzs.evaluate import read_table
from sdzs.fusion_study import PILOT, _MasksOnly
from sdzs.gating import CONFIGS, GATES, Gate, choose, gated_replay, large_prediction, pilot_jobs, summary
from sdzs.methods.saved import SavedAdapter
from test_robustness import CPU, ITEMS, OfflineAdapter, fixture_job, siou  # noqa: F401  (fixture)


def test_large_predictions_are_whole_components():
    predicted = torch.zeros(100, 100, dtype=torch.bool)
    predicted[:10, :20] = True  # 2% of the image
    predicted[50:60, 50:69] = True  # 1.9%
    large = large_prediction(predicted)
    assert int(large.sum()) == 200 and bool(large[:10, :20].all())
    assert not large_prediction(torch.zeros(5, 5, dtype=torch.bool)).any()


def test_candidates():
    assert len(GATES) == 11 and Gate() not in GATES.values()
    assert GATES["gate0.05_region"] == Gate(0.05, "region") and GATES["image"] == Gate(None, "image")


def test_gates_use_a_subset_of_the_saved_windows(job, tmp_path):
    job = replace(job, variants=CONFIGS, stored_names={"full": "full@0", "topk": "topk@4"})
    adapter = SavedAdapter(OfflineAdapter(), tmp_path / "encodings", read_only=True)
    adapter.setup(CPU)
    store = _MasksOnly(write_prepared(tmp_path, "toy", ITEMS), tmp_path)
    assert robustness.run_job(job, adapter, store, tmp_path / "gated", CPU, make=gated_replay)
    images = pd.concat([read_table(path) for path in sorted((tmp_path / "gated").glob("*_images.csv"))])
    passes = images.pivot(index="image_id", columns="config", values="encodes")
    assert (passes["full"] == 1).all() and (passes["topk"] == 5).all() and (passes["region"] == 5).all()
    assert passes["image"].isin([1, 5]).all()
    assert (passes["gate0.01"] <= passes["gate0.02"]).all() and (passes["gate0.02"] <= passes["gate0.05"]).all()
    assert (passes["gate0.05_region"] == passes["gate0.05"]).all()

    regions = pd.concat([read_table(path) for path in sorted((tmp_path / "gated").glob("*_regions.csv"))])
    assert set(regions["config"]) == set(CONFIGS)
    assert len(siou(regions, "gate0.05_image")) == len(siou(regions, "full"))


def _levels(values):
    return pd.DataFrame([{"fpr": 0.01, "size": size, "config": config, "siou": value, "detector": "d", "dataset": "x"}
                         for config, pair in values.items() for size, value in zip(("XS+S", "L"), pair, strict=True)])


def test_the_cheapest_safe_gate_is_chosen():
    values = {"full": (0.1, 0.5), "topk": (0.2, 0.4)} | dict.fromkeys(GATES, (0.12, 0.5))
    values |= {"gate0.01": (0.195, 0.45), "gate0.05_region": (0.195, 0.499), "gate0.02_region": (0.19, 0.497)}
    passes = pd.DataFrame({"config": list(values), "detector": "d", "dataset": "x", "normal": 3.0, "defective": 5.0})
    passes.loc[passes["config"] == "gate0.02_region", "normal"] = 2.0
    passes.loc[passes["config"] == "gate0.01", "normal"] = 1.0
    table = summary(_levels(values), passes)
    row = table.set_index("config").loc["gate0.02_region"]
    assert row["kept"] == pytest.approx(0.9) and row["large_change"] == pytest.approx(-0.003)
    table.loc[table["config"] == "gate0.02_region", "kept"] = 0.91
    assert choose(table)["chosen"] == "gate0.02_region" and choose(table)["rule"] == "kept and safe"
    table["large_change"] = np.nan
    assert choose(table)["chosen"] == "gate0.01" and choose(table)["rule"] == "kept only"


def test_the_choice_uses_the_pilot_categories_only():
    jobs = pilot_jobs(Config())
    assert {(job.method, job.dataset): job.categories for job in jobs} == {
        (method, dataset): tuple(names) for method in ("anomalyclip", "visualad") for dataset, names in PILOT.items()}
