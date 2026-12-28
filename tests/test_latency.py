"""Latency summary and the latency condition of H10 (CPU, no model)."""

import time

import pandas as pd
import pytest

from sdzs import pipeline
from sdzs.config import Config
from sdzs.latency import latency_ratio, summarize_latency
from sdzs.utils import RunPaths, gpu_kind

TIMING = pd.DataFrame({"config": ["full@0"] * 2 + ["topk@4"] * 2 + ["all@16"] * 2, "k": [0, 0, 4, 4, 16, 16],
                       "encodes": [1, 1, 5, 5, 17, 17], "seconds": [0.1, 0.1, 0.2, 0.4, 1.2, 1.2],
                       "peak_vram_mb": float("nan")})


def test_latency_ratio_of_h10():
    summary = summarize_latency(TIMING)
    assert summary["relative_p50"].tolist() == pytest.approx([1, 3, 12])
    assert latency_ratio(summary) == pytest.approx(0.25)


def test_h10_resumes_from_measured_datasets(tmp_path, monkeypatch):
    cfg = Config()
    cfg.paths.drive_root = str(tmp_path)
    folder = RunPaths.from_config(cfg).latency
    folder.mkdir(parents=True)
    summarize_latency(TIMING).to_csv(folder / f"anomalyclip_mvtec_{gpu_kind()}_summary.csv", index=False)

    def measure(*_):
        raise AssertionError("a measured dataset is read back, and no dataset starts without enough time")

    monkeypatch.setattr(pipeline, "latency", measure)
    soon = time.time() + 60  # less than the time set aside for one dataset
    assert pipeline.h10_latency(cfg, "anomalyclip", ["mvtec", "visa"], soon) is None
    table = pipeline.h10_latency(cfg, "anomalyclip", ["mvtec"], soon)
    assert table["ratio"].tolist() == pytest.approx([0.25])
    assert table["holds"].all()
    assert (folder / f"h10_anomalyclip_{gpu_kind()}.csv").exists()
