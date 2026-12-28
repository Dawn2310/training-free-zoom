import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from fakes import BlurAdapter, write_prepared

from sdzs import fusion_study as study
from sdzs.config import Config, ZoomConfig
from sdzs.data.store import ImageStore
from sdzs.evaluate import evaluate_dataset, summarize
from sdzs.methods.saved import SavedAdapter
from sdzs.zoom import build_views, fuse_policy


def test_read_only_never_encodes(tmp_path):
    adapter = SavedAdapter(BlurAdapter(), tmp_path, read_only=True)
    adapter.setup(torch.device("cpu"))
    adapter.set_category("mvtec", "screw")
    adapter.set_image("missing")
    with pytest.raises(FileNotFoundError, match="missing"):
        adapter.predict([torch.zeros(3, 16, 16)], [(0, 0, 1, 1)])
    assert adapter.encoded == 0 and not adapter.is_set_up
    assert not adapter.root.exists()


def test_locked_formulas_and_flat_gate():
    base = torch.zeros(12, 12)
    base[2:10, 2:10] = 2
    crop = torch.zeros_like(base)
    crop[3, 3] = 5
    box = torch.tensor([[0, 0, 12, 12]])
    views = build_views(base, [crop], box)
    cfg = ZoomConfig()

    def output(name):
        return fuse_policy(views, (0,), cfg, name, 12)

    plain, sharp = output("topk"), output("sharp")
    gate = base / 2
    torch.testing.assert_close(output("protect"), torch.maximum(sharp, base))
    torch.testing.assert_close(output("adaptive"), plain + 0.25 * (1 - gate) * (sharp - plain))
    torch.testing.assert_close(output("asymmetric"), plain + 0.5 * gate * torch.relu(base - plain))
    base.zero_()
    torch.testing.assert_close(output("asymmetric"), output("topk"))
    torch.testing.assert_close(output("adaptive"), 0.75 * output("topk") + 0.25 * output("sharp"))


def test_selection_boundaries_and_fallback():
    scores = pd.DataFrame([
        {"dataset": ds, "config": config, "aupro": 0.9 - 0.005 * trial,
         "coverage_L_macro": 0.3 - 0.02 * trial if ds == "mvtec" else np.nan,
         "siou_small_macro": 0.2 + 0.03 * trial}
        for ds in study.PILOT for config, trial in [(study.TOPK, 0), *[(c, 1) for c in study.TRIALS]]])
    assert study.winner(study.assess(scores, study.TRIALS)) == "protect@4"
    scores.loc[(scores.config == "protect@4") & (scores.dataset == "visa"), "aupro"] = 0.8949
    assert study.winner(study.assess(scores, study.TRIALS)) == "adaptive@4"
    scores.loc[(scores.config == "adaptive@4") & (scores.dataset == "mvtec"), "coverage_L_macro"] = 0.279
    scores.loc[scores.config == "asymmetric@4", "siou_small_macro"] = 0.2
    assert study.winner(study.assess(scores, study.TRIALS)) == study.TOPK
    scores.loc[scores.config == "adaptive@4", "aupro"] = np.nan
    with pytest.raises(ValueError, match="Missing selection"):
        study.assess(scores, study.TRIALS)


def test_crossed_thresholds_macro_ignores_sparse_category():
    rows = []
    for category, n in [("a", 10), ("b", 9)]:
        for i in range(n):
            for config, cov, cross in [(study.FULL, 0.6, 0.45), (study.TOPK, 0.3, 0.5)]:
                rows.append({"category": category, "stratum": 3, "config": config, "image_id": str(i),
                             "component": 1, "area_px": 10, "coverage": cov if category == "a" else 0,
                             "other_coverage": cross, "threshold": 0.4, "mean_logit": 0.7})
    result = study.decompose(pd.DataFrame(rows)).set_index("category")
    assert result.loc["macro", "regions"] == 10
    assert result.loc["macro", "map_effect"] == pytest.approx(-0.125)
    assert result.loc["macro", "threshold_effect"] == pytest.approx(-0.175)
    np.testing.assert_allclose(result.delta, result.map_effect + result.threshold_effect)


def test_category_split(monkeypatch):
    for ds, n in study.COUNTS.items():
        names = study.PILOT[ds] + [str(i) for i in range(n - 3)]
        frame = pd.DataFrame({"category": names})
        monkeypatch.setattr(study, "dataset_frame", lambda *args, df=frame: df)
        assert len(study.categories(Config(), ds)) == n
        assert set(study.categories(Config(), ds, holdout=True)) == set(names[3:])
        frame.drop(index=0, inplace=True)
        with pytest.raises(ValueError, match="Unexpected"):
            study.categories(Config(), ds)


def test_paired_intervals_use_image_draws_and_all_pooled_regions():
    regions = pd.DataFrame([
        {"image_id": f"{cat}/{i}", "category": cat, "stratum": 0, "config": config,
         "hit": 1, "siou": (0.2 if cat == "a" else 0.8) if config == study.TOPK else 0.1}
        for config in study.CONTROLS for cat, n in [("a", 10), ("b", 5)] for i in range(n)])
    table = study.contrasts(regions)
    main = table[(table.metric == "siou") & (table.contrast != "interaction")].set_index("aggregation")
    for key, value in [("macro", 0.1), ("pooled", 0.3)]:
        np.testing.assert_allclose(main.loc[key, ["delta", "ci_low", "ci_high"]].astype(float), value)


def test_study_gates_and_replay(tmp_path: Path, monkeypatch):
    cfg = Config()
    cfg.paths.drive_root = cfg.paths.local_root = str(tmp_path)
    cfg.data.num_workers = 0
    cfg.zoom = ZoomConfig(budgets=[4], policies=["topk", "sharp"], include_all=False)
    monkeypatch.setattr(study, "make_adapter", lambda *_: BlurAdapter())
    monkeypatch.setattr(study, "stage_prepared", lambda *_: None)
    monkeypatch.setattr(study, "PILOT", {"mvtec": ["pilot"], "visa": ["pilot"]})
    monkeypatch.setattr(study, "COUNTS", {"mvtec": 2, "visa": 2})
    with pytest.raises(RuntimeError, match="diagnose"):
        study.run_study(cfg, "select")
    with pytest.raises(FileNotFoundError):
        study.run_study(cfg, "confirm")
    adapter = SavedAdapter(BlurAdapter(), cfg.paths.encodings)
    device = torch.device("cpu")
    adapter.setup(device)
    for ds in study.PILOT:
        items = [{"category": cat, "name": str(i), "height": 48, "width": 48,
                  "square": (5, 7, 2) if i < 10 else (8, 10, 12) if i < 20 else None}
                 for cat in ["pilot", "other"] for i in range(21)]
        frame = write_prepared(cfg.paths.prepared_local, ds, items)
        frame.assign(usable=True).to_csv(cfg.paths.prepared_store / f"manifest_{ds}.csv", index=False)
        for cat, run in [("pilot", study.SOURCE), ("other", "zoom27")]:
            out = cfg.paths.runs / run / "eval/anomalyclip" / ds
            store = ImageStore(frame[frame.category == cat], cfg.paths.prepared_local)
            assert evaluate_dataset(adapter, store, cfg, out, device)
            summarize(out, cfg)
    assert not study.run_study(cfg, "diagnose", deadline=0)
    result = study.run_study(cfg, "diagnose")
    assert (result["F0_cpu_minus_gpu"][study.METRICS].abs() < 1e-9).all().all()
    selected = study.run_study(cfg, "select")
    assert len(selected["select_deltas"]) == 3
    lock = cfg.paths.runs / "fusion/locked.json"
    chosen = json.loads(lock.read_text())["selected"]
    with pytest.raises(FileExistsError):
        study.run_study(cfg, "select")
    confirmed = study.run_study(cfg, "confirm")
    assert set(confirmed["confirm_metrics"].config) == {*study.CONTROLS, chosen}
    bad_lock = json.loads(lock.read_text())
    bad_lock["selected"] = "asymmetric@4" if chosen == study.TOPK else study.TOPK
    lock.write_text(json.dumps(bad_lock))
    with pytest.raises(ValueError, match="differs from pilot"):
        study.run_study(cfg, "confirm")
    source = cfg.paths.runs / study.SOURCE / "eval/anomalyclip/mvtec/summary.csv"
    scores = pd.read_csv(source)
    scores["aupro"] -= 0.001
    scores.to_csv(source, index=False)
    with pytest.raises(ValueError, match="F0"):
        study.diagnose(cfg)
