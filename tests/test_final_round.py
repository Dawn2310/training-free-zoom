"""Final round (protocol section 14) on hand-made tables: H11 to H14, the decision rules, the stage settings."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fakes import write_prepared
from sdzs import final_round
from sdzs.config import Config, EvalConfig
from sdzs.data.store import ImageStore
from sdzs.hypotheses import final_round_tests
from sdzs.utils import RunPaths
from sdzs.zoom import config_name, configurations

SIOU = {  # config -> sIoU of every XS region and of every L region
    "full@0": (0.20, 0.60), "topk@4": (0.40, 0.70), "topk_low@4": (0.25, 0.66), "random@4": (0.26, 0.62),
    "random_low@4": (0.24, 0.62), "explore@4": (0.38, 0.70), "detail@4": (0.45, 0.69), "quad@4": (0.30, 0.65),
    "fullhr@0": (0.33, 0.64)}
WINDOWS = {"full@0": "", "topk@4": "0 5 10 15", "explore@4": "0 5 10 12", "detail@4": "0 5 10 15"}
COLUMNS = ["hypothesis", "contrast", "delta", "ci_low", "ci_high", "p", "p_holm", "holds"]


def regions(values=SIOU, per_group=12, noise=0.01):
    """Two categories with ``per_group`` defective images each; every image has one XS and one L region.

    The noise of a region is shared by every configuration, so paired differences are exact.
    """
    shift = np.random.default_rng(0).normal(0, noise, (2, per_group, 2))
    rows = []
    for config, (small, large) in values.items():
        for c, category in enumerate(("a", "b")):
            for i in range(per_group):
                for j, (stratum, siou) in enumerate(((0, small), (3, large))):
                    rows.append({"category": category, "image_id": f"{category}/{i}", "component": j + 1,
                                 "stratum": stratum, "config": config, "fpr": 0.01, "coverage": 0.8,
                                 "siou": siou + shift[c, i, j]})
    return pd.DataFrame(rows)


def _write_evaluation(out, table, aupro):
    """Evaluation outputs that the report reads: regions, chosen windows, components and the summary."""
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "localization.csv", index=False)
    images = table.drop_duplicates(["image_id", "config"])
    images.assign(windows=images["config"].map(WINDOWS).fillna("1 2 3 4"))[["image_id", "config", "windows"]].to_csv(
        out / "images.csv", index=False)
    table.assign(covered_frac=0.5)[["image_id", "component", "config", "stratum", "covered_frac"]].to_csv(
        out / "components.csv", index=False)
    summary = pd.DataFrame({"config": list(aupro), "aupro": list(aupro.values())})
    summary.assign(image_auroc=0.9, pixel_auroc=0.9, pixel_ap=0.3, **{"aupro_at_0.05": 0.5}).to_csv(
        out / "summary.csv", index=False)


# --------------------------------------------------------------------------- H11 to H14


def test_contrasts_of_h11_to_h14():
    table = final_round_tests(regions(), 0.01, 10, 200, 0)
    delta = table.set_index("contrast")["delta"]
    assert delta["sIoU of XS+S: topk@4 - topk_low@4"] == pytest.approx(0.15)  # H11: D
    assert delta["sIoU of XS+S: (topk@4 - topk_low@4) - (random@4 - random_low@4)"] == pytest.approx(0.13)  # H12
    # The zoom gain splits into the gain of the shrunken crops and D.
    assert delta["sIoU of XS+S: topk@4 - full@0"] == pytest.approx(
        delta["sIoU of XS+S: topk_low@4 - full@0"] + delta["sIoU of XS+S: topk@4 - topk_low@4"])
    assert delta["sIoU of L: topk@4 - topk_low@4"] == pytest.approx(0.04)
    assert np.isnan(delta["sIoU of S: topk@4 - topk_low@4"])  # no S region
    assert delta["hit rate of XS+S: topk@4 - topk_low@4"] == 0
    assert delta["sIoU of XS+S: detail@4 - topk@4"] == pytest.approx(0.05)  # H13
    assert delta["sIoU of XS+S: detail@4 - explore@4"] == pytest.approx(0.07)
    assert delta["sIoU of XS+S: topk@4 - fullhr@0"] == pytest.approx(0.07)  # H14
    assert delta["sIoU of XS+S: quad@4 - topk@4"] == pytest.approx(-0.10)
    family = table[table["hypothesis"].isin(["H11", "H12", "H13", "H14"])]
    assert set(family["hypothesis"]) == {"H11", "H12", "H13", "H14"}
    assert (family["p_holm"] < 0.05).all() and family["holds"].all()
    assert table.loc[~table.index.isin(family.index), "p_holm"].isna().all()


def test_a_hypothesis_holds_only_if_every_contrast_is_positive():
    values = {**SIOU, "detail@4": (0.39, 0.69)}  # above explore@4, below topk@4
    h13 = final_round_tests(regions(values), 0.01, 10, 200, 0).query("hypothesis == 'H13'")
    assert len(h13) == 2 and (h13["p_holm"] < 0.05).all()
    assert not h13["holds"].any()


def test_hypotheses_without_their_configurations_count_as_p_one():
    table = regions({config: SIOU[config] for config in ("full@0", "topk@4", "topk_low@4")})
    tests = final_round_tests(table, 0.01, 10, 200, 0)
    assert set(tests["hypothesis"]) == {"H11", "explanatory", "D by size"}
    h11 = tests[tests["hypothesis"] == "H11"].iloc[0]
    assert h11["p_holm"] == pytest.approx(min(1.0, 4 * h11["p"]))  # H12 to H14 stay in the family at p = 1
    assert h11["holds"]
    alone = final_round_tests(table, 0.01, 10, 200, 0, family=("H11",))
    assert alone.loc[alone["hypothesis"] == "H11", "p_holm"].iat[0] == pytest.approx(h11["p"])


# --------------------------------------------------------------------------- decision rules


def test_decision_rules_of_three_plus_one():
    main = pd.DataFrame([
        ["H13", "sIoU of XS+S: detail@4 - topk@4", 0.012, 0.004, 0.02, 0.01, 0.02, True],
        ["H13", "sIoU of XS+S: detail@4 - explore@4", 0.02, 0.01, 0.03, 0.01, 0.02, True],
        ["explanatory", "coverage of L: detail@4 - topk@4", -0.01, -0.03, 0.01, 0.4, np.nan, np.nan],
        ["H14", "sIoU of XS+S: topk@4 - fullhr@0", 0.03, -0.01, 0.07, 0.2, 0.4, False],
        ["explanatory", "sIoU of XS+S: quad@4 - topk@4", -0.05, -0.08, -0.02, 0.01, np.nan, np.nan]], columns=COLUMNS)
    development = pd.DataFrame([["H13", "sIoU of XS+S: detail@4 - topk@4", 0.0, -0.01, 0.01, 0.9, 1.0, False]],
                               columns=COLUMNS)
    tests = {"mpdd": main, "mvtec": development, "visa": development}
    metrics = {"mpdd": pd.DataFrame({"config": ["topk@4", "detail@4"], "aupro": [0.80, 0.797]})}
    latency = pd.DataFrame({"config": ["topk@4", "detail@4"], "p50": [0.100, 0.105]})

    decision = final_round.decide(tests, metrics, latency, "mpdd")
    assert all(decision["conditions_3_plus_1"].values()) and decision["adopt_3_plus_1"] is True
    assert decision["g3_higher_resolution_wins"] is False and decision["quad_beats_topk"] is False
    slow = latency.assign(p50=[0.100, 0.111])
    assert final_round.decide(tests, metrics, slow, "mpdd")["adopt_3_plus_1"] is False
    assert final_round.decide(tests, metrics, None, "mpdd")["adopt_3_plus_1"] is None  # latency not measured
    below = {**tests, "visa": development.assign(ci_high=-0.001)}
    conditions = final_round.decide(below, metrics, latency, "mpdd")["conditions_3_plus_1"]
    assert conditions["not_below_zero_on_development"] is False
    no_aupro = {"mpdd": metrics["mpdd"].drop(columns="aupro")}
    assert final_round.decide(tests, no_aupro, latency, "mpdd")["conditions_3_plus_1"][
        "aupro_loss_at_most_0.5"] is None
    assert "not evaluated" in final_round.decide({}, {}, None, "mpdd")["status"]


# --------------------------------------------------------------------------- settings and inputs


def test_stage_settings():
    cfg = Config()
    cfg.methods = {"anomalyclip": {"checkpoint": "x"}}
    names = {stage: [config_name(*c) for c in configurations(final_round.stage_config(cfg, stage).zoom, 16)]
             for stage in ("dev", "mechanism", "validation")}
    assert names["dev"] == ["full@0", "topk@4", "explore@4", "detail@4", "sharp@4", "adaptive@4", "blend05@4",
                            "blend10@4", "blend15@4", "blend20@4", "blend25@4", "sharp@0"]
    assert names["mechanism"] == ["full@0", "topk@4", "random@4", "grid@4", "topk_low@4", "random_low@4", "quad@4",
                                  "explore@4", "detail@4"]
    assert names["validation"][:3] == ["full@0", "topk@1", "topk@2"]
    assert {"oracle@4", "all@16", "detail@4", "adaptive@4"} <= set(names["validation"])
    high = final_round.stage_config(cfg, "validation", size=812)
    assert [config_name(*c) for c in configurations(high.zoom, 16)] == ["full@0"]
    assert high.methods["anomalyclip_hr"] == {"checkpoint": "x", "adapter": "anomalyclip", "image_size": 812,
                                              "batch_size": 1}
    assert high.run_name == "final/validation" and high.seed == 42 and high.evaluation == EvalConfig()


def test_matched_latency_sweep():
    seconds = {616: 0.10, 714: 0.15, 812: 0.25}
    timed = []

    def time_size(size):
        timed.append(size)
        return pd.DataFrame({"seconds": [seconds.get(size, 9.9)] * 3})

    chosen, stopped, tables = final_round.sweep_sizes(0.2, time_size)
    assert chosen == 714 and timed == [616, 714, 812] and len(tables) == 3 and "812" in stopped
    assert final_round.sweep_sizes(0.2, lambda size: None)[:2] == (None, "out of memory at 616 px")
    assert final_round.sweep_sizes(10.0, lambda size: pd.DataFrame({"seconds": [0.0]}))[0] == 1246


def test_regions_are_counted_by_size_as_the_evaluation_counts_them(tmp_path):
    items = [{"category": "a", "name": "1", "height": 256, "width": 256, "square": (10, 10, 6)},  # XS
             {"category": "a", "name": "2", "height": 256, "width": 256, "square": (100, 100, 6)},  # XS
             {"category": "a", "name": "3", "height": 256, "width": 256, "square": (50, 50, 40)},  # L
             {"category": "b", "name": "4", "height": 256, "width": 256, "square": (10, 10, 12)},  # S
             {"category": "b", "name": "5", "height": 256, "width": 256, "square": (10, 10, 25)},  # M
             {"category": "c", "name": "6", "height": 256, "width": 256, "square": None}]
    store = ImageStore(write_prepared(tmp_path, "toy", items), tmp_path)
    counts = final_round.count_regions(store, EvalConfig(min_regions=2)).set_index("category")
    assert counts[["XS", "S", "M", "L", "XS+S"]].to_numpy().tolist() == [[2, 0, 0, 1, 2], [0, 1, 1, 0, 1],
                                                                          [0, 0, 0, 0, 0]]
    assert counts["eligible"].tolist() == [True, False, False]


def test_full_view_at_the_locked_size_joins_the_regions(tmp_path):
    cfg = Config()
    cfg.paths.drive_root = str(tmp_path)
    run = RunPaths(cfg.paths.runs / final_round.RUNS["mechanism"])
    exact = regions({"full@0": (0.1503, 0.6), "topk@4": (0.2256, 0.7)}, noise=0.0)  # the zoom27 values
    _write_evaluation(run.evaluation("anomalyclip", "mvtec"), exact, {"full@0": 0.8, "topk@4": 0.8})
    high = regions({"full@0": SIOU["fullhr@0"]})
    (run.evaluation("anomalyclip_hr", "mvtec")).mkdir(parents=True)
    high.to_csv(run.evaluation("anomalyclip_hr", "mvtec") / "localization.csv", index=False)
    merged = final_round.stage_regions(cfg, "mechanism", "mvtec")
    assert set(merged["config"]) == {"full@0", "topk@4", "fullhr@0"}
    assert final_round.stage_regions(cfg, "mechanism", "visa") is None
    replication = final_round.replication(cfg)
    assert len(replication) == 2 and replication["matches"].all()
    high[high["image_id"] != "a/0"].to_csv(run.evaluation("anomalyclip_hr", "mvtec") / "localization.csv", index=False)
    with pytest.raises(ValueError, match="other regions"):
        final_round.stage_regions(cfg, "mechanism", "mvtec")


def test_a_stage_that_does_not_replicate_zoom27_stops(tmp_path, monkeypatch):
    cfg = Config()
    cfg.paths.drive_root = str(tmp_path)
    monkeypatch.setattr(final_round, "dev", lambda cfg, deadline: True)  # the evaluation itself is tested elsewhere
    out = RunPaths(cfg.paths.runs / final_round.RUNS["dev"]).evaluation("anomalyclip", "mvtec")
    exact = regions({"full@0": (0.1503, 0.6), "topk@4": (0.2256, 0.7)}, noise=0.0)
    _write_evaluation(out, exact, {"full@0": 0.8, "topk@4": 0.8})
    tables = final_round.run_stage(cfg, "dev")
    assert tables["replication"]["matches"].all() and "metrics_mvtec" in tables
    _write_evaluation(out, exact.assign(siou=exact["siou"] + 0.001), {"full@0": 0.8, "topk@4": 0.8})
    with pytest.raises(RuntimeError, match="zoom27"):
        final_round.run_stage(cfg, "dev")


def test_new_encodes_are_counted_over_sessions(tmp_path):
    cfg = Config()
    cfg.paths.drive_root = str(tmp_path)
    run = final_round.stage_config(cfg, "mechanism")
    for method, encoded in (("anomalyclip", 5), ("anomalyclip", 0), ("anomalyclip_hr", 3)):
        final_round._record_encodes(run, method, SimpleNamespace(encoded=encoded))
    views = final_round.encoded_views(cfg, "mechanism").set_index("method")
    assert views.loc["anomalyclip", "encoded"] == 5 and views.loc["anomalyclip", "sessions"] == 2
    assert views.loc["anomalyclip_hr", "encoded"] == 3
    assert final_round.encoded_views(cfg, "validation").empty


def test_latency_is_read_from_the_protocol_gpu(tmp_path):
    cfg = Config()
    cfg.paths.drive_root = str(tmp_path)
    folder = RunPaths(cfg.paths.runs / final_round.RUNS["validation"]).latency
    folder.mkdir(parents=True)
    pd.DataFrame({"config": ["topk@4"], "p50": [2.0]}).to_csv(folder / "anomalyclip_mpdd_L4_summary.csv",
                                                             index=False)
    assert final_round.latency_summary(cfg, "mpdd")["p50"].iat[0] == 2.0
    pd.DataFrame({"config": ["topk@4"], "p50": [1.0]}).to_csv(folder / "anomalyclip_mpdd_T4_summary.csv",
                                                             index=False)
    assert final_round.latency_summary(cfg, "mpdd")["p50"].iat[0] == 1.0
    assert final_round.latency_summary(cfg, "btad") is None


# --------------------------------------------------------------------------- every step in order


def _fake_steps(monkeypatch, calls, eligible):
    """Stages that only record their call; ``eligible``: eligible categories per validation set."""
    def stage(name, finished=True):
        def run(cfg, deadline):
            calls.append(name)
            return finished
        return run

    for name in ("dev", "mechanism", "hires"):
        monkeypatch.setattr(final_round, name, stage(name))

    def counts(cfg, dataset):
        calls.append(f"check_{dataset}")
        table = pd.DataFrame({"category": list("abc"), "eligible": [i < eligible[dataset] for i in range(3)]})
        path = cfg.paths.runs / final_round.ROOT / f"eligibility_{dataset}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
        return table, final_round.supports_conclusions(table)

    def validate(cfg, deadline, dataset, descriptive):
        calls.append(f"validation_{dataset}_{descriptive}")
        return True

    monkeypatch.setattr(final_round, "eligibility", counts)
    monkeypatch.setattr(final_round, "validate", validate)
    monkeypatch.setattr(final_round, "report", lambda cfg, dataset: calls.append(f"report_{dataset}") or {})
    return stage


def test_run_all_follows_the_protocol_order_and_the_fallback(tmp_path, monkeypatch):
    cfg = Config()
    cfg.paths.drive_root = str(tmp_path)
    calls = []
    _fake_steps(monkeypatch, calls, {"mpdd": 2, "btad": 3})  # MPDD too small: descriptive, then BTAD

    assert final_round.run_all(cfg, on_gpu=False)[1] == "gpu"  # the CPU steps first, then a T4
    assert calls == ["check_mpdd", "check_btad", "dev"]
    calls.clear()
    finished, status = final_round.run_all(cfg, on_gpu=True)
    assert status == "finished"
    assert calls == ["mechanism", "hires", "validation_mpdd_True", "validation_btad_False", "report_mpdd",
                     "report_btad"]
    assert [key for key, _ in finished] == ["mechanism", "hires", "validation_mpdd", "validation_btad",
                                            "report_mpdd", "report_btad"]
    assert final_round.run_all(cfg, on_gpu=True) == ([], "finished")  # nothing is run twice


def test_run_all_stops_at_the_deadline_and_needs_no_fallback_for_a_large_set(tmp_path, monkeypatch):
    cfg = Config()
    cfg.paths.drive_root = str(tmp_path)
    calls = []
    stage = _fake_steps(monkeypatch, calls, {"mpdd": 3, "btad": 0})
    monkeypatch.setattr(final_round, "dev", stage("dev", finished=False))
    finished, status = final_round.run_all(cfg, on_gpu=False)
    assert status == "deadline" and [key for key, _ in finished] == ["check_mpdd"]
    assert calls == ["check_mpdd", "dev"] and "dev" not in final_round.done_steps(cfg)
    assert final_round.run_all(cfg, on_gpu=True, deadline=0.0) == ([], "deadline")  # past it: nothing starts

    monkeypatch.setattr(final_round, "dev", stage("dev"))
    calls.clear()
    assert final_round.run_all(cfg, on_gpu=True)[1] == "finished"
    assert calls == ["dev", "mechanism", "hires", "validation_mpdd_False", "report_mpdd"]
    assert [step[:2] for step in final_round.plan(cfg)][-2:] == [("validation", "mpdd"), ("report", "mpdd")]


def test_auto_t4_starts_with_counts_and_emits_each_completed_step(tmp_path, monkeypatch):
    cfg = Config()
    cfg.paths.drive_root = str(tmp_path)
    calls, shown = [], []
    _fake_steps(monkeypatch, calls, {"mpdd": 3})
    finished, status = final_round.run_all(cfg, on_gpu=True, on_step=lambda name, tables: shown.append(name))
    assert status == "finished"
    assert calls == ["check_mpdd", "dev", "mechanism", "hires", "validation_mpdd_False", "report_mpdd"]
    assert shown == [key for key, _ in finished] == list(final_round.done_steps(cfg))
    (cfg.paths.runs / final_round.ROOT / "eligibility_mpdd.csv").unlink()
    calls.clear()
    assert final_round.run_all(cfg, on_gpu=False)[1] == "finished"
    assert calls == ["check_mpdd"]


def test_auto_both_datasets_too_small_and_resume_before_validation(tmp_path, monkeypatch):
    cfg = Config()
    cfg.paths.drive_root = str(tmp_path)
    calls = []
    stage = _fake_steps(monkeypatch, calls, {"mpdd": 2, "btad": 1})
    monkeypatch.setattr(final_round, "hires", stage("hires", finished=False))
    assert final_round.run_all(cfg, on_gpu=True)[1] == "deadline"
    assert calls == ["check_mpdd", "check_btad", "dev", "mechanism", "hires"]
    calls.clear()
    monkeypatch.setattr(final_round, "hires", stage("hires"))
    assert final_round.run_all(cfg, on_gpu=True)[1] == "finished"
    assert calls == ["hires", "validation_mpdd_True", "validation_btad_True", "report_mpdd", "report_btad"]


# --------------------------------------------------------------------------- report


def test_small_dataset_only_reports_categories(tmp_path):
    cfg = Config()
    cfg.paths.drive_root = str(tmp_path)
    root = cfg.paths.runs / final_round.ROOT
    out = RunPaths(cfg.paths.runs / final_round.RUNS["validation"]).evaluation("anomalyclip", "mpdd")
    _write_evaluation(out, regions(), dict.fromkeys(SIOU, 0.8))
    pd.DataFrame({"category": ["a", "b"], "eligible": [True, True]}).to_csv(
        root / "eligibility_mpdd.csv", index=False)
    tables = final_round.report(cfg)
    assert "tests" not in tables and "validation_h5_h10" not in tables
    assert set(tables["by_category"]["category"]) == {"a", "b"}
    assert set(tables["by_category"]["size"]) == {"XS", "L"}
    decision = json.loads((root / "decision_mpdd.json").read_text(encoding="utf-8"))
    assert decision["status"] == "descriptive_only" and decision["adopt_3_plus_1"] is None
    assert (root / "report_mpdd_by_category.csv").is_file()


def test_report_writes_every_table_and_the_decision(tmp_path, monkeypatch):
    monkeypatch.setattr(final_round, "SAMPLES", 200)
    cfg = Config()
    cfg.paths.drive_root = str(tmp_path)
    runs = cfg.paths.runs
    evaluated = {config: values for config, values in SIOU.items() if config != "fullhr@0"}
    aupro = dict.fromkeys(evaluated, 0.80) | {"detail@4": 0.798}
    for stage, dataset in (("mechanism", "mvtec"), ("mechanism", "visa"), ("validation", "mpdd")):
        _write_evaluation(RunPaths(runs / final_round.RUNS[stage]).evaluation("anomalyclip", dataset),
                          regions(evaluated), aupro)
    high = RunPaths(runs / final_round.RUNS["validation"]).evaluation("anomalyclip_hr", "mpdd")
    _write_evaluation(high, regions({"full@0": SIOU["fullhr@0"]}), {"full@0": 0.78})
    latency = RunPaths(runs / final_round.RUNS["validation"]).latency
    latency.mkdir(parents=True)
    pd.DataFrame({"config": ["full@0", "topk@4", "detail@4", "all@16", "fullhr@0"], "k": [0, 4, 4, 16, 0],
                  "p50": [0.05, 0.100, 0.105, 0.4, 0.09]}).to_csv(latency / "anomalyclip_mpdd_T4_summary.csv",
                                                                   index=False)

    out = final_round.report(cfg)
    assert {"tests", "metrics", "window_changes", "replication", "blend", "validation_latency", "decision"} <= set(out)
    assert set(out["tests"]["dataset"]) == {"mvtec", "visa", "mpdd"}
    validation = out["tests"][out["tests"]["dataset"] == "mpdd"]
    assert set(validation["hypothesis"]) >= {"H11", "H12", "H13", "H14"}  # fullhr@0 joined from the locked size
    metrics = out["metrics"].set_index(["dataset", "config"])
    assert metrics.loc[("mpdd", "fullhr@0"), "aupro"] == pytest.approx(0.78)
    changes = out["window_changes"].set_index(["dataset", "config"])
    assert changes.loc[("mpdd", "explore@4"), "changed_share"] == 1.0
    assert changes.loc[("mpdd", "detail@4"), "changed_share"] == 0.0
    decision = json.loads((runs / final_round.ROOT / "decision_mpdd.json").read_text(encoding="utf-8"))
    assert decision["adopt_3_plus_1"] is True
    assert decision["g3_higher_resolution_wins"] is False and decision["quad_beats_topk"] is False
    assert (runs / final_round.ROOT / "report_mpdd_tests.csv").exists()
