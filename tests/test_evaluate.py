"""End-to-end evaluation with a fake method on synthetic images (CPU)."""

import copy
import shutil
import time

import numpy as np
import pytest
import torch

from fakes import BlurAdapter, write_prepared
from sdzs.config import Config
from sdzs.data.store import ImageStore
from sdzs.evaluate import evaluate_dataset, load_histograms, read_table, summarize
from sdzs.latency import measure_latency, summarize_latency
from sdzs.methods.saved import SavedAdapter
from sdzs.metrics import threshold_at_fpr
from sdzs.utils import load_json, save_json
from sdzs.zoom import zoom_predict

ITEMS = [
    {"category": "squares", "name": "a", "height": 256, "width": 256, "square": (61, 61, 6)},  # XS
    {"category": "squares", "name": "b", "height": 256, "width": 256, "square": (150, 180, 6)},  # XS
    {"category": "squares", "name": "c", "height": 256, "width": 256, "square": None},
    {"category": "squares", "name": "d", "height": 192, "width": 256, "square": None},  # another window layout
    {"category": "wide", "name": "e", "height": 256, "width": 256, "square": (20, 200, 40)},  # L
    {"category": "wide", "name": "f", "height": 256, "width": 256, "square": None},
]
CONFIGS = 14  # full, 4 policies x 3 budgets, all windows
CPU = torch.device("cpu")


class FailingAdapter(BlurAdapter):
    def predict(self, images, regions, sizes=None):
        raise AssertionError("a finished category must not be evaluated again")


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    root = tmp_path_factory.mktemp("prepared")
    store = ImageStore(write_prepared(root, "toy", ITEMS), root)
    cfg = Config()
    cfg.data.num_workers = 0
    cfg.evaluation.hist_bins = 512
    cfg.evaluation.bootstrap_samples = 50
    out_dir = tmp_path_factory.mktemp("eval")
    assert evaluate_dataset(BlurAdapter(), store, cfg, out_dir, CPU)
    return cfg, store, out_dir, summarize(out_dir, cfg)


def test_outputs(evaluated):
    _, _, out_dir, _ = evaluated
    images = read_table(out_dir / "images.csv")
    components = read_table(out_dir / "components.csv")
    assert len(images) == len(ITEMS) * CONFIGS
    assert len(components) == 3 * CONFIGS
    assert sorted(components.loc[components["config"] == "full@0", "stratum"]) == [0, 0, 3]
    for name in ("histograms.npz", "meta.json", "summary.csv", "summary_categories.csv", "summary_strata.csv",
                 "bootstrap.csv", "localization.csv", "summary_localization.csv", "summary_coverage.csv",
                 "hypotheses.csv"):
        assert (out_dir / name).exists()


def test_zoom_raises_small_defect_scores(evaluated):
    _, _, out_dir, _ = evaluated
    components = read_table(out_dir / "components.csv").set_index(["image_id", "config"])
    small = "toy/squares/bad/a"
    assert components.loc[(small, "topk@1"), "score_at_hit"] > components.loc[(small, "full@0"), "score_at_hit"] + 2
    for image_id in components.index.get_level_values(0).unique():
        assert components.loc[(image_id, "full@0"), "covered_frac"] == 0
        assert components.loc[(image_id, "all@16"), "covered_frac"] == pytest.approx(1)
        assert components.loc[(image_id, "oracle@1"), "covered_frac"] == pytest.approx(1)


def test_localization_agrees_with_the_detection_tables(evaluated):
    """The second pass, at the saved thresholds, must see the same detections as the first pass."""
    cfg, _, out_dir, _ = evaluated
    table = read_table(out_dir / "localization.csv")
    main = table[np.isclose(table["fpr"], cfg.evaluation.pixel_fpr)]
    assert len(main) == 3 * CONFIGS
    assert len(table) == 3 * (CONFIGS + 2 * (len(cfg.evaluation.sensitivity_fprs) - 1))  # full and topk@4: every FPR
    assert np.allclose(main["siou"], main["true_px"] / (main["area_px"] + main["false_px"]))
    assert main["grid_siou"].between(0, 1, inclusive="right").all()
    assert main.loc[main["config"] == "full@0", "chance_any"].notna().all()

    components = read_table(out_dir / "components.csv")
    states = load_histograms(out_dir / "histograms.npz")
    threshold = [threshold_at_fpr(states[c][config], cfg.evaluation.pixel_fpr)
                 for c, config in zip(components["category"], components["config"], strict=True)]
    components["any"] = components["max_score"] >= threshold
    components["half"] = components["score_at_hit"] >= threshold
    merged = main.merge(components, on=["image_id", "component", "config"], validate="one_to_one")
    assert ((merged["coverage"] > 0) == merged["any"]).all()
    assert ((merged["coverage"] >= 0.5) == merged["half"]).all()


def test_summary_tables(evaluated):
    _, _, _, tables = evaluated
    summary = tables["summary"].set_index("config")
    assert len(summary) == CONFIGS
    assert summary.loc["full@0", "image_auroc"] == pytest.approx(1.0)
    assert summary.loc["full@0", "native_image_auroc"] == pytest.approx(1.0)
    assert summary.loc["full@0", "n_XS"] == 2 and summary.loc["full@0", "n_L"] == 1
    assert summary.loc["topk@1", "detect_XS"] >= summary.loc["full@0", "detect_XS"]
    assert {"XS", "L", "XS+S", "all"} <= set(tables["summary_strata"]["size_bin"])
    boot = tables["bootstrap"]
    assert {"a", "b", "metric", "delta", "ci_low", "ci_high", "p_le_0"} <= set(boot.columns)
    assert ("topk@1", "full@0") in set(zip(boot["a"], boot["b"], strict=True))


def test_resume_and_deadline(evaluated, tmp_path):
    cfg, store, out_dir, _ = evaluated
    before = (out_dir / "images.csv").read_text()
    assert evaluate_dataset(FailingAdapter(), store, cfg, out_dir, CPU)  # every category is already done
    assert (out_dir / "images.csv").read_text() == before
    fresh = tmp_path / "fresh"
    assert not evaluate_dataset(BlurAdapter(), store, cfg, fresh, CPU, deadline=0.0)
    assert not (fresh / "images.csv").exists()



def test_deadline_leaves_time_for_the_next_category(evaluated, tmp_path):
    cfg, store, out_dir, _ = evaluated
    parts = tmp_path / "parts"
    parts.mkdir()
    for path in (out_dir / "parts").glob("squares*"):
        shutil.copy(path, parts / path.name)
    save_json({**load_json(parts / "squares.json"), "seconds": 3600.0}, parts / "squares.json")  # 15 min per image
    # "wide" has two images, so it needs about 30 min: it must not start with 10 min left.
    assert not evaluate_dataset(FailingAdapter(), store, cfg, tmp_path, CPU, deadline=time.time() + 600)
    assert evaluate_dataset(BlurAdapter(), store, cfg, tmp_path, CPU, deadline=time.time() + 7200)

def test_other_settings_cannot_reuse_saved_results(evaluated):
    cfg, store, out_dir, _ = evaluated
    changed = copy.deepcopy(cfg)
    changed.zoom.lam = 2.0
    with pytest.raises(RuntimeError, match="zoom"):
        evaluate_dataset(BlurAdapter(), store, changed, out_dir, CPU)
    frame = store.frame[store.frame["image_id"] != "toy/wide/good/f"].reset_index(drop=True)
    with pytest.raises(RuntimeError, match="images"):
        evaluate_dataset(BlurAdapter(), ImageStore(frame, store.root), cfg, out_dir, CPU)


class CountingAdapter(BlurAdapter):
    def __init__(self):
        super().__init__()
        self.inputs = 0

    def predict(self, images, regions, sizes=None):
        self.inputs += len(images)
        return super().predict(images, regions, sizes)


def test_full_view_only_mode(tmp_path):
    """No budget and no "all" (gate G1): one encode per image, the full-view rows only."""
    store = ImageStore(write_prepared(tmp_path / "prepared", "toy", ITEMS), tmp_path / "prepared")
    cfg = Config()
    cfg.data.num_workers = 0
    cfg.evaluation.hist_bins = 512
    cfg.evaluation.bootstrap_samples = 20
    cfg.zoom.budgets, cfg.zoom.include_all = [], False
    adapter = CountingAdapter()
    assert evaluate_dataset(adapter, store, cfg, tmp_path / "eval", CPU)
    assert adapter.inputs == len(ITEMS)
    summary = summarize(tmp_path / "eval", cfg)["summary"]
    assert summary["config"].tolist() == ["full@0"]
    assert summary["native_image_auroc"].iat[0] == pytest.approx(1.0)


def test_only_the_selected_windows_are_encoded(tmp_path):
    """The union of the chosen windows is encoded, and the results equal those of the dense run."""
    store = ImageStore(write_prepared(tmp_path / "prepared", "toy", ITEMS), tmp_path / "prepared")
    cfg = Config()
    cfg.data.num_workers = 0
    cfg.evaluation.hist_bins = 512
    cfg.zoom.budgets, cfg.zoom.policies = [4], ["topk"]
    tables = {}
    for dense in (False, True):
        cfg.zoom.include_all = dense
        adapter = CountingAdapter()
        out_dir = tmp_path / f"eval_{dense}"
        assert evaluate_dataset(adapter, store, cfg, out_dir, CPU)
        assert adapter.inputs == len(ITEMS) * (17 if dense else 5)
        assert load_json(out_dir / "meta.json")["encodes_per_image"] == (17 if dense else 5)
        table = read_table(out_dir / "localization.csv")
        tables[dense] = table[table["config"] == "topk@4"].reset_index(drop=True)
    assert np.allclose(tables[False]["siou"], tables[True]["siou"])


def test_refine_reuses_topk_and_matches_online_prediction(tmp_path):
    store = ImageStore(write_prepared(tmp_path, "toy", ITEMS[:4]), tmp_path)
    cfg = Config()
    cfg.data.num_workers = 0
    cfg.evaluation.hist_bins = 512
    cfg.evaluation.bootstrap_samples = 20
    cfg.evaluation.min_regions = 1
    cfg.zoom.budgets, cfg.zoom.policies, cfg.zoom.include_all = [4], ["topk", "refine"], False
    adapter = CountingAdapter()
    out = tmp_path / "eval"
    assert evaluate_dataset(adapter, store, cfg, out, CPU)
    assert adapter.inputs == len(store) * 5
    images = read_table(out / "images.csv").pivot(index="image_id", columns="config", values="windows")
    assert images["topk@4"].equals(images["refine@4"])

    predictions = read_table(out / "localization.csv")
    predicted = predictions[predictions["config"] == "refine@4"]
    hist = load_histograms(out / "histograms.npz")["squares"]["refine@4"]
    assert set(predicted["fpr"]) == set(cfg.evaluation.sensitivity_fprs)
    for i in range(len(store)):
        image = store.load_uint8(i)
        scores = zoom_predict(adapter, image, cfg.zoom, 4, policy="refine")
        mask = store.eval_mask(i).bool()
        for row in predicted[predicted["image_id"] == store.row(i)["image_id"]].itertuples():
            hit = scores >= threshold_at_fpr(hist, row.fpr)
            assert row.true_px == int((hit & mask).sum())
    tests = summarize(out, cfg)["hypotheses"]
    assert "exploratory" in set(tests["hypothesis"])
    timing = measure_latency(adapter, store, cfg, CPU, n_images=1, warmup=0).set_index("config")
    assert timing.loc["refine@4", "encodes"] == timing.loc["topk@4", "encodes"] == 5


@pytest.mark.parametrize("dense", [False, True])
def test_sharpening_controls_share_encodes_and_run_paired_comparisons(tmp_path, dense):
    store = ImageStore(write_prepared(tmp_path, "toy", ITEMS), tmp_path)
    cfg = Config()
    cfg.data.num_workers = 0
    cfg.evaluation.hist_bins = 512
    cfg.evaluation.bootstrap_samples = 20
    cfg.evaluation.min_regions = 1
    cfg.zoom.include_all = dense
    cfg.zoom.baseline_budgets = [4]
    if dense:
        cfg.zoom.policies.extend(["refine", "sharp"])
    else:
        cfg.zoom.policies = ["topk", "refine", "sharp"]
        cfg.zoom.budgets = [4]
    adapter = CountingAdapter()
    out = tmp_path / "eval"
    assert evaluate_dataset(adapter, store, cfg, out, CPU)
    assert adapter.inputs == len(store) * (17 if dense else 5)
    images = read_table(out / "images.csv").pivot(index="image_id", columns="config", values="windows")
    assert images["sharp@0"].isna().all()
    assert images["sharp@4"].equals(images["topk@4"])
    references = {"full@0", "sharp@0", "topk@4", "sharp@4"}
    if dense:
        assert images["sharp@16"].equals(images["all@16"])
        assert images["refine@16"].equals(images["all@16"])
        references.update(["all@16", "sharp@16", "refine@16"])
    tables = summarize(out, cfg)
    contrasts = set(tables["hypotheses"]["contrast"])
    for name in references:
        assert f"sIoU of XS+S: refine@4 - {name}" in contrasts
        assert f"coverage of L: refine@4 - {name}" in contrasts
    timing = measure_latency(adapter, store, cfg, CPU, n_images=1, warmup=0).set_index("config")
    assert timing.index.is_unique
    for name in references:
        assert timing.loc[name, "encodes"] == int(name.split("@")[1]) + 1


def _section_14_config(policies):
    cfg = Config()
    cfg.data.num_workers = 0
    cfg.evaluation.hist_bins = 512
    cfg.evaluation.bootstrap_samples = 20
    cfg.evaluation.min_regions = 1
    cfg.zoom.budgets, cfg.zoom.baseline_budgets, cfg.zoom.include_all = [4], [4], False
    cfg.zoom.policies = policies
    return cfg


def test_shrunken_crops_quadrants_and_three_plus_one(tmp_path):
    """Protocol 14.2: the views of every new configuration, and the same 3 + 1 online and in the evaluation."""
    store = ImageStore(write_prepared(tmp_path / "prepared", "toy", ITEMS), tmp_path / "prepared")
    cfg = _section_14_config(["topk", "random", "topk_low", "random_low", "quad", "explore", "detail"])
    adapter = CountingAdapter()
    out = tmp_path / "eval"
    assert evaluate_dataset(adapter, store, cfg, out, CPU)
    images = read_table(out / "images.csv")
    assert adapter.inputs == round(load_json(out / "meta.json")["encodes_per_image"] * len(ITEMS))
    chosen = {(row.image_id, row.config): [int(w) for w in row.windows.split()]
              for row in images[images["k"] > 0].itertuples()}
    for image_id in images["image_id"].unique():
        topk = chosen[image_id, "topk@4"]
        assert chosen[image_id, "topk_low@4"] == [w + 16 for w in topk]
        assert chosen[image_id, "random_low@4"] == [w + 16 for w in chosen[image_id, "random@4"]]
        assert chosen[image_id, "quad@4"] == [32, 33, 34, 35]
        for policy in ("explore@4", "detail@4"):
            assert len(set(chosen[image_id, policy]) & set(topk)) >= 3

    # Shrunk to the pixels of the full view, the windows lose the 6 px square again.
    components = read_table(out / "components.csv").set_index(["image_id", "config"])
    small = "toy/squares/bad/a"
    assert components.loc[(small, "topk@4"), "score_at_hit"] > components.loc[(small, "topk_low@4"), "score_at_hit"]

    regions = read_table(out / "localization.csv")
    detail = regions[(regions["config"] == "detail@4") & np.isclose(regions["fpr"], cfg.evaluation.pixel_fpr)]
    hists = load_histograms(out / "histograms.npz")
    for i in range(len(store)):
        row = store.row(i)
        if not row["image_label"]:
            continue
        scores = zoom_predict(adapter, store.load_uint8(i), cfg.zoom, 4, policy="detail")
        hit = scores >= threshold_at_fpr(hists[row["category"]]["detail@4"], cfg.evaluation.pixel_fpr)
        mask = store.eval_mask(i).bool()
        for region in detail[detail["image_id"] == row["image_id"]].itertuples():
            assert region.true_px == int((hit & mask).sum())

    timing = measure_latency(adapter, store, cfg, CPU, n_images=1, warmup=0, runs=[("detail", 4), ("quad", 4)])
    assert timing["config"].tolist() == ["detail@4", "quad@4"] and (timing["encodes"] == 5).all()
    assert summarize_latency(timing)["relative_p50"].isna().all()  # no full-view row to compare with


def test_shrunken_crops_are_the_crops_when_the_image_fits_the_input(tmp_path):
    """Protocol 14.8: with every image side at most S, topk_low@4 is topk@4."""
    store = ImageStore(write_prepared(tmp_path / "prepared", "toy", ITEMS[:4]), tmp_path / "prepared")
    cfg = _section_14_config(["topk", "topk_low"])
    assert evaluate_dataset(BlurAdapter(resolution=256), store, cfg, tmp_path / "eval", CPU)
    table = read_table(tmp_path / "eval" / "localization.csv")
    table = table[np.isclose(table["fpr"], cfg.evaluation.pixel_fpr)]
    columns = ["image_id", "component", "true_px", "false_px", "siou"]
    high = table.loc[table["config"] == "topk@4", columns].reset_index(drop=True)
    low = table.loc[table["config"] == "topk_low@4", columns].reset_index(drop=True)
    assert len(high) == 2 and high.equals(low)


def test_shrunken_crops_are_saved_as_views_of_their_own(tmp_path):
    store = ImageStore(write_prepared(tmp_path / "prepared", "toy", ITEMS[:4]), tmp_path / "prepared")
    cfg = _section_14_config(["topk", "topk_low"])
    saved = SavedAdapter(BlurAdapter(), tmp_path / "encodings")
    saved.setup(CPU)
    assert evaluate_dataset(saved, store, cfg, tmp_path / "first", CPU)
    with np.load(saved.root / "toy" / "squares.npz") as data:
        assert len(data["image_id"]) == len(store) * 9  # full view, 4 windows and the same 4 shrunken
    replay = SavedAdapter(BlurAdapter(), tmp_path / "encodings", read_only=True)
    replay.setup(CPU)
    assert evaluate_dataset(replay, store, cfg, tmp_path / "second", CPU)
    assert read_table(tmp_path / "first" / "localization.csv").equals(
        read_table(tmp_path / "second" / "localization.csv"))
    blind = BlurAdapter()
    blind.input_size = None
    with pytest.raises(ValueError, match="input size"):
        evaluate_dataset(blind, store, cfg, tmp_path / "third", CPU)
