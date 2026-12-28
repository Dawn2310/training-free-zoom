"""Paper tables and figures: per-category gains, sIoU by size and policy, replayed zoom examples (CPU)."""

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from fakes import BlurAdapter, write_prepared
from sdzs import paper_figures
from sdzs.config import Config
from sdzs.data.store import ImageStore
from sdzs.evaluate import evaluate_dataset, read_table
from sdzs.hypotheses import _in_group, _macro
from sdzs.methods.saved import SavedAdapter

CPU = torch.device("cpu")
SIOU = {"a": (0.20, 0.40), "b": (0.30, 0.35), "c": (0.10, 0.90)}  # category -> full@0, topk@4 sIoU
IMAGES = {"a": 12, "b": 12, "c": 4}  # c has too few regions to be eligible


def regions(strata=(0,), configs=("full@0", "topk@4")):
    """One region per image and stratum; Top-4 gains 0.01 more on each later image of a category."""
    rng = np.random.default_rng(0)
    rows = []
    for category, count in IMAGES.items():
        for i in range(count):
            for stratum in strata:
                noise = rng.normal(0, 0.02)
                for c, config in enumerate(configs):
                    siou = SIOU[category][min(c, 1)] + noise + 0.01 * i * (config == "topk@4")
                    rows.append({"category": category, "image_id": f"{category}/{i}", "component": stratum + 1,
                                 "stratum": stratum, "config": config, "fpr": 0.01, "coverage": 0.5 + siou / 2,
                                 "siou": siou})
    return pd.DataFrame(rows)


def test_per_category_gains_and_their_macro():
    table = regions()
    gains = paper_figures.category_gains(table, samples=200).set_index("category")
    assert gains.index.tolist() == ["a", "b", "all"]  # c is not eligible
    at = table[table["config"] == "topk@4"]
    for category in ("a", "b"):
        mine = table[table["category"] == category]
        expected = mine.loc[mine["config"] == "topk@4", "siou"].mean() - mine.loc[mine["config"] == "full@0",
                                                                                   "siou"].mean()
        assert gains.loc[category, "delta"] == pytest.approx(expected)
        assert gains.loc[category, "ci_low"] <= gains.loc[category, "delta"] <= gains.loc[category, "ci_high"]
        assert gains.loc[category, "regions"] == 12
    macro = _macro(at, "siou", 10)[0] - _macro(table[table["config"] == "full@0"], "siou", 10)[0]
    assert gains.loc["all", "delta"] == pytest.approx(macro)
    assert gains.loc["all", "regions"] == 24 and gains.loc["all", "hit_topk"] == 1.0

    named = paper_figures.category_gains(table, samples=200).assign(detector="AnomalyCLIP", dataset="mpdd")
    summary = paper_figures.gain_summary(named).iloc[0]
    assert summary["categories"] == 2 and summary["positive"] == 2 and summary["ci_above_zero"] == 2
    text = paper_figures.gain_markdown(named)
    assert "| AnomalyCLIP | MPDD | a | 12 |" in text and "**All eligible (macro)**" in text


def test_size_policy_table_and_figure(tmp_path):
    table = regions(strata=(0, 3), configs=("full@0", "random@4", "topk@4"))
    sizes = paper_figures.size_policy_table(table)
    assert set(sizes["config"]) == {"full@0", "random@4", "topk@4"}  # grid@4 was not evaluated
    row = sizes.set_index(["config", "size"]).loc[("topk@4", "L")]
    assert row["siou"] == pytest.approx(_macro(_in_group(table[table["config"] == "topk@4"], "L"), "siou", 10)[0])
    assert row["categories"] == 2
    assert sizes.set_index(["config", "size"]).loc[("topk@4", "S"), "categories"] == 0
    both = pd.concat([sizes.assign(detector=d, dataset=s) for d in ("AnomalyCLIP", "VisualAD") for s in ("mvtec",
                                                                                                         "mpdd")])
    paper_figures.plot_size_policy(both, tmp_path / "sizes")
    assert (tmp_path / "sizes.png").exists() and (tmp_path / "sizes.pdf").exists()


def test_examples_are_picked_by_a_stated_rule():
    table = regions()
    change = {f"a/{i}": 0.2 + 0.01 * i for i in range(12)} | {f"b/{i}": 0.05 + 0.01 * i for i in range(12)}
    lowest, largest = min(change, key=change.get), max(change, key=change.get)
    assert paper_figures.pick_example(table, 0.0)[0] == lowest
    image_id, value = paper_figures.pick_example(table, 1.0)
    assert image_id == largest and value == pytest.approx(change[largest], abs=1e-9)
    assert not paper_figures.pick_example(table, 0.5)[0].startswith("c/")  # ineligible category


ITEMS = [
    {"category": "squares", "name": "a", "height": 256, "width": 256, "square": (61, 61, 6)},
    {"category": "squares", "name": "b", "height": 256, "width": 256, "square": (150, 180, 10)},
    {"category": "squares", "name": "c", "height": 256, "width": 256, "square": None},
    {"category": "squares", "name": "d", "height": 192, "width": 256, "square": None},
]


def test_replayed_examples_match_the_evaluation(tmp_path):
    store = ImageStore(write_prepared(tmp_path / "prepared", "toy", ITEMS), tmp_path / "prepared")
    cfg = Config()
    cfg.data.num_workers = 0
    cfg.evaluation.hist_bins = 512
    cfg.evaluation.bootstrap_samples = 20
    cfg.zoom.budgets, cfg.zoom.baseline_budgets, cfg.zoom.include_all = [4], [4], False
    cfg.zoom.policies = ["topk"]
    saved = SavedAdapter(BlurAdapter(), tmp_path / "encodings")
    saved.setup(CPU)
    out = tmp_path / "eval"
    assert evaluate_dataset(saved, store, cfg, out, CPU)
    localization = read_table(out / "localization.csv")
    localization = localization[np.isclose(localization["fpr"], cfg.evaluation.pixel_fpr)]
    images = read_table(out / "images.csv").set_index(["image_id", "config"])

    replay = SavedAdapter(BlurAdapter(), tmp_path / "encodings", read_only=True)  # no encoder runs
    replay.setup(CPU)
    examples = []
    for i in range(len(store)):
        row = store.row(i)
        if not row["image_label"]:
            continue
        example = paper_figures.replay(replay, store, i, out, cfg.zoom, cfg.evaluation, title=row["image_id"])
        assert example.windows == [int(w) for w in images.loc[(row["image_id"], "topk@4"), "windows"].split()]
        assert example.small.sum() == (example.labels > 0).sum()  # both squares are XS or S
        mask = store.eval_mask(i).numpy()
        for config, prediction in example.predictions.items():
            region = localization[(localization["image_id"] == row["image_id"]) & (localization["config"] == config)]
            assert int(region["true_px"].iloc[0]) == int((prediction & mask).sum())
        examples.append(example)
    assert examples[0].predictions["topk@4"].sum() > 0
    paper_figures.plot_examples(examples, tmp_path / "examples")
    assert (tmp_path / "examples.png").exists() and (tmp_path / "examples.pdf").exists()
    paper_figures.export_panels(examples[0], tmp_path / "panels")
    assert np.array_equal(np.asarray(Image.open(tmp_path / "panels" / "image.png")), examples[0].image)
    assert {path.stem for path in (tmp_path / "panels").glob("*.png")} == {
        "image", "full_view_map", "prediction_full", "prediction"}


def test_visualad_results_are_found_in_their_own_run(tmp_path):
    cfg = Config()
    cfg.paths.drive_root = str(tmp_path)
    assert paper_figures.output_dir(cfg, "visualad", "mpdd", "validation") is None
    out = cfg.paths.runs / "nb07" / "validation" / "eval" / "visualad" / "mpdd"
    out.mkdir(parents=True)
    (out / "localization.csv").write_text("x\n")
    assert paper_figures.output_dir(cfg, "visualad", "mpdd", "validation") == out
    assert paper_figures.output_dir(cfg, "visualad", "mpdd", "validation", visualad_run="nb07") == out
    other = cfg.paths.runs / "again" / "validation" / "eval" / "visualad" / "mpdd"
    other.mkdir(parents=True)
    (other / "localization.csv").write_text("x\n")
    with pytest.raises(FileNotFoundError, match="Several"):
        paper_figures.output_dir(cfg, "visualad", "mpdd", "validation")
    assert paper_figures.output_dir(cfg, "anomalyclip", "mpdd", "validation") is None
