"""Localization, chance level, simulation and pilot selection, against hand-computed values."""

import numpy as np
import pandas as pd
import pytest

from sdzs.chance import adjust, placed_coverage, region_chance
from sdzs.localization import grid_reference, region_localization
from sdzs.pilot import category_mix, choose_categories
from sdzs.simulation import FRACTIONS, KNOWN_RATE, SHAPES, chance_table, localization_table, shape_mask


def test_region_localization():
    labels = np.zeros((6, 12), dtype=np.int32)
    labels[1, 1:3], labels[1, 5:9], labels[4, 1] = 1, 2, 3
    predicted = np.zeros((6, 12), dtype=bool)
    predicted[1, 1:7] = True  # covers region 1, half of region 2 and the two pixels between them
    predicted[4, 10] = True  # false alarm that touches no region
    table = region_localization(predicted, labels, 3)
    assert table["coverage"].tolist() == [1.0, 0.5, 0.0]
    assert table["false_px"].tolist() == [2, 2, 0]  # pixels of the other region are not false
    assert table["siou"].tolist() == pytest.approx([2 / 4, 2 / 6, 0.0])
    assert table["osr"][:2].tolist() == [1.0, 0.5] and np.isnan(table["osr"][2])
    assert table["merged_regions"].tolist() == [1, 1, 0]
    assert table["predicted_components"].tolist() == [1, 1, 0]


def test_region_localization_without_prediction():
    labels = np.zeros((4, 4), dtype=np.int32)
    labels[0, 0] = 1
    table = region_localization(np.zeros((4, 4), dtype=bool), labels, 1)
    assert table["siou"].tolist() == [0.0] and np.isnan(table["local_precision"][0])


def test_grid_reference():
    labels = np.zeros((8, 8), dtype=np.int32)
    labels[0:4, 0:4] = 1  # exactly one cell of a 2 x 2 grid
    labels[4:6, 4:6] = 2  # a quarter of a cell
    labels[4:8, 1:4], labels[3, 5] = 3, 3  # 12 of the 16 pixels of a cell, and one pixel in another cell
    best = grid_reference(labels, 3, 2)
    assert best.tolist() == pytest.approx([1.0, 4 / 16, 12 / 17])  # the cell with one pixel is left out
    assert grid_reference(labels, 3, 8).tolist() == [1.0, 1.0, 1.0]  # cells of one pixel


def test_region_chance():
    labels = np.zeros((4, 4), dtype=np.int32)
    labels[2:4, 2:4] = 1
    quiet, half, large = np.zeros((4, 4), bool), np.zeros((4, 4), bool), np.zeros((8, 8), bool)
    half[2, 2:4] = True
    large[4, 4] = True  # the region keeps its size and moves to the same relative position
    chance_any, chance_half = region_chance(labels, 1, [quiet, half, large, np.ones((1, 1), bool)])
    assert chance_any.tolist() == pytest.approx([2 / 3]) and chance_half.tolist() == pytest.approx([1 / 3])
    assert np.isnan(region_chance(labels, 1, [])[0]).all()


def test_chance_helpers():
    predicted = np.zeros((4, 4), dtype=bool)
    predicted[0, 0] = True
    patch = np.array([[True, True], [False, True]])
    assert placed_coverage(predicted, patch, [(0, 0), (2, 2)]).tolist() == pytest.approx([1 / 3, 0.0])
    result = adjust(0.9, 0.7)
    assert result["excess"] == pytest.approx(0.2) and result["adjusted"] == pytest.approx(2 / 3) and result["stable"]
    assert adjust(0.1, 0.2)["adjusted"] < 0 and not adjust(1.0, 0.95)["stable"]


@pytest.mark.parametrize("shape", SHAPES)
def test_shapes_have_the_requested_area(shape):
    assert shape_mask(shape, 2000.0, 256).sum() == pytest.approx(2000, rel=0.12)


def test_simulated_errors():
    table = localization_table(side=512)
    assert len(table) == len(SHAPES) * len(FRACTIONS) * table["error"].nunique()
    perfect = table[table["error"] == "perfect"]
    assert (perfect["siou"] == 1).all() and (perfect["osr"] == 0).all()
    hit = table[table["coverage"] > 0]
    assert np.allclose(hit["siou"], hit["coverage"] / (1 + hit["osr"]))
    disk = table[table["shape"] == "disk"].set_index(["error", "size_bin"])["siou"]
    assert disk["dilate 8 px", "XS"] < disk["dilate 8 px", "L"]  # a fixed pixel error hurts small regions more
    assert disk["dilate 10%", "L"] == pytest.approx(1 / 1.44, abs=0.05)


def test_simulated_chance_level():
    table = chance_table(side=256, sigmas=(4.0,), fields=40, placements=10)
    half = table[table["rule"] == "half"].set_index(["detector", "size_bin"])["adjusted"]
    for size_bin in FRACTIONS:
        assert half["no_skill", size_bin] == pytest.approx(0, abs=0.1)
        assert half["known_rate", size_bin] == pytest.approx(KNOWN_RATE, abs=0.15)
    null = table[(table["rule"] == "any") & (table["detector"] == "no_skill")].set_index("size_bin")["null"]
    assert null["XS"] < null["L"]


def test_pilot_categories():
    # category: (normal images, areas of the largest region of each defective image)
    content = {"a": (12, [0.001] * 20), "b": (12, [0.001] * 25), "c": (12, [0.001] * 9 + [0.1] * 11),
               "d": (12, [0.1] * 20), "e": (12, [0.1] * 5), "f": (3, [0.1] * 30)}
    images, regions = [], []
    for category, (normal, areas) in content.items():
        images += [(category, f"{category}/n{i}", 0) for i in range(normal)]
        images += [(category, f"{category}/d{i}", 1) for i in range(len(areas))]
        regions += [(f"{category}/d{i}", area) for i, area in enumerate(areas)]
        regions += [(f"{category}/d{i}", 1e-5) for i in range(len(areas))]  # small satellites do not matter
    mix = category_mix(pd.DataFrame(regions, columns=["image_id", "area_frac"]),
                       pd.DataFrame(images, columns=["category", "image_id", "image_label"]), small_below=0.005)
    assert mix.set_index("category").loc["c", "small_share"] == pytest.approx(0.45)
    # b beats a on the number of defective images; e and f have too few images
    assert choose_categories(mix) == {"small_heavy": "b", "large_heavy": "d", "balanced": "c"}
