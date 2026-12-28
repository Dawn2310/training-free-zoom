import numpy as np
import pytest
import torch

from sdzs.geometry import box_iou, downsample_mask_any, fit_longest_side, window_axis_bounds, window_boxes
from sdzs.sizes import defect_regions, region_sizes, size_bin_index, size_bin_labels, size_bin_names


def test_fit_longest_side_only_shrinks():
    assert fit_longest_side(700, 1024, 2048) == (700, 1024)
    assert fit_longest_side(2048, 2448, 2048) == (1713, 2048)


def test_window_axis_bounds_cover_unit_interval():
    bounds = window_axis_bounds(4, 0.3)
    assert bounds[0][0] == 0.0
    assert bounds[-1][1] == pytest.approx(1.0)
    assert bounds[0][1] - bounds[0][0] == pytest.approx(1 / 3.1)


@pytest.mark.parametrize("height,width", [(256, 256), (700, 1024), (1713, 2048), (37, 53)])
def test_window_boxes_tile_the_image(height, width):
    boxes = window_boxes(height, width, 4, 0.3)
    assert boxes.shape == (16, 4)
    covered = torch.zeros(height, width, dtype=torch.bool)
    for x0, y0, x1, y1 in boxes.tolist():
        assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
        covered[y0:y1, x0:x1] = True
    assert covered.all()


def test_iou_limit_excludes_side_neighbours_only():
    iou = box_iou(window_boxes(1000, 1000, 4, 0.3))
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] > 0.15  # horizontal neighbour
    assert iou[0, 4] > 0.15  # vertical neighbour
    assert iou[0, 5] < 0.15  # diagonal neighbour
    assert iou[0, 2] == 0.0


def test_downsample_mask_any_keeps_single_pixels():
    mask = torch.zeros(2448, 2048, dtype=torch.bool)
    mask[1000, 777] = True
    small = downsample_mask_any(mask, (2048, 1713))
    assert small.shape == (2048, 1713)
    assert small.sum() >= 1


def test_size_bins():
    edges = [0.001, 0.005, 0.02]
    assert size_bin_names(edges) == ["XS", "S", "M", "L"]
    assert size_bin_labels(edges)[0] == "XS (<0.1%)"
    assert size_bin_index(0.0005, edges) == 0
    assert size_bin_index(0.001, edges) == 1  # an area equal to an edge goes up
    assert size_bin_index(0.3, edges) == 3
    assert list(size_bin_index([0.0001, 0.004, 0.01, 0.5], edges)) == [0, 1, 2, 3]


def test_defect_regions_merge_small_gaps_only():
    mask = np.zeros((12, 40), dtype=bool)
    mask[5, 0:3] = True
    mask[5, 5:8] = True  # gap of 2 pixels: same region
    mask[5, 11:14] = True  # gap of 3 pixels: a separate region
    mask[0, 20:40:3] = True  # dotted line, gaps of 2: one region
    labels, count = defect_regions(mask, merge=1)
    assert count == 3
    assert labels[5, 0] == labels[5, 6] != labels[5, 12]
    assert len(set(labels[0, 20:40:3].tolist())) == 1
    assert (labels > 0).sum() == mask.sum()  # dilation only groups; region pixels stay the mask's
    assert sorted(region_sizes(mask, merge=1).tolist()) == [3, 6, 7]
    assert defect_regions(mask, merge=0)[1] == 10  # no merging: plain 8-connected components
