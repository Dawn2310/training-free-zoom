"""How tightly a thresholded map outlines each defect region (protocol section 13).

For region ``G_i`` and the union ``P_i`` of the predicted 8-connected components that
touch it, with ``TP = |P_i & G_i|`` and ``FP = |P_i outside every defect|``:

* coverage ``C = TP / |G_i|`` and local precision ``TP / (TP + FP)``;
* over-segmentation ratio ``OSR = FP / |G_i|``;
* adjusted IoU ``sIoU = TP / (|G_i| + FP) = C / (1 + OSR)``, as in SegmentMeIfYouCan
  (Chan et al., 2021): pixels of other defects are never counted as false positives.

A missed region has coverage 0 and sIoU 0; its precision and OSR are undefined (NaN).

:func:`grid_reference` gives the best sIoU of a map that is constant on the cells of a
coarse feature grid: the part of a low sIoU that follows from the size of a defect
relative to the grid. Interpolated maps can exceed it; it is a reference, not a bound.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

from .sizes import EIGHT_CONNECTED


def region_localization(predicted: np.ndarray, labels: np.ndarray, count: int) -> pd.DataFrame:
    """One row per region ``1..count`` of ``labels`` for the boolean map ``predicted``."""
    components, n_predicted = ndimage.label(predicted, structure=EIGHT_CONNECTED)
    overlap = predicted & (labels > 0)
    area = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    tp = np.bincount(labels[overlap], minlength=count + 1)[1:]
    outside = np.bincount(components[predicted & (labels == 0)], minlength=n_predicted + 1)

    # distinct (region, predicted component) pairs that overlap
    pairs = np.unique((labels[overlap].astype(np.int64) - 1) * (n_predicted + 1) + components[overlap])
    region, component = pairs // (n_predicted + 1), pairs % (n_predicted + 1)
    fp = np.bincount(region, weights=outside[component], minlength=count)
    touching = np.bincount(region, minlength=count)
    _, column = np.unique(component, return_inverse=True)
    touches = np.zeros((count, int(column.max()) + 1 if len(column) else 0), dtype=np.int64)
    touches[region, column] = 1
    hit = tp > 0
    merged = ((touches @ touches.T) > 0).sum(axis=1) - hit  # other regions sharing a predicted component

    return pd.DataFrame({
        "component": np.arange(1, count + 1), "area_px": area, "true_px": tp, "false_px": fp.astype(np.int64),
        "coverage": tp / area, "local_precision": np.where(hit, tp / np.maximum(tp + fp, 1), np.nan),
        "osr": np.where(hit, fp / area, np.nan), "siou": tp / (area + fp),
        "predicted_components": touching, "merged_regions": merged})


def grid_reference(labels: np.ndarray, count: int, patches: int) -> np.ndarray:
    """Best sIoU of each region ``1..count`` over all unions of cells of a ``patches x patches`` grid."""
    height, width = labels.shape
    cells = patches ** 2
    cell = (np.arange(height) * patches // height)[:, None] * patches + np.arange(width) * patches // width
    background = np.bincount(cell[labels == 0], minlength=cells)
    defect = labels > 0
    pairs, inside = np.unique((labels[defect].astype(np.int64) - 1) * cells + cell[defect], return_counts=True)
    region, outside = pairs // cells, background[pairs % cells]
    area = np.bincount(region, weights=inside, minlength=count)
    # the best union takes the cells in decreasing order of defect pixels per background pixel
    order = np.lexsort((-inside / np.maximum(outside, 1e-9), region))
    best = np.zeros(count)
    for members in np.split(order, np.flatnonzero(np.diff(region[order])) + 1):
        if len(members):
            i = region[members[0]]
            best[i] = (np.cumsum(inside[members]) / (area[i] + np.cumsum(outside[members]))).max()
    return best
