"""Defect regions and their size strata (protocol section 4).

A defect region is a group of 8-connected components of a ground-truth mask that touch
after a square dilation by ``merge`` pixels, i.e. pieces separated by at most ``2 * merge``
background pixels form one region. This joins annotation fragments (a thin crack drawn
as a dotted line, loose pixels along an outline) without merging separate defects.
Its size is its pixel count relative to the image. With the default edges
``(0.001, 0.005, 0.02)`` the strata are XS < 0.1% <= S < 0.5% <= M < 2% <= L.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import ndimage

DEFAULT_NAMES = ("XS", "S", "M", "L")
EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


def defect_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Standard 8-connected components (used for the overall AUPRO, as in published work)."""
    labels, count = ndimage.label(mask, structure=EIGHT_CONNECTED)
    return labels.astype(np.int32), int(count)


def defect_regions(mask: np.ndarray, merge: int) -> tuple[np.ndarray, int]:
    """Region labels (int32, 0 = normal, regions numbered 1..n) and the region count."""
    components, count = defect_components(mask)
    if merge <= 0 or count <= 1:
        return components, count
    grown, _ = ndimage.label(ndimage.binary_dilation(mask, structure=EIGHT_CONNECTED, iterations=merge),
                             structure=EIGHT_CONNECTED)
    present = np.unique(grown[mask])
    lookup = np.zeros(int(grown.max()) + 1, dtype=np.int32)
    lookup[present] = np.arange(1, len(present) + 1, dtype=np.int32)
    labels = np.zeros(mask.shape, dtype=np.int32)
    labels[mask] = lookup[grown[mask]]
    return labels, len(present)


def region_sizes(mask: np.ndarray, merge: int) -> np.ndarray:
    """Pixel count of every defect region, in label order."""
    labels, count = defect_regions(mask, merge)
    return np.bincount(labels.ravel(), minlength=count + 1)[1:].astype(np.int64)


def size_bin_names(edges: Sequence[float]) -> list[str]:
    if len(edges) + 1 == len(DEFAULT_NAMES):
        return list(DEFAULT_NAMES)
    return [f"b{i}" for i in range(len(edges) + 1)]


def size_bin_labels(edges: Sequence[float]) -> list[str]:
    """Readable labels such as ``XS (<0.1%)`` or ``S (0.1-0.5%)``."""
    names = size_bin_names(edges)
    bounds = [f"<{edges[0]:.1%}"]
    bounds += [f"{lo:.1%}-{hi:.1%}" for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    bounds.append(f">={edges[-1]:.1%}")
    return [f"{name} ({bound})" for name, bound in zip(names, bounds, strict=True)]


def size_bin_index(area_fraction: float | np.ndarray, edges: Sequence[float]) -> np.ndarray | int:
    """Stratum index of one or many relative areas (an area equal to an edge goes up)."""
    index = np.searchsorted(np.asarray(edges, dtype=float), area_fraction, side="right")
    return int(index) if np.ndim(index) == 0 else index
