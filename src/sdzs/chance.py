"""Chance level of touching a region (protocol section 13).

A larger region is easier to touch by accident. The chance level of a region is the rate
at which the same shape, placed on maps without a defect, is detected by the same rule.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy import ndimage


def placed_coverage(predicted: np.ndarray, patch: np.ndarray, corners: Iterable[tuple[int, int]]) -> np.ndarray:
    """Share of ``patch`` (boolean shape) that is predicted, at each ``(top, left)`` corner."""
    height, width = patch.shape
    return np.array([predicted[top:top + height, left:left + width][patch].mean() for top, left in corners])


def region_chance(labels: np.ndarray, count: int, alarms: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Chance rates (any pixel, at least half) of each region, placed on the maps of normal images.

    A region keeps its shape in pixels and its relative position; maps too small for it are skipped.
    """
    height, width = labels.shape
    rates = np.full((count, 2), np.nan)
    for i, box in enumerate(ndimage.find_objects(labels, max_label=count)):
        patch = labels[box] == i + 1
        coverage = []
        for alarm in alarms:
            room = alarm.shape[0] - patch.shape[0], alarm.shape[1] - patch.shape[1]
            if min(room) >= 0:
                corner = (min(round(box[0].start * alarm.shape[0] / height), room[0]),
                          min(round(box[1].start * alarm.shape[1] / width), room[1]))
                coverage.append(placed_coverage(alarm, patch, [corner])[0])
        if coverage:
            rates[i] = np.mean(np.array(coverage) > 0), np.mean(np.array(coverage) >= 0.5)
    return rates[:, 0], rates[:, 1]


def adjust(observed: float, null: float, unstable_above: float = 0.9) -> dict[str, float | bool]:
    """Excess over chance, and the excess normalized by the room above chance.

    Negative values are kept. The normalized rate divides by ``1 - null``, so it is
    flagged as unstable when chance alone already gives ``unstable_above`` or more.
    """
    room = 1.0 - null
    return {"observed": observed, "null": null, "excess": observed - null,
            "adjusted": (observed - null) / room if room > 0 else float("nan"), "stable": null < unstable_above}
