"""Image- and pixel-level metrics, overall and by defect size stratum.

Pixel metrics stream over images with a fixed logit histogram per category, so a whole
category of masks never has to sit in memory. Defect pixels are also split by the size
stratum of their component (see :mod:`sdzs.sizes`):

* Pixel AUROC and Pixel AP from per-bin defect/normal counts. The size-stratified Pixel AP
  of a stratum uses its defect pixels as positives and all normal pixels as negatives.
* AUPRO up to ``FPR = 0.3`` (normalized by 0.3). Each defect pixel of component ``c``
  carries weight ``1 / |c|``; PRO at a threshold is the sum of weights above it divided by
  the number of components, FPR is computed over all normal pixels. The overall AUPRO
  uses standard 8-connected components, as in published work; the stratified AUPRO of a
  stratum uses only its defect regions (merged components, see :mod:`sdzs.sizes`).
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


class PixelHistogram:
    def __init__(self, bins: int, lo: float, hi: float, n_strata: int, device: torch.device | str = "cpu"):
        self.bins, self.lo, self.hi, self.n_strata = bins, float(lo), float(hi), n_strata
        self.normal = torch.zeros(bins, dtype=torch.float64, device=device)
        self.defect = torch.zeros(n_strata, bins, dtype=torch.float64, device=device)
        self.pro = torch.zeros(n_strata, bins, dtype=torch.float64, device=device)
        self.n_components = torch.zeros(n_strata, dtype=torch.float64, device=device)
        self.pro_std = torch.zeros(bins, dtype=torch.float64, device=device)
        self.n_std = torch.zeros(1, dtype=torch.float64, device=device)

    def bin_index(self, scores: torch.Tensor) -> torch.Tensor:
        scaled = (scores.float().clamp(self.lo, self.hi) - self.lo) * (self.bins / (self.hi - self.lo))
        return scaled.long().clamp_(0, self.bins - 1)

    def update(self, scores: torch.Tensor, labels: torch.Tensor, sizes: torch.Tensor, strata: torch.Tensor,
               std_labels: torch.Tensor, std_sizes: torch.Tensor) -> None:
        """Add one image (all tensors flat or per-label, on the histogram's device).

        ``labels`` holds defect-region ids (0 = normal), ``sizes[r] = |r|`` and
        ``strata[r]`` the size stratum of region ``r`` (entry 0 unused). ``std_labels`` and
        ``std_sizes`` describe the standard 8-connected components of the same mask.
        """
        idx = self.bin_index(scores)
        is_defect = labels > 0
        self.normal += torch.bincount(idx[~is_defect], minlength=self.bins).double()
        if not is_defect.any():
            return
        region = labels[is_defect]
        flat = strata[region] * self.bins + idx[is_defect]
        total = self.n_strata * self.bins
        self.defect += torch.bincount(flat, minlength=total).double().view(self.n_strata, self.bins)
        weights = (1.0 / sizes.double().clamp_min(1))[region]
        self.pro += torch.bincount(flat, weights=weights, minlength=total).view(self.n_strata, self.bins)
        self.n_components += torch.bincount(strata[1:], minlength=self.n_strata).double()
        std_weights = (1.0 / std_sizes.double().clamp_min(1))[std_labels[is_defect]]
        self.pro_std += torch.bincount(idx[is_defect], weights=std_weights, minlength=self.bins)
        self.n_std += std_sizes.numel() - 1

    def state(self) -> dict:
        return {
            "bins": self.bins, "lo": self.lo, "hi": self.hi,
            "normal": self.normal.cpu().numpy(), "defect": self.defect.cpu().numpy(),
            "pro": self.pro.cpu().numpy(), "n_components": self.n_components.cpu().numpy(),
            "pro_std": self.pro_std.cpu().numpy(), "n_std": self.n_std.cpu().numpy(),
        }


def merge_states(states: list[dict]) -> dict:
    out = dict(states[0])
    for key in ("normal", "defect", "pro", "n_components", "pro_std", "n_std"):
        out[key] = np.sum([s[key] for s in states], axis=0)
    return out


def _defect_curves(state: dict, stratum: int | None) -> tuple[np.ndarray, np.ndarray, float]:
    """Defect counts, PRO weights and component count: one stratum's regions, or (``None``)
    all defect pixels with the standard components."""
    if stratum is None:
        return state["defect"].sum(0), state["pro_std"], float(state["n_std"].sum())
    return state["defect"][stratum], state["pro"][stratum], float(state["n_components"][stratum])


def pixel_ap(state: dict, stratum: int | None = None) -> float:
    defect, _, _ = _defect_curves(state, stratum)
    tp, fp = np.cumsum(defect[::-1]), np.cumsum(state["normal"][::-1])
    positives = tp[-1]
    if positives == 0:
        return float("nan")
    predicted = tp + fp
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = tp / positives
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))


def pixel_auroc(state: dict, stratum: int | None = None) -> float:
    """Trapezoidal ROC area (ties inside a bin count as half, like average ranks)."""
    defect, _, _ = _defect_curves(state, stratum)
    positives, negatives = defect.sum(), state["normal"].sum()
    if positives == 0 or negatives == 0:
        return float("nan")
    tpr = np.concatenate([[0.0], np.cumsum(defect[::-1]) / positives])
    fpr = np.concatenate([[0.0], np.cumsum(state["normal"][::-1]) / negatives])
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))


def aupro(state: dict, fpr_limit: float = 0.3, stratum: int | None = None) -> float:
    _, pro_weights, n_components = _defect_curves(state, stratum)
    normal_total = state["normal"].sum()
    if n_components == 0 or normal_total == 0:
        return float("nan")
    fpr = np.concatenate([[0.0], np.cumsum(state["normal"][::-1]) / normal_total])
    pro = np.concatenate([[0.0], np.cumsum(pro_weights[::-1]) / n_components])
    n_keep = int(np.searchsorted(fpr, fpr_limit, side="right"))
    x, y = fpr[:n_keep], pro[:n_keep]
    if n_keep < len(fpr) and x[-1] < fpr_limit:
        x0, x1, y0, y1 = fpr[n_keep - 1], fpr[n_keep], pro[n_keep - 1], pro[n_keep]
        y_limit = y0 + (y1 - y0) * (fpr_limit - x0) / (x1 - x0)
        x, y = np.append(x, fpr_limit), np.append(y, y_limit)
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0) / fpr_limit)


def aupro_threshold_sweep(state: dict, *, probability: bool, fpr_limit: float = 0.3, steps: int = 200) -> float:
    """AUPRO integrated like ``cal_pro_score`` of the released AnomalyCLIP and VisualAD code.

    That code sweeps ``steps`` equal steps between the lowest and highest score of a category,
    keeps the points below ``fpr_limit`` and rescales their FPR to [0, 1]. Use it only to compare
    with published tables; :func:`aupro` integrates the exact curve. ``probability``: the method
    scores in [0, 1], so the steps are equal in probability and not in the histogram's logits.
    """
    centres = state["lo"] + (np.arange(state["bins"]) + 0.5) * (state["hi"] - state["lo"]) / state["bins"]
    values = 1.0 / (1.0 + np.exp(-centres)) if probability else centres
    occupied = np.flatnonzero(state["normal"] + state["defect"].sum(0))
    n_components, normal_total = float(state["n_std"].sum()), state["normal"].sum()
    if n_components == 0 or normal_total == 0 or occupied[0] == occupied[-1]:
        return float("nan")
    low, high = values[occupied[0]], values[occupied[-1]]
    first_above = np.searchsorted(values, np.arange(low, high, (high - low) / steps), side="right")

    def share_above(weights: np.ndarray, total: float) -> np.ndarray:
        return np.append(np.cumsum(weights[::-1])[::-1], 0.0)[first_above] / total

    fpr, pro = share_above(state["normal"], normal_total), share_above(state["pro_std"], n_components)
    kept = fpr < fpr_limit
    fpr, pro = fpr[kept][::-1], pro[kept][::-1]  # ascending FPR
    if len(fpr) < 2 or fpr[-1] == fpr[0]:
        return float("nan")
    fpr = (fpr - fpr[0]) / (fpr[-1] - fpr[0])
    return float(np.sum(np.diff(fpr) * (pro[1:] + pro[:-1]) / 2.0))


def threshold_at_fpr(state: dict, fpr: float) -> float:
    """Lowest bin edge whose share of normal pixels at or above it stays <= ``fpr``."""
    normal = state["normal"]
    above = np.cumsum(normal[::-1]) / max(normal.sum(), 1.0)
    n_ok = int(np.searchsorted(above, fpr, side="right"))
    if n_ok == 0:
        return float(state["hi"])
    lower_bin = state["bins"] - n_ok
    return float(state["lo"] + lower_bin * (state["hi"] - state["lo"]) / state["bins"])


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def image_ap(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels)
    if labels.max() == 0:
        return float("nan")
    return float(average_precision_score(labels, scores))


def weighted_auroc(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """AUROC under each row of ``weights`` (``(B, n)`` bootstrap counts); ties count one half.

    A row of ones gives the ordinary AUROC; integer weights equal repeating each sample.
    """
    labels = np.asarray(labels).astype(bool)
    _, group = np.unique(np.asarray(scores), return_inverse=True)
    group = group.reshape(-1)
    onehot = np.zeros((len(group), int(group.max()) + 1))
    onehot[np.arange(len(group)), group] = 1.0
    weights = np.atleast_2d(weights)
    pos = (weights * labels) @ onehot  # (B, groups), scores ascending
    neg = (weights * ~labels) @ onehot
    below = np.cumsum(neg, axis=1) - neg
    numerator = (pos * (below + 0.5 * neg)).sum(axis=1)
    denominator = pos.sum(axis=1) * neg.sum(axis=1)
    return np.divide(numerator, denominator, out=np.full(len(weights), np.nan), where=denominator > 0)
