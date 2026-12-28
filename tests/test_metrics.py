import numpy as np
import pytest
import torch
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score

from sdzs.metrics import (PixelHistogram, aupro, image_auroc, merge_states, pixel_ap, pixel_auroc, threshold_at_fpr,
                          weighted_auroc)

BINS, LO, HI = 64, -4.0, 4.0
WIDTH = (HI - LO) / BINS
integrate = getattr(np, "trapezoid", None) or np.trapz


def _images(seed=0, n=6, size=40):
    """Images with components of 2-50 pixels; scores sit exactly at bin centres, so the
    histogram metrics equal the exact ones."""
    rng = np.random.default_rng(seed)
    images = []
    for i in range(n):
        mask = np.zeros((size, size), dtype=bool)
        if i % 2:
            mask[5:5 + 2 * i, 7:7 + i] = True
            mask[30:33, 30:33] = True
        labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
        bins = np.clip(rng.normal(BINS / 2, 10, size=mask.shape).round() + 12 * mask, 0, BINS - 1)
        images.append((LO + (bins + 0.5) * WIDTH, labels, count))
    return images


def _histogram(images, strata_of=lambda area: 0, n_strata=1):
    hist = PixelHistogram(BINS, LO, HI, n_strata)
    for scores, labels, count in images:
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        strata = np.array([0] + [strata_of(sizes[c]) for c in range(1, count + 1)])
        flat_labels, sizes = torch.tensor(labels.ravel()).long(), torch.tensor(sizes)
        # regions = standard components here, so overall and stratified metrics share one reference
        hist.update(torch.tensor(scores.ravel()), flat_labels, sizes, torch.tensor(strata).long(), flat_labels, sizes)
    return hist.state()


def _reference_aupro(images, limit=0.3, keep=lambda size: True):
    """Brute-force PRO curve over bin edges, integrated to ``limit`` and normalized."""
    normal = np.concatenate([s[lab == 0] for s, lab, _ in images])
    regions = [s[lab == c] for s, lab, n in images for c in range(1, n + 1) if keep((lab == c).sum())]
    fprs, pros = [0.0], [0.0]
    for edge in LO + WIDTH * np.arange(BINS - 1, -1, -1):
        fprs.append((normal >= edge).mean())
        pros.append(np.mean([(r >= edge).mean() for r in regions]))
    fprs, pros = np.array(fprs), np.array(pros)
    keep_n = np.searchsorted(fprs, limit, side="right")
    x, y = fprs[:keep_n], pros[:keep_n]
    if keep_n < len(fprs) and x[-1] < limit:
        y_end = np.interp(limit, fprs[keep_n - 1:keep_n + 1], pros[keep_n - 1:keep_n + 1])
        x, y = np.append(x, limit), np.append(y, y_end)
    return integrate(y, x) / limit


def test_pixel_metrics_match_sklearn():
    images = _images()
    state = _histogram(images)
    scores = np.concatenate([s.ravel() for s, _, _ in images])
    labels = np.concatenate([(lab > 0).ravel() for _, lab, _ in images])
    assert pixel_auroc(state) == pytest.approx(roc_auc_score(labels, scores), abs=1e-9)
    assert pixel_ap(state) == pytest.approx(average_precision_score(labels, scores), abs=1e-9)


def test_aupro_matches_reference():
    images = _images(seed=1)
    assert aupro(_histogram(images), 0.3) == pytest.approx(_reference_aupro(images), abs=1e-9)


def test_stratified_metrics_keep_only_their_components():
    images = _images(seed=2)
    small = lambda size: size < 12  # noqa: E731
    state = _histogram(images, strata_of=lambda size: 0 if small(size) else 1, n_strata=2)
    assert state["n_components"].sum() == sum(n for _, _, n in images)
    assert aupro(state, 0.3, stratum=0) == pytest.approx(_reference_aupro(images, keep=small), abs=1e-9)
    scores = np.concatenate([s.ravel() for s, _, _ in images])
    in_small = np.concatenate([np.isin(lab, [c for c in range(1, n + 1) if small((lab == c).sum())]).ravel()
                               for _, lab, n in images])
    normal = np.concatenate([(lab == 0).ravel() for _, lab, _ in images])
    keep = in_small | normal
    assert pixel_ap(state, stratum=0) == pytest.approx(average_precision_score(in_small[keep], scores[keep]), abs=1e-9)
    merged = merge_states([state, state])
    assert pixel_ap(merged, stratum=0) == pytest.approx(pixel_ap(state, stratum=0), abs=1e-9)


def test_threshold_at_fpr():
    state = _histogram(_images(seed=3))
    threshold = threshold_at_fpr(state, 0.01)
    normal = state["normal"]
    edges = LO + WIDTH * np.arange(BINS)
    above = np.array([normal[i:].sum() for i in range(BINS)]) / normal.sum()
    index = int(np.argmin(np.abs(edges - threshold)))
    assert above[index] <= 0.01
    assert index == 0 or above[index - 1] > 0.01  # the next lower edge would exceed the FPR


def test_weighted_auroc():
    rng = np.random.default_rng(4)
    labels = rng.integers(0, 2, 50)
    scores = rng.normal(size=50).round(1) + labels  # ties included
    assert weighted_auroc(labels, scores, np.ones(50))[0] == pytest.approx(roc_auc_score(labels, scores))
    counts = rng.integers(0, 3, 50)
    repeated = np.repeat(np.arange(50), counts)
    expected = roc_auc_score(labels[repeated], scores[repeated])
    assert weighted_auroc(labels, scores, counts[None])[0] == pytest.approx(expected)
    assert image_auroc(labels, scores) == pytest.approx(roc_auc_score(labels, scores))
    assert np.isnan(image_auroc(np.zeros(5), np.arange(5)))


def test_overall_aupro_uses_standard_components():
    """Regions merge two components; the overall AUPRO must still weigh them separately."""
    scores = np.full(10, LO + 30.5 * WIDTH)  # normal pixels: one middle bin
    scores[1] = LO + 60.5 * WIDTH  # the first component sits above every normal pixel
    scores[3:6] = LO + 0.5 * WIDTH  # the second one below them all
    regions = np.array([0, 1, 0, 1, 1, 1, 0, 0, 0, 0])  # one region of 4 pixels
    components = np.array([0, 1, 0, 2, 2, 2, 0, 0, 0, 0])  # two components: 1 and 3 pixels
    hist = PixelHistogram(BINS, LO, HI, 1)
    hist.update(torch.tensor(scores.ravel()), torch.tensor(regions), torch.tensor([6, 4]), torch.tensor([0, 0]),
                torch.tensor(components), torch.tensor([6, 1, 3]))
    state = hist.state()
    assert state["n_std"][0] == 2 and state["n_components"][0] == 1
    # PRO stays flat for FPR in [0, 1): one of two components found (0.5) vs a quarter of the one region
    assert aupro(state, 0.3) == pytest.approx(0.5, abs=1e-9)
    assert aupro(state, 0.3, stratum=0) == pytest.approx(0.25, abs=1e-9)
