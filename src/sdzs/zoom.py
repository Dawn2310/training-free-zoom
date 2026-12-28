"""Training-free zoom plug-in (protocol sections 7 and 14).

1. The method runs on the full image; its map becomes the base logits ``z0``.
2. Each of the ``grid x grid`` windows is scored by the mean of its top full-view logits.
3. A policy picks ``K`` windows (IoU <= limit inside a set, except for ``all``).
4. The method runs on each crop, cut from the prepared image at full resolution.
5. Fusion: ``z = (z0 + lam * sum_v a_v z_v) / (1 + lam * sum_v a_v)``, with Hann weights
   ``a_v`` inside window ``v`` and 0 outside. The result does not depend on window order.

Policies:

* ``topk``, ``random``, ``grid``, ``all`` (dense tiling reference) and ``oracle`` (windows
  covering the most defect pixels; uses the mask, analysis only);
* other fusions of the ``topk`` windows: ``sharp`` (direct sharpening), ``refine`` (guided
  sharpening), ``protect``, ``adaptive``, ``asymmetric`` (section 13.12) and ``blend*``
  (uniform sharpening, section 14);
* ``topk_low`` and ``random_low`` (section 14): the windows of ``topk`` and ``random``, each
  crop first shrunk to the size it has in the method's input, so it holds no pixel detail
  the full view lacks;
* ``quad``: the four quadrants of the image;
* ``explore`` and ``detail``: the first ``K - 1`` windows of ``topk``, then one window
  taken at random or the one that lost the most detail in the full view.

Window indices (:func:`layout_boxes`): ``0 .. n-1`` are the ``n = grid x grid`` windows,
``n .. 2n-1`` the same boxes encoded from shrunken crops, ``2n .. 2n+3`` the quadrants.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import maximum_filter
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .config import ZoomConfig
from .geometry import box_iou, round_half_up, window_boxes
from .methods.base import FULL_REGION, Adapter, normalized_region, to_logit

CONTRAST_POLICIES = ("sharp", "refine")
FUSION_POLICIES = ("protect", "adaptive", "asymmetric")  # the three formulas locked in 13.12
BLEND_POLICIES = {"blend05": 0.05, "blend10": 0.10, "blend15": 0.15, "blend20": 0.20, "blend25": 0.25}
GRID_POLICIES = CONTRAST_POLICIES + FUSION_POLICIES + tuple(BLEND_POLICIES)
LOW_POLICIES = {"topk_low": "topk", "random_low": "random"}  # policy -> the policy whose windows it shrinks
PLUS_ONE_POLICIES = ("explore", "detail")
QUAD = "quad"
POLICIES = ("topk", "random", "grid", "oracle", "all", *LOW_POLICIES, QUAD, *PLUS_ONE_POLICIES, *GRID_POLICIES)
ONLINE_POLICIES = ("topk", QUAD, "detail", *GRID_POLICIES)

Scorer = Callable[[list[int]], torch.Tensor]  # detail scores of candidate windows


@dataclass
class ZoomViews:
    base: torch.Tensor  # (H, W) full-view logits at the prepared image size
    boxes: torch.Tensor  # (V, 4) long, x0 y0 x1 y1 (end-exclusive)
    crops: dict[int, torch.Tensor]  # logit map (y1 - y0, x1 - x0) of each encoded window
    weights: dict[int, torch.Tensor]  # their spatial fusion weights a_v, same shapes as crops


def hann_window(height: int, width: int, floor: float, device: torch.device | str = "cpu") -> torch.Tensor:
    v = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
    u = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
    window = torch.sin(math.pi * v)[:, None] ** 2 * torch.sin(math.pi * u)[None, :] ** 2
    return window.clamp_min(floor)


def build_views(base: torch.Tensor, crop_maps: list[torch.Tensor], boxes: torch.Tensor, weight: str = "hann",
                hann_floor: float = 0.05, windows: list[int] | None = None) -> ZoomViews:
    """``crop_maps[i]`` is the map of window ``windows[i]`` (default: every window, in order)."""
    boxes = boxes.cpu().long()
    windows = list(range(len(boxes))) if windows is None else windows
    crops, weights = {}, {}
    for window, crop in zip(windows, crop_maps, strict=True):
        x0, y0, x1, y1 = boxes[window].tolist()
        if tuple(crop.shape) != (y1 - y0, x1 - x0):
            raise ValueError(f"Window map {tuple(crop.shape)} does not match its box {(y1 - y0, x1 - x0)}")
        if weight == "hann":
            weights[window] = hann_window(y1 - y0, x1 - x0, hann_floor, crop.device)
        elif weight == "uniform":
            weights[window] = torch.ones_like(crop, dtype=torch.float32)
        else:
            raise ValueError(f"Unknown fusion weight: {weight}")
        crops[window] = crop.float()
    return ZoomViews(base.float(), boxes, crops, weights)


def _peak(scores: torch.Tensor, radius_y: int, radius_x: int) -> torch.Tensor:
    """Clipped rectangular maximum. Use a linear-time filter for large CPU kernels."""
    if scores.device.type == "cpu" and not scores.requires_grad and scores.dtype == torch.float32:
        size = (2 * radius_y + 1, 2 * radius_x + 1)
        return torch.from_numpy(maximum_filter(scores.numpy(), size=size, mode="nearest"))
    peak = F.max_pool2d(scores[None], (1, 2 * radius_x + 1), stride=1, padding=(0, radius_x))
    peak = F.max_pool2d(peak, (2 * radius_y + 1, 1), stride=1, padding=(radius_y, 0))
    return peak[0]


def _peak_drop(scores: torch.Tensor, radius_y: int, radius_x: int) -> torch.Tensor:
    return _peak(scores, radius_y, radius_x) - scores


def fuse(views: ZoomViews, selected: tuple[int, ...] | list[int], lam: float, mode: str = "weighted",
         *, refine_grid: int | None = None, sharpen_only: bool = False) -> torch.Tensor:
    """Fuse logits. Direct sharpening removes the whole peak drop, guided only its excess."""
    out = views.base.clone()
    if sharpen_only and refine_grid is None:
        raise ValueError("Direct sharpening requires a feature grid")
    if refine_grid is not None:
        if refine_grid <= 0 or mode != "weighted":
            raise ValueError("refine requires weighted fusion and a positive feature grid")
        height, width = views.base.shape
        radius_y = max(1, round(height / refine_grid))
        radius_x = max(1, round(width / refine_grid))
        if sharpen_only and not selected:
            return out - _peak_drop(out, radius_y, radius_x)
    if not selected:
        return out
    if mode == "weighted":
        denominator = torch.ones_like(out)
        for w in sorted(selected):
            x0, y0, x1, y1 = views.boxes[w].tolist()
            a = lam * views.weights[w]
            crop = views.crops[w]
            if refine_grid is not None:
                drop = _peak_drop(crop, radius_y, radius_x)
                if not sharpen_only:
                    # Match neighbourhoods, clipping both at the very same crop boundary.
                    base = views.base[y0:y1, x0:x1]
                    drop = (drop - _peak_drop(base, radius_y, radius_x)).clamp_min(0)
                crop = crop - drop
            out[y0:y1, x0:x1] += a * crop
            denominator[y0:y1, x0:x1] += a
        return out / denominator
    if mode == "max":
        for w in sorted(selected):
            x0, y0, x1, y1 = views.boxes[w].tolist()
            out[y0:y1, x0:x1] = torch.maximum(out[y0:y1, x0:x1], views.crops[w])
        return out
    raise ValueError(f"Unknown fusion mode: {mode}")


def fuse_policy(views: ZoomViews, windows: tuple[int, ...] | list[int], cfg: ZoomConfig, policy: str,
                feature_grid: int | None) -> torch.Tensor:
    """Apply the same fusion in online prediction and both evaluation passes."""
    if policy not in GRID_POLICIES:
        return fuse(views, windows, cfg.lam, cfg.mode)
    if not feature_grid or cfg.mode != "weighted":
        raise ValueError(f"{policy} requires weighted fusion and a known feature grid")
    if policy in CONTRAST_POLICIES:
        return fuse(views, windows, cfg.lam, cfg.mode, refine_grid=feature_grid, sharpen_only=policy == "sharp")
    if policy in BLEND_POLICIES:  # section 14: adaptive@4 without its gate, at several strengths
        plain = fuse(views, windows, cfg.lam, cfg.mode)
        return plain + BLEND_POLICIES[policy] * (fuse_policy(views, windows, cfg, "sharp", feature_grid) - plain)

    # Section 13.12. The opening estimates broad support using only full-view logits.
    base = views.base
    radii = [max(1, round(side / feature_grid)) for side in base.shape]
    broad = _peak(-_peak(-base, *radii), *radii)
    if policy == "protect":
        return torch.maximum(broad, fuse_policy(views, windows, cfg, "sharp", feature_grid))
    plain = fuse(views, windows, cfg.lam, cfg.mode)
    mean = base.mean()
    span = base.max() - mean
    gate = torch.where(span > 0, ((broad - mean) / span).clamp(0, 1), 0.0)
    if policy == "adaptive":
        sharp = fuse_policy(views, windows, cfg, "sharp", feature_grid)
        return plain + 0.25 * (1 - gate) * (sharp - plain)
    return plain + 0.5 * gate * (base - plain).clamp_min(0)


def topk_mean(values: torch.Tensor, frac: float) -> torch.Tensor:
    """Mean of the top ``frac`` fraction of the values (at least one)."""
    flat = values.reshape(-1).float()
    k = max(1, math.ceil(frac * flat.numel()))
    return flat.topk(k, sorted=False).values.mean()


def window_scores(base: torch.Tensor, boxes: torch.Tensor, frac: float) -> torch.Tensor:
    return torch.stack([topk_mean(base[y0:y1, x0:x1], frac) for x0, y0, x1, y1 in boxes.tolist()])


def defect_counts(labels: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Defect pixels inside each window (``labels > 0`` marks defects)."""
    return torch.stack([(labels[y0:y1, x0:x1] > 0).sum() for x0, y0, x1, y1 in boxes.tolist()])


def grid_order(boxes: torch.Tensor) -> list[int]:
    """Window closest to the image centre first, then farthest-point order on window centres."""
    b = boxes.double()
    centres = torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], dim=1)
    image_centre = torch.stack([b[:, 2].max() / 2, b[:, 3].max() / 2])
    first = int(torch.argmin(((centres - image_centre) ** 2).sum(1)))
    order = [first]
    remaining = [i for i in range(len(boxes)) if i != first]
    while remaining:
        dist = torch.cdist(centres[remaining], centres[order]).min(1).values
        best = remaining[int(torch.argmax(dist))]  # argmax returns the first maximum: lowest index wins ties
        order.append(best)
        remaining.remove(best)
    return order


# --------------------------------------------------------------------------- layout and section 14 inputs


def quadrant_boxes(height: int, width: int) -> torch.Tensor:
    """The four quadrants ``(4, 4)`` in row-major order; together they cover the image."""
    ym, xm = round_half_up(height / 2), round_half_up(width / 2)
    return torch.tensor([[0, 0, xm, ym], [xm, 0, width, ym], [0, ym, xm, height], [xm, ym, width, height]],
                        dtype=torch.long)


def layout_boxes(height: int, width: int, grid: int, overlap: float) -> torch.Tensor:
    """Every box a view can use: the windows, the same windows for shrunken crops, then the quadrants."""
    windows = window_boxes(height, width, grid, overlap)
    return torch.cat([windows, windows, quadrant_boxes(height, width)])


def low_resolution(crop: torch.Tensor, height: int, width: int, size: int) -> torch.Tensor:
    """A crop of an ``height x width`` image reduced to the pixels it keeps in the method's ``size x size`` input.

    Same resize as the input itself (bicubic with antialias, on uint8); never enlarges
    (protocol 14.2). The detector then resizes it to ``size x size`` like any crop.
    """
    h, w = crop.shape[1:]
    target = (max(1, min(h, round_half_up(h * size / height))), max(1, min(w, round_half_up(w * size / width))))
    if target == (h, w):
        return crop
    return TF.resize(crop, list(target), InterpolationMode.BICUBIC, antialias=True)


def _detector_input(crop: torch.Tensor, size: int) -> torch.Tensor:
    """RGB in [0, 1] as the method receives it, before its normalization."""
    return TF.resize(crop, [size, size], InterpolationMode.BICUBIC, antialias=True).float() / 255.0


def robust_z(values: np.ndarray, radius: int, floor: float = 1 / 255) -> np.ndarray:
    """``max(0, (x - median) / (MAD + floor))`` over the square neighbourhood of each cell, clipped at the border.

    The median of an even number of values is the mean of the two middle ones.
    """
    side = 2 * radius + 1
    padded = np.pad(values.astype(np.float64), radius, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (side, side)).reshape(*values.shape, side * side)
    median = np.nanmedian(windows, axis=-1)
    mad = np.nanmedian(np.abs(windows - median[..., None]), axis=-1)
    return np.maximum(0.0, (values - median) / (mad + floor))


def detail_scores(image: torch.Tensor, boxes: torch.Tensor, windows: list[int], size: int, cells: int,
                  frac: float = 0.01, radius: int = 2) -> torch.Tensor:
    """Detail each window loses when the image is shrunk to the method's input (protocol 14.2, 3 + 1).

    Per window: mean absolute RGB difference between the crop and its shrunken version, both
    as the method receives them; mean per cell of the ``cells x cells`` feature grid; robust
    local z-score; mean of the top ``frac`` cells. Uses the image alone.
    """
    _, height, width = image.shape
    scores = []
    for window in windows:
        x0, y0, x1, y1 = boxes[window].tolist()
        crop = image[:, y0:y1, x0:x1]
        lost = (_detector_input(crop, size) - _detector_input(low_resolution(crop, height, width, size), size))
        per_cell = F.adaptive_avg_pool2d(lost.abs().mean(0)[None, None], cells)[0, 0]
        z = robust_z(per_cell.double().cpu().numpy(), radius)
        scores.append(topk_mean(torch.from_numpy(z), frac))
    return torch.stack(scores) if scores else torch.zeros(0)


def detail_scorer(image: torch.Tensor, boxes: torch.Tensor, adapter: Adapter) -> Scorer:
    if not adapter.input_size or not adapter.feature_grid:
        raise ValueError(f"{adapter.name}: the detail policy needs the method's input size and feature grid")
    return lambda windows: detail_scores(image, boxes, windows, adapter.input_size, adapter.feature_grid)


# --------------------------------------------------------------------------- selection


def _greedy(order: list[int], iou: torch.Tensor, k: int, limit: float) -> tuple[list[int], bool]:
    """Windows of ``order`` in the order they are chosen; see :func:`greedy_under_iou`."""
    chosen: list[int] = []
    for w in order:
        if len(chosen) == k:
            return chosen, False
        if all(float(iou[w, c]) <= limit + 1e-12 for c in chosen):
            chosen.append(w)
    if len(chosen) == k:
        return chosen, False
    for w in order:
        if len(chosen) == k:
            break
        if w not in chosen:
            chosen.append(w)
    return chosen, True


def greedy_under_iou(order: list[int], iou: torch.Tensor, k: int, limit: float) -> tuple[tuple[int, ...], bool]:
    """First ``k`` windows of ``order`` that keep every pairwise IoU <= ``limit``.

    If fewer than ``k`` fit, the set is completed in ``order`` ignoring the limit and the
    fallback flag is set.
    """
    chosen, fallback = _greedy(order, iou, k, limit)
    return tuple(sorted(chosen)), fallback


def _plus_one(policy: str, k: int, score_order: list[int], iou: torch.Tensor, limit: float,
              random_order: list[int], detail: Scorer | None) -> tuple[tuple[int, ...], bool]:
    """The first ``k - 1`` windows of ``topk`` in the order they were chosen, then one explored window."""
    first, fallback = _greedy(score_order, iou, k - 1, limit)
    candidates = [w for w in range(len(score_order))
                  if w not in first and all(float(iou[w, c]) <= limit + 1e-12 for c in first)]
    if not candidates:  # complete like greedy_under_iou
        return greedy_under_iou(score_order, iou, k, limit)
    fourth = next(w for w in score_order if w in candidates)  # what topk takes next
    if policy == "explore":
        pick = next(w for w in random_order if w in candidates)
    else:
        if detail is None:
            raise ValueError("The detail policy needs a detail scorer (the image)")
        values = detail(candidates)
        # argmax returns the first maximum; candidates are in index order, so the lowest index wins ties.
        pick = candidates[int(torch.argmax(values))] if float(values.max()) > 0 else fourth
    return tuple(sorted([*first, pick])), fallback


def select(policy: str, k: int, *, scores: torch.Tensor, iou: torch.Tensor, iou_limit: float, grid: list[int],
           random_order: list[int], defect: torch.Tensor | None = None,
           detail: Scorer | None = None) -> tuple[tuple[int, ...], bool]:
    """Window set of one policy, as indices of :func:`layout_boxes`; ties break on the lower window index.

    ``scores``, ``iou``, ``grid``, ``random_order`` and ``defect`` describe the ``n`` windows.
    """
    n = len(scores)
    if policy == "full" or k == 0:
        return (), False
    if policy == QUAD:
        if k != 4:
            raise ValueError("quad has exactly four views")
        return tuple(range(2 * n, 2 * n + 4)), False
    if policy in LOW_POLICIES:
        windows, fallback = select(LOW_POLICIES[policy], k, scores=scores, iou=iou, iou_limit=iou_limit, grid=grid,
                                   random_order=random_order)
        return tuple(w + n for w in windows), fallback
    if policy == "all" or (policy in CONTRAST_POLICIES and k == n):
        return tuple(range(n)), False
    score_order = sorted(range(n), key=lambda w: (-float(scores[w]), w))
    if policy in PLUS_ONE_POLICIES:
        return _plus_one(policy, min(k, n), score_order, iou, iou_limit, random_order, detail)
    if policy in ("topk", *GRID_POLICIES):
        order = score_order
    elif policy == "random":
        order = list(random_order)
    elif policy == "grid":
        order = list(grid)
    elif policy == "oracle":
        if defect is not None and int(defect.sum()) > 0:
            order = sorted(range(n), key=lambda w: (-int(defect[w]), -float(scores[w]), w))
        else:
            order = score_order
    else:
        raise ValueError(f"Unknown policy {policy!r}; expected one of {POLICIES}")
    return greedy_under_iou(order, iou, min(k, n), iou_limit)


def configurations(cfg: ZoomConfig, num_windows: int) -> list[tuple[str, int]]:
    configs = [("full", 0)]
    compared = cfg.budgets if cfg.baseline_budgets is None else cfg.baseline_budgets
    configs += [(policy, k) for k in sorted(cfg.budgets) for policy in cfg.policies
                if policy == "topk" or k in compared]
    if cfg.include_all:
        configs.append(("all", num_windows))
    if "sharp" in cfg.policies:
        configs.append(("sharp", 0))
        if cfg.include_all:
            configs.extend((p, num_windows) for p in CONTRAST_POLICIES if p in cfg.policies)
    return list(dict.fromkeys(configs))


def config_name(policy: str, k: int) -> str:
    return f"{policy}@{k}"


# --------------------------------------------------------------------------- encoding


def _predict_logits(adapter: Adapter, inputs: list[torch.Tensor], regions: list, sizes: list[tuple[int, int]] | None,
                    eps: float) -> tuple[list[torch.Tensor], torch.Tensor]:
    prediction = adapter.predict(inputs, regions, sizes)
    return [to_logit(m, adapter.score_space, eps) for m in prediction.maps], prediction.image_scores


def encode_full(adapter: Adapter, image: torch.Tensor, eps: float) -> tuple[torch.Tensor, float]:
    """Full-view logits and the method-native image score."""
    maps, image_scores = _predict_logits(adapter, [image], [FULL_REGION], None, eps)
    if tuple(maps[0].shape) != tuple(image.shape[1:]):
        raise ValueError(f"{adapter.name}: full-view map {tuple(maps[0].shape)} != image {tuple(image.shape[1:])}")
    return maps[0], float(image_scores[0])


def window_inputs(image: torch.Tensor, boxes: torch.Tensor, windows: list[int], num_windows: int,
                  input_size: int | None) -> tuple[list[torch.Tensor], list, list[tuple[int, int]]]:
    """Crops, regions and map sizes of ``windows``; indices ``num_windows .. 2 num_windows - 1`` are shrunken."""
    _, height, width = image.shape
    inputs, regions, sizes = [], [], []
    for window in windows:
        box = boxes[window].tolist()
        x0, y0, x1, y1 = box
        crop = image[:, y0:y1, x0:x1]
        if num_windows <= window < 2 * num_windows:
            if not input_size:
                raise ValueError("Shrunken crops need the method's input size")
            crop = low_resolution(crop, height, width, input_size)
        inputs.append(crop)
        regions.append(normalized_region(box, height, width))
        sizes.append((y1 - y0, x1 - x0))
    return inputs, regions, sizes


def encode_windows(adapter: Adapter, image: torch.Tensor, base: torch.Tensor, boxes: torch.Tensor,
                   windows: list[int], cfg: ZoomConfig, eps: float) -> ZoomViews:
    """Views for fusion in which only ``windows`` (indices of ``boxes``) were encoded."""
    maps = []
    if windows:
        inputs, regions, sizes = window_inputs(image, boxes, windows, cfg.grid ** 2, adapter.input_size)
        maps = _predict_logits(adapter, inputs, regions, sizes, eps)[0]
    return build_views(base, maps, boxes, cfg.weight, cfg.hann_floor, windows)


def run_views(adapter: Adapter, image: torch.Tensor, cfg: ZoomConfig, eps: float) -> tuple[ZoomViews, float]:
    """The full view and every window, with the method-native image score of the full view."""
    boxes = window_boxes(image.shape[1], image.shape[2], cfg.grid, cfg.overlap)
    base, native_score = encode_full(adapter, image, eps)
    return encode_windows(adapter, image, base, boxes, list(range(len(boxes))), cfg, eps), native_score


@torch.no_grad()
def zoom_predict(adapter: Adapter, image: torch.Tensor, cfg: ZoomConfig, k: int, eps: float = 1e-6,
                 *, policy: str = "topk") -> torch.Tensor:
    """Online inference: top-k (or 3 + 1, quadrants) and optional direct or guided sharpening.

    ``k`` at least the number of windows encodes them all, without scoring or selecting windows.
    The detail scores of ``detail`` are part of the timed work.
    """
    if policy not in ONLINE_POLICIES:
        raise ValueError(f"Unsupported online policy: {policy}")
    base, _ = encode_full(adapter, image, eps)
    if k == 0:
        if policy != "sharp":
            return base
        views = build_views(base, [], torch.empty((0, 4), dtype=torch.long))
        return fuse_policy(views, (), cfg, policy, adapter.feature_grid)
    n = cfg.grid ** 2
    boxes = layout_boxes(image.shape[1], image.shape[2], cfg.grid, cfg.overlap)
    if k >= n:  # every window, as all@16 in the evaluation: nothing to score or select
        windows = tuple(range(n))
    else:
        scores = window_scores(base, boxes[:n], cfg.window_score_frac).cpu()
        detail = detail_scorer(image, boxes, adapter) if policy == "detail" else None
        windows, _ = select(policy, k, scores=scores, iou=box_iou(boxes[:n]), iou_limit=cfg.iou_limit, grid=[],
                            random_order=[], detail=detail)
    views = encode_windows(adapter, image, base, boxes, list(windows), cfg, eps)
    return fuse_policy(views, windows, cfg, policy, adapter.feature_grid)


def random_order(num_windows: int, seed: int, index: int) -> list[int]:
    """Per-image random window order, shared by every budget so random sets are nested."""
    return np.random.default_rng([seed, index]).permutation(num_windows).tolist()
