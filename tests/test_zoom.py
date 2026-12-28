import numpy as np
import pytest
import torch

from fakes import BlurAdapter, square_image
from sdzs.config import ZoomConfig
from sdzs.geometry import box_iou, window_boxes
from sdzs.methods.base import FULL_REGION, to_logit
from sdzs.zoom import (BLEND_POLICIES, build_views, configurations, detail_scores, encode_full, fuse, fuse_policy,
                       grid_order, hann_window, layout_boxes, low_resolution, quadrant_boxes, random_order, robust_z,
                       run_views, select, window_inputs, window_scores, zoom_predict)


def _views(seed=0, height=96, width=128):
    generator = torch.Generator().manual_seed(seed)
    boxes = window_boxes(height, width, 4, 0.3)
    base = torch.randn(height, width, generator=generator)
    crops = [torch.randn(int(y1 - y0), int(x1 - x0), generator=generator) for x0, y0, x1, y1 in boxes.tolist()]
    return build_views(base, crops, boxes)


def _select(policy, k, scores, boxes, defect=None):
    return select(policy, k, scores=scores, iou=box_iou(boxes), iou_limit=0.15, grid=grid_order(boxes),
                  random_order=random_order(len(boxes), 0, 7), defect=defect)


def test_full_view_and_order_invariance():
    views = _views()
    assert torch.equal(fuse(views, (), 4.0), views.base)
    assert torch.allclose(fuse(views, (1, 6, 11), 4.0), fuse(views, (11, 1, 6), 4.0))
    assert torch.allclose(fuse(views, (2, 9), 4.0, "max"), fuse(views, (9, 2), 4.0, "max"))


def test_fusion_is_a_weighted_average():
    views = _views()
    x0, y0, x1, y1 = views.boxes[5].tolist()
    views.crops[5] = views.base[y0:y1, x0:x1].clone()  # a window agreeing with the full view changes nothing
    assert torch.allclose(fuse(views, (5,), 4.0), views.base, atol=1e-6)
    fused = fuse(views, (0,), 4.0)
    outside = torch.ones_like(views.base, dtype=torch.bool)
    bx0, by0, bx1, by1 = views.boxes[0].tolist()
    outside[by0:by1, bx0:bx1] = False
    assert torch.equal(fused[outside], views.base[outside])
    inside = fused[by0:by1, bx0:bx1]
    low = torch.minimum(views.base[by0:by1, bx0:bx1], views.crops[0])
    high = torch.maximum(views.base[by0:by1, bx0:bx1], views.crops[0])
    assert torch.all(inside >= low - 1e-5) and torch.all(inside <= high + 1e-5)


def test_hann_window_floor_and_peak():
    window = hann_window(10, 20, 0.05)
    assert window.min() >= 0.05
    assert window.max() <= 1.0
    assert window[5, 10] > 0.9


def test_refine_suppresses_a_bridge_between_two_peaks():
    base = torch.full((30, 60), -3.0)
    base[12:15, 25:34] = 1.0
    crop = base[5:25, 10:50].clone()
    crop[7:10, 15:18] = 3.0
    crop[7:10, 21:24] = 3.0
    views = build_views(base, [crop], torch.tensor([[10, 5, 50, 25]]))
    weighted = fuse(views, (0,), 4.0)
    refined = fuse(views, (0,), 4.0, refine_grid=10)
    assert torch.all(refined <= weighted)
    assert torch.all(weighted[12:15, 28:31] > 0)
    assert torch.all(refined[12:15, 28:31] < 0)
    for start in (25, 31):
        assert torch.equal(refined[12:15, start:start + 3], weighted[12:15, start:start + 3])
    assert torch.equal(refined[:5], base[:5])
    views.crops[0] = base[5:25, 10:50] + 1
    assert torch.equal(fuse(views, (0,), 4.0, refine_grid=10), fuse(views, (0,), 4.0))


def test_refine_uses_original_maps_in_overlaps():
    views = _views()
    first = fuse(views, (0, 1), 4.0, refine_grid=12)
    assert torch.equal(first, fuse(views, (1, 0), 4.0, refine_grid=12))
    assert torch.all(first <= fuse(views, (0, 1), 4.0))


def test_sharp_uses_crop_alone_and_full_sharpening_uses_no_crop():
    base = torch.tensor([[-4., -2., -4.], [-5., -4., -5.]])
    crop = torch.tensor([[-6., -3., -7.], [-4., -2., -5.]])
    cfg = ZoomConfig(weight="uniform")
    views = build_views(base, [crop], torch.tensor([[0, 0, 3, 2]]), weight=cfg.weight)
    sharp_full = fuse_policy(views, (), cfg, "sharp", 1)
    assert torch.equal(sharp_full, 2 * base - base.max())
    sharp = fuse_policy(views, (0,), cfg, "sharp", 1)
    assert torch.allclose(sharp, (base + cfg.lam * (2 * crop - crop.max())) / (1 + cfg.lam))
    guided = fuse_policy(views, (0,), cfg, "refine", 1)
    assert torch.all(sharp <= guided)
    assert torch.all(guided <= fuse_policy(views, (0,), cfg, "topk", 1))


def test_policies():
    boxes = window_boxes(400, 400, 4, 0.3)
    scores = torch.arange(16, dtype=torch.float32)  # window 15 scores highest
    windows, fallback = _select("topk", 1, scores, boxes)
    assert windows == (15,) and not fallback
    windows, fallback = _select("topk", 4, scores, boxes)
    assert len(windows) == 4 and not fallback
    iou = box_iou(boxes)
    assert all(iou[a, b] <= 0.15 for a in windows for b in windows if a != b)
    assert _select("all", 16, scores, boxes) == (tuple(range(16)), False)
    windows, fallback = _select("topk", 16, scores, boxes)
    assert windows == tuple(range(16)) and fallback  # 16 windows cannot respect the IoU limit
    assert _select("full", 0, scores, boxes) == ((), False)
    defect = torch.zeros(16, dtype=torch.long)
    defect[3] = 50
    assert _select("oracle", 1, scores, boxes, defect)[0] == (3,)
    assert _select("oracle", 1, scores, boxes, torch.zeros(16, dtype=torch.long))[0] == (15,)
    assert sorted(grid_order(boxes)) == list(range(16))
    assert grid_order(boxes)[0] in (5, 6, 9, 10)  # a central window first
    assert random_order(16, 0, 7) == random_order(16, 0, 7)
    small = set(_select("random", 1, scores, boxes)[0])
    assert small <= set(_select("random", 2, scores, boxes)[0]) <= set(_select("random", 4, scores, boxes)[0])


def test_configurations():
    pilot = configurations(ZoomConfig(baseline_budgets=[4]), 16)
    assert [f"{p}@{k}" for p, k in pilot] == ["full@0", "topk@1", "topk@2", "topk@4", "random@4", "grid@4", "oracle@4",
                                              "all@16"]
    names = [f"{p}@{k}" for p, k in configurations(ZoomConfig(), 16)]
    assert names[0] == "full@0" and names[-1] == "all@16"
    assert len(names) == 1 + 3 * 4 + 1


def test_zoom_recovers_a_small_defect():
    image, _ = square_image(256, 256, (61, 61, 6))
    image = torch.from_numpy(image).permute(2, 0, 1)
    adapter = BlurAdapter()
    cfg = ZoomConfig()
    views, _ = run_views(adapter, image, cfg, 1e-6)
    scores = window_scores(views.base, views.boxes, cfg.window_score_frac)
    assert int(scores.argmax()) in (0, 1, 4, 5)  # the windows that contain the square
    full = zoom_predict(adapter, image, cfg, 0)
    zoomed = zoom_predict(adapter, image, cfg, 1)
    assert zoomed.shape == full.shape == (256, 256)
    assert zoomed[61:67, 61:67].max() > full[61:67, 61:67].max() + 4.0
    assert torch.allclose(zoom_predict(adapter, image, cfg, 16), fuse(views, tuple(range(16)), cfg.lam), atol=1e-4)


# --------------------------------------------------------------------------- section 14


def _line_image():
    """Black 256 x 256 image with a one-pixel white line inside window 0 only (x = 30, y = 10..49)."""
    image = torch.zeros(3, 256, 256, dtype=torch.uint8)
    image[:, 10:50, 30] = 255
    return image


def _select_14(policy, k, scores, boxes, *, order=None, detail=None):
    n = len(scores)
    return select(policy, k, scores=scores, iou=box_iou(boxes[:n]), iou_limit=0.15, grid=grid_order(boxes[:n]),
                  random_order=order or random_order(n, 0, 7), detail=detail)


def test_layout_repeats_the_windows_then_adds_the_quadrants():
    boxes = layout_boxes(250, 333, 4, 0.3)
    windows = window_boxes(250, 333, 4, 0.3)
    assert boxes.shape == (36, 4)
    assert torch.equal(boxes[:16], windows) and torch.equal(boxes[16:32], windows)
    assert torch.equal(boxes[32:], quadrant_boxes(250, 333))
    covered = torch.zeros(250, 333, dtype=torch.long)
    for x0, y0, x1, y1 in boxes[32:].tolist():
        covered[y0:y1, x0:x1] += 1
    assert torch.all(covered == 1)  # the quadrants tile the image


def test_low_resolution_keeps_only_the_pixels_of_the_method_input():
    crop = torch.randint(0, 256, (3, 120, 90), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    small = low_resolution(crop, 600, 450, 100)  # the image is shrunk 6 times in height, 4.5 in width
    assert small.shape == (3, 20, 20) and small.dtype == torch.uint8
    assert low_resolution(crop, 120, 90, 518) is crop  # never enlarged: an image within the input is unchanged
    flat = torch.full((3, 64, 64), 77, dtype=torch.uint8)
    assert torch.all(low_resolution(flat, 640, 640, 64) == 77)


def test_window_inputs_shrink_only_the_second_copy_of_the_windows():
    image = torch.randint(0, 256, (3, 256, 256), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    boxes = layout_boxes(256, 256, 4, 0.3)
    inputs, regions, sizes = window_inputs(image, boxes, [0, 16, 32], 16, 32)
    assert sizes[0] == sizes[1] == (83, 83) and sizes[2] == (128, 128)  # maps keep the size of their box
    assert tuple(inputs[0].shape[1:]) == (83, 83) and tuple(inputs[2].shape[1:]) == (128, 128)
    assert tuple(inputs[1].shape[1:]) == (10, 10)  # 83 px of a 256 px side keep 10 px of a 32 px input
    assert regions[0] == regions[1]
    with pytest.raises(ValueError, match="input size"):
        window_inputs(image, boxes, [16], 16, None)


def test_robust_z_matches_a_direct_computation():
    values = np.random.default_rng(0).normal(size=(7, 6))
    z = robust_z(values, 2)
    for i in range(7):
        for j in range(6):
            block = values[max(0, i - 2):i + 3, max(0, j - 2):j + 3].ravel()  # clipped at the border
            median = np.median(block)
            mad = np.median(np.abs(block - median))
            assert z[i, j] == pytest.approx(max(0.0, (values[i, j] - median) / (mad + 1 / 255)))
    spike = np.zeros((5, 5))
    spike[2, 2] = 1.0
    assert robust_z(spike, 2)[2, 2] == pytest.approx(255.0)
    assert robust_z(spike, 2).sum() == pytest.approx(255.0)


def test_detail_scores_find_the_window_with_fine_structure():
    image = _line_image()
    boxes = layout_boxes(256, 256, 4, 0.3)
    scores = detail_scores(image, boxes, list(range(16)), 32, 32)
    assert scores[0] > 0
    assert torch.all(scores[1:] == 0)  # flat windows lose nothing when shrunk
    assert torch.equal(detail_scores(image, boxes, [3, 0], 32, 32), scores[[3, 0]])


def test_three_plus_one_policies():
    boxes = layout_boxes(256, 256, 4, 0.3)
    scores = torch.zeros(16)
    scores[[15, 10, 5, 3]] = torch.tensor([4.0, 3.0, 2.0, 1.0])
    # After 15, 10 and 5 the windows that touch none of them on a side are 0, 2, 3, 7, 8, 12 and 13.
    assert _select_14("topk", 4, scores, boxes) == ((3, 5, 10, 15), False)
    order = [1, 6, 12, 0, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15]
    assert _select_14("explore", 4, scores, boxes, order=order) == ((5, 10, 12, 15), False)
    line = _line_image()
    detail = lambda windows: detail_scores(line, boxes, windows, 32, 32)  # noqa: E731
    assert _select_14("detail", 4, scores, boxes, detail=detail) == ((0, 5, 10, 15), False)
    assert _select_14("detail", 1, scores, boxes, detail=detail) == ((0,), False)
    flat = torch.zeros(3, 256, 256, dtype=torch.uint8)
    nothing = lambda windows: detail_scores(flat, boxes, windows, 32, 32)  # noqa: E731
    assert _select_14("detail", 4, scores, boxes, detail=nothing) == ((3, 5, 10, 15), False)  # topk's fourth
    with pytest.raises(ValueError, match="scorer"):
        _select_14("detail", 4, scores, boxes)


def test_shrunken_and_quadrant_views_use_their_own_indices():
    boxes = layout_boxes(256, 256, 4, 0.3)
    scores = torch.arange(16, dtype=torch.float32)
    topk, _ = _select_14("topk", 4, scores, boxes)
    random, _ = _select_14("random", 4, scores, boxes)
    assert _select_14("topk_low", 4, scores, boxes) == (tuple(w + 16 for w in topk), False)
    assert _select_14("random_low", 4, scores, boxes) == (tuple(w + 16 for w in random), False)
    assert _select_14("quad", 4, scores, boxes) == ((32, 33, 34, 35), False)
    with pytest.raises(ValueError, match="four"):
        _select_14("quad", 2, scores, boxes)


def test_blend_is_a_uniform_share_of_the_sharpening():
    views = _views()
    cfg = ZoomConfig()
    plain = fuse_policy(views, (0, 5), cfg, "topk", 12)
    sharp = fuse_policy(views, (0, 5), cfg, "sharp", 12)
    for name, alpha in BLEND_POLICIES.items():
        assert torch.allclose(fuse_policy(views, (0, 5), cfg, name, 12), plain + alpha * (sharp - plain))
    views.base = torch.zeros_like(views.base)  # a flat full view closes the gate of adaptive@4
    adaptive = fuse_policy(views, (0, 5), cfg, "adaptive", 12)
    assert torch.allclose(adaptive, fuse_policy(views, (0, 5), cfg, "blend25", 12))


def test_online_quadrants_and_detail():
    image, _ = square_image(256, 256, (61, 61, 6))
    image = torch.from_numpy(image).permute(2, 0, 1)
    adapter = BlurAdapter()
    cfg = ZoomConfig()
    quad = zoom_predict(adapter, image, cfg, 4, policy="quad")
    boxes = layout_boxes(256, 256, 4, 0.3)
    base, _ = encode_full(adapter, image, 1e-6)
    maps = [to_logit(adapter.predict([image[:, y0:y1, x0:x1]], [FULL_REGION]).maps[0], "prob")
            for x0, y0, x1, y1 in boxes[32:].tolist()]  # quadrants at full resolution
    views = build_views(base, maps, boxes, cfg.weight, cfg.hann_floor, [32, 33, 34, 35])
    assert torch.allclose(quad, fuse(views, (32, 33, 34, 35), cfg.lam, cfg.mode), atol=1e-5)
    assert zoom_predict(adapter, image, cfg, 4, policy="detail").shape == (256, 256)
    with pytest.raises(ValueError, match="online"):
        zoom_predict(adapter, image, cfg, 4, policy="topk_low")
