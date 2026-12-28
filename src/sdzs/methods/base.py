"""Common interface of the benchmarked zero-shot methods.

An adapter wraps one method's official code and checkpoint. It receives RGB uint8 images
of any size (the full image or a zoom crop) and returns one anomaly map per input, at
that input's own height and width, after the method's own post-processing (for example
its Gaussian smoothing). Resizing to the method's input resolution and back is the
adapter's job, so the zoom plug-in never needs to know a method's preprocessing.

Trained methods load the checkpoint of the auxiliary dataset that matches the target
(protocol section 5: VisA-trained for MVTec AD, MVTec-trained for every other dataset);
``set_category`` receives the dataset name for that purpose.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import torch

SCORE_SPACES = ("prob", "logit")
FULL_REGION = (0.0, 0.0, 1.0, 1.0)

# Where an input sits in the full image: (x0, y0, x1, y1) as fractions of its width/height.
Region = tuple[float, float, float, float]


@dataclass
class Prediction:
    maps: list[torch.Tensor]  # one float (h, w) map per input image, same size as that input
    image_scores: torch.Tensor  # (n,) method-native image scores, higher = more anomalous


class Adapter(ABC):
    name: str = "adapter"
    score_space: str = "prob"  # "prob": maps in [0, 1]; "logit": real-valued, fused as is
    # Set by the pipeline before ``setup``: where the authors' code is fetched (local disk)
    # and a persistent cache for downloaded weights (Drive on Colab).
    code_root: Path = Path("third_party")
    cache_root: Path = Path("cache")
    feature_grid: int | None = None  # patches per side of the method's feature map, if it has one
    input_size: int | None = None  # side of the square input every view is resized to, if the method has one

    def setup(self, device: torch.device) -> None:
        """Load weights on ``device``; called once before the first prediction."""
        self.device = device

    def set_category(self, dataset: str, category: str) -> None:  # noqa: B027 - optional hook
        """Called before the images of each category (checkpoint choice, class-name prompts)."""

    def fingerprint(self) -> dict:
        """Everything about the method that changes its maps; stored with the results."""
        return {"adapter": self.name, "score_space": self.score_space}

    def set_image(self, image_id: str) -> None:  # noqa: B027 - optional hook
        """Called before the views of each image (see :mod:`sdzs.methods.saved`)."""

    def flush(self) -> None:  # noqa: B027 - optional hook
        """Called when every view of a category was predicted."""

    @abstractmethod
    def predict(self, images: list[torch.Tensor], regions: list[Region],
                sizes: list[tuple[int, int]] | None = None) -> Prediction:
        """Anomaly maps of ``images`` (uint8 ``(3, h, w)`` on the adapter's device; sizes may differ).

        ``regions[i]`` locates ``images[i]`` in the full image (``FULL_REGION`` for the full
        view). Most methods ignore it; a method that compares an input with other test
        images (MuSc) needs it to compare a crop only with the same region of the others.
        ``sizes[i]`` is the ``(h, w)`` of the map of ``images[i]``, its own size by default; a
        shrunken crop (protocol 14.2) gets its map at the size of its window.
        """


class GridAdapter(Adapter):
    """A method whose map is a fixed rendering (upsampling, smoothing) of a small score grid.

    The grids are small enough to keep, and ``render`` needs no network, so every later
    analysis of the same views can run without a GPU.
    """

    @abstractmethod
    def encode(self, images: list[torch.Tensor], regions: list[Region]) -> tuple[torch.Tensor, torch.Tensor]:
        """Float score grids ``(n, g, g)`` and image scores ``(n,)``."""

    @abstractmethod
    def render(self, grids: torch.Tensor, sizes: list[tuple[int, int]]) -> list[torch.Tensor]:
        """The method's maps, one ``(h, w)`` map per grid."""

    def predict(self, images: list[torch.Tensor], regions: list[Region],
                sizes: list[tuple[int, int]] | None = None) -> Prediction:
        grids, scores = self.encode(images, regions)
        return Prediction(self.render(grids, sizes or input_sizes(images)), scores)


def input_sizes(images: list[torch.Tensor]) -> list[tuple[int, int]]:
    return [tuple(image.shape[1:]) for image in images]


def normalized_region(box: list[int] | tuple[int, ...], height: int, width: int) -> Region:
    x0, y0, x1, y1 = box
    return x0 / width, y0 / height, x1 / width, y1 / height


def to_logit(score_map: torch.Tensor, space: str, eps: float = 1e-6) -> torch.Tensor:
    """Bring a method's map to the logit scale used by fusion and the histograms."""
    if space == "logit":
        return score_map.float()
    if space == "prob":
        p = score_map.float().clamp(eps, 1.0 - eps)
        return torch.log(p) - torch.log1p(-p)
    raise ValueError(f"Unknown score space {space!r}; expected one of {SCORE_SPACES}")
