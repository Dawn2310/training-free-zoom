"""AnomalyCLIP (Zhou et al., ICLR 2024) on its official code and checkpoints.

Mirrors the official ``test.sh`` / ``test.py`` at the pinned commit:

* OpenAI CLIP ViT-L/14@336px with the learned prompts of ``epoch_15.pth``
  (``n_ctx = 12``, ``t_n_ctx = 4``, ``depth = 9``) and DPAM from block 20 on;
* inputs resized to 518 x 518 (bicubic), CLIP mean/std;
* patch features of block 24 (``--features_list 24``); per layer the map is
  ``(P(abnormal) + 1 - P(normal)) / 2``, layers are combined (the official code sums
  them; the mean used here is the same ranking and stays a probability), then a
  Gaussian of sigma 4 at 518 px, and a bilinear resize to the input size;
* image score: softmax of the global image feature against the normal/abnormal text
  features with temperature 0.07.

The repository names its checkpoints after the *test* set: ``train.sh`` trains
``9_12_4_multiscale`` on VisA (used for MVTec AD) and ``9_12_4_multiscale_visa`` on
MVTec AD (used for every other dataset).
"""

from __future__ import annotations

import urllib.request  # noqa: F401 - the official downloader uses urllib.request after a bare "import urllib"

import torch
import torch.nn.functional as F

from . import register
from .base import GridAdapter, Region
from .common import gaussian_blur, resize_maps, square_batch
from .third_party import ensure_packages, fetch_repo, import_from

REPO = "https://github.com/zqhang/AnomalyCLIP.git"
COMMIT = "3911738c0867544f545a076ad78f3f11d9ecbfdf"  # main, 2025-07-08
CODE = ["AnomalyCLIP_lib/", "prompt_ensemble.py"]
CHECKPOINTS = {  # training set -> checkpoint
    "visa": "checkpoints/9_12_4_multiscale/epoch_15.pth",
    "mvtec": "checkpoints/9_12_4_multiscale_visa/epoch_15.pth",
}
BACKBONE = "ViT-L/14@336px"
PATCH_SIZE = 14
TEMPERATURE = 0.07
# Imported by the official code at import time: the tokenizer needs ftfy and regex;
# AnomalyCLIP_lib/AnomalyCLIP.py imports thop (unused; ultralytics-thop provides the
# module without distutils, gone in Python 3.12+); model_load.py and prompt_ensemble.py
# import pkg_resources, which setuptools 81+ no longer ships.
REQUIREMENTS = {"ftfy": "ftfy", "regex": "regex", "thop": "ultralytics-thop", "pkg_resources": "setuptools<81"}


@register("anomalyclip")
class AnomalyCLIPAdapter(GridAdapter):
    name = "anomalyclip"
    score_space = "prob"

    def __init__(self, image_size: int = 518, features: list[int] | tuple[int, ...] = (24,), dpam_layer: int = 20,
                 sigma: float = 4.0, n_ctx: int = 12, t_n_ctx: int = 4, depth: int = 9, batch_size: int = 8):
        self.image_size = image_size
        self.features = list(features)
        self.dpam_layer = dpam_layer
        self.sigma = sigma
        self.design = {"Prompt_length": n_ctx, "learnabel_text_embedding_depth": depth,
                       "learnabel_text_embedding_length": t_n_ctx}  # key spelling as in the official code
        self.batch_size = batch_size
        self.feature_grid = image_size // PATCH_SIZE
        self.input_size = image_size
        self.trained_on: str | None = None
        self.text: torch.Tensor | None = None

    def fingerprint(self) -> dict:
        return {**super().fingerprint(), "commit": COMMIT, "backbone": BACKBONE, "checkpoints": CHECKPOINTS,
                "image_size": self.image_size, "features": self.features, "dpam_layer": self.dpam_layer,
                "sigma": self.sigma, "design": self.design}

    def setup(self, device: torch.device) -> None:
        super().setup(device)
        ensure_packages(REQUIREMENTS)
        self.repo = fetch_repo(REPO, COMMIT, [*CODE, *CHECKPOINTS.values()], self.code_root / "AnomalyCLIP")
        self.lib, prompts = import_from(self.repo, "AnomalyCLIP_lib", "prompt_ensemble")
        download = self.cache_root / "clip"
        download.mkdir(parents=True, exist_ok=True)
        model, _ = self.lib.load(BACKBONE, device=device, design_details=self.design, download_root=str(download))
        model.eval()
        self.learner = prompts.AnomalyCLIP_PromptLearner(model.to("cpu"), self.design)
        self.model = model.to(device)
        self.model.visual.DAPM_replace(DPAM_layer=self.dpam_layer)

    def set_category(self, dataset: str, category: str) -> None:
        trained_on = "visa" if dataset == "mvtec" else "mvtec"  # protocol section 5
        if trained_on != self.trained_on:
            self._load_prompts(trained_on)

    @torch.no_grad()
    def _load_prompts(self, trained_on: str) -> None:
        state = torch.load(self.repo / CHECKPOINTS[trained_on], map_location="cpu")
        self.learner.load_state_dict(state["prompt_learner"])
        self.learner.to(self.device)
        prompts, tokens, compound = self.learner(cls_id=None)
        text = self.model.encode_text_learn(prompts, tokens, compound).float()
        text = torch.stack(torch.chunk(text, dim=0, chunks=2), dim=1)  # (1, 2, dim): normal, abnormal
        self.text = (text / text.norm(dim=-1, keepdim=True))[0]
        self.trained_on = trained_on

    @torch.no_grad()
    def encode(self, images: list[torch.Tensor], regions: list[Region]) -> tuple[torch.Tensor, torch.Tensor]:
        """Anomaly probability of every patch, averaged over the feature layers."""
        if self.text is None:
            raise RuntimeError("set_category must be called before predict (it loads the checkpoint)")
        grids, scores = [], []
        for start in range(0, len(images), self.batch_size):
            batch = square_batch(images[start:start + self.batch_size], self.image_size)
            image_features, patch_features = self.model.encode_image(batch, self.features, DPAM_layer=self.dpam_layer)
            image_features = image_features.float()
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            scores.append((image_features @ self.text.t() / TEMPERATURE).softmax(-1)[:, 1])
            layers = []
            for patch in patch_features:
                patch = patch.float()
                patch = patch / patch.norm(dim=-1, keepdim=True)
                similarity, _ = self.lib.compute_similarity(patch, self.text)
                layers.append((similarity[:, 1:, 1] + 1 - similarity[:, 1:, 0]) / 2.0)  # without the class token
            grids.append(torch.stack(layers).mean(0).reshape(len(batch), self.feature_grid, self.feature_grid))
        return torch.cat(grids), torch.cat(scores)

    def render(self, grids: torch.Tensor, sizes: list[tuple[int, int]]) -> list[torch.Tensor]:
        """Bilinear upsampling to the input size, Gaussian smoothing, then a resize to each image.

        The official code upsamples each layer and class before it combines them; every
        step after the softmax is linear, so the order does not change the map.
        """
        side = (self.image_size, self.image_size)
        square = F.interpolate(grids[:, None], size=side, mode="bilinear", align_corners=False)[:, 0]
        return resize_maps(gaussian_blur(square, self.sigma), sizes)
