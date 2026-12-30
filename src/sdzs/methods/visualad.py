"""VisualAD CLIP inference with the released weights and test-time settings."""
from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn.functional as F

from . import register
from .base import GridAdapter, Region
from .common import gaussian_blur, resize_maps, square_batch
from .third_party import fetch_repo, import_from

COMMIT = "ba7a866e62eebeeda52a9f85f4d8388f691042d8"
BACKBONE = "ViT-L/14@336px"
CLIP_SHA = "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02"
CHECKSUMS = {
    "mvtec": "596f3ed0c0cfe78a314b41fc42a8adfc26b86ab1928f058ce256135cb407b32c",
    "visa": "fed8ed5e0973e9adb53a2c91e066eb5ba3f9a42fbf80f115a26998629d1f0a5b",
}


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _checkpoint(cache: Path, training: str) -> Path:
    folder = cache / "visualad"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{training}.pth"
    if dest.exists() and _sha256(dest) == CHECKSUMS[training]:
        return dest
    url = (f"https://media.githubusercontent.com/media/7HHHHH/VisualAD/{COMMIT}"
           f"/weight/train_on_{training}/CLIP.pth")
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        part = Path(tmp.name)
    try:
        with urllib.request.urlopen(url, timeout=90) as src, part.open("wb") as out:
            shutil.copyfileobj(src, out)
        if _sha256(part) != CHECKSUMS[training]:
            raise ValueError(f"VisualAD checksum mismatch for {url}")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    return dest


@register("visualad")
class VisualADAdapter(GridAdapter):
    name = "visualad"
    score_space = "logit"  # signed cosine differences, summed across four layers
    input_size = 518
    feature_grid = 37
    sigma = 4.0  # Gaussian of the map; the fingerprint states the released value

    def fingerprint(self) -> dict:
        return {**super().fingerprint(), "commit": COMMIT, "backbone": BACKBONE, "checkpoints": CHECKSUMS,
                "size": self.input_size, "sigma": 4, "revision": 1}

    def setup(self, device: torch.device) -> None:
        super().setup(device)
        repo = fetch_repo("https://github.com/7HHHHH/VisualAD.git", COMMIT, ["VisualAD_lib/", "utils/"],
                          self.code_root / "VisualAD")
        (lib,) = import_from(repo / "VisualAD_lib", "VisualAD")
        self.features, self.attention, self.scoring = import_from(
            repo / "utils", "feature_transform", "spatial_cross_attention", "scoring"
        )
        # Load only the official image encoder. The text branch never enters inference.
        path = self.cache_root / "clip" / "ViT-L-14-336px.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or _sha256(path) != CLIP_SHA:
            url = f"https://openaipublic.azureedge.net/clip/models/{CLIP_SHA}/{path.name}"
            torch.hub.download_url_to_file(url, str(path), hash_prefix=CLIP_SHA)
        clip = torch.jit.load(str(path), map_location="cpu")
        state = dict(clip.visual.state_dict())
        pos = state.pop("positional_embedding")
        state.update(positional_embedding_frozen=pos, normal_pos=pos[:1], anomaly_pos=pos[:1])
        state.pop("proj")  # omitted by the official VisualAD image encoder
        with torch.device("meta"):
            self.vision = lib.VisionTransformer(336, 14, 1024, 24, 16, 768)
        self.vision.to_empty(device=device)
        missing, unexpected = self.vision.load_state_dict(state, strict=False)
        if set(missing) != {"anomaly_token", "normal_token"} or unexpected:
            raise ValueError(f"VisualAD backbone mismatch: {missing=}, {unexpected=}")
        self.vision.eval()
        self.trained_on = None

    @torch.no_grad()
    def set_category(self, dataset: str, category: str) -> None:
        training = "visa" if dataset == "mvtec" else "mvtec"
        if training == self.trained_on:
            return
        state = torch.load(_checkpoint(self.cache_root, training), map_location="cpu", weights_only=True)
        if state["backbone"] != BACKBONE or state["image_size"] != self.input_size:
            raise ValueError("Unexpected VisualAD checkpoint geometry")
        self.layers = state["features_list"]
        vision = self.vision
        for name in ("normal_token", "anomaly_token"):
            getattr(vision, name).copy_(state[name])
        vision.ln_post.load_state_dict({"weight": state["ln_post_weight"], "bias": state["ln_post_bias"]})
        dim = vision.embed_dim
        self.transforms = torch.nn.ModuleDict()
        for name, weights in state["layer_transforms"].items():
            layer = self.features.create_feature_transform(transform_type="mlp", input_dim=dim, output_dim=dim,
                                                           hidden_dim=weights["mlp.0.weight"].shape[0], dropout=0.0)
            layer.load_state_dict(weights)
            self.transforms[name] = layer
        self.transforms.to(self.device).eval()
        config = state["cross_attn_config"]
        self.cross = self.attention.build_layer_adaptive_cross_attention(
            layers=self.layers, embed_dim=dim, num_anchors=config["num_anchors"], dropout=config["dropout"],
            res_scale_init=config["res_scale_init"])
        self.cross.load_state_dict(state["cross_attn"])
        self.cross.to(self.device).eval()
        self.trained_on = training

    def _square_maps(self, grids: torch.Tensor) -> torch.Tensor:
        maps = F.interpolate(grids[:, None], size=(self.input_size, self.input_size),
                             mode="bilinear", align_corners=False)[:, 0]
        return gaussian_blur(maps, self.sigma)

    @torch.inference_mode()
    def encode(self, images: list[torch.Tensor], regions: list[Region]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.trained_on is None:
            raise RuntimeError("set_category must load a VisualAD checkpoint before encoding")
        grids = []
        for image in images:
            output = self.vision(square_batch([image], self.input_size), self.layers)
            patches = [p[:, output["patch_start_idx"]:] for p in output["patch_tokens"]]
            tokens = self.cross(output["anomaly_features"], output["normal_features"], patches, self.layers)
            scores = []
            for layer, patch, pair in zip(self.layers, patches, tokens, strict=True):
                patch = self.transforms[f"layer_{layer}"](patch.reshape(-1, patch.shape[-1])).reshape_as(patch)
                abnormal = F.normalize(pair["anomaly"], dim=1, eps=1e-8)[:, None]
                normal = F.normalize(pair["normal"], dim=1, eps=1e-8)[:, None]
                scores.append(F.cosine_similarity(patch, abnormal, dim=2) - F.cosine_similarity(patch, normal, dim=2))
            grids.append(torch.stack(scores).sum(0).reshape(self.feature_grid, self.feature_grid))
        grids = torch.stack(grids)
        return grids, self.scoring.reduce_anomaly_map(self._square_maps(grids))

    def render(self, grids: torch.Tensor, sizes: list[tuple[int, int]]) -> list[torch.Tensor]:
        return resize_maps(self._square_maps(grids), sizes)
