"""Typed experiment configuration.

The dataclass defaults are the single source of truth and carry the choices locked in
the study protocol. YAML files under ``configs/`` only override what an experiment
changes, and every run stores its fully resolved configuration next to its outputs.
"""

from __future__ import annotations

import copy
import typing
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

DATASETS = ("mvtec", "visa", "btad", "mpdd", "mvtec_ad2")


@dataclass
class PathsConfig:
    drive_root: str = "/content/drive/MyDrive/sdzs"
    local_root: str = "/content/work"

    @property
    def archives(self) -> Path:
        """One sub-folder per dataset (``archives/<dataset>/``) holding its original archive(s)."""
        return Path(self.drive_root) / "archives"

    @property
    def prepared_store(self) -> Path:
        return Path(self.drive_root) / "prepared"

    @property
    def runs(self) -> Path:
        return Path(self.drive_root) / "runs"

    @property
    def weights_cache(self) -> Path:
        """Downloaded backbone weights, kept across sessions."""
        return Path(self.drive_root) / "cache"

    @property
    def encodings(self) -> Path:
        """Score grids of every encoded view, shared by all runs."""
        return Path(self.drive_root) / "encodings"

    @property
    def third_party(self) -> Path:
        """The authors' code of each method, fetched at a pinned commit."""
        return Path(self.local_root) / "third_party"

    @property
    def raw_local(self) -> Path:
        return Path(self.local_root) / "raw"

    @property
    def prepared_local(self) -> Path:
        return Path(self.local_root) / "prepared"


@dataclass
class DataConfig:
    datasets: list[str] = field(default_factory=lambda: list(DATASETS))
    # Longest side of prepared images. Only MVTec AD 2 exceeds it; masks always keep
    # their native resolution and are reduced with an "any" rule at evaluation time.
    max_side: int = 2048
    jpeg_quality: int = 95
    num_workers: int = -1  # -1: one per CPU core (at most 12)


@dataclass
class ZoomConfig:
    """Zoom plug-in, carried over from an exploratory study on VisA categories; not retuned since."""

    grid: int = 4  # windows per axis; each window spans 1 / (1 + (grid - 1) * (1 - overlap)) of a side
    overlap: float = 0.3
    iou_limit: float = 0.15  # max IoU inside one window set (not applied to the "all" policy)
    budgets: list[int] = field(default_factory=lambda: [1, 2, 4])
    policies: list[str] = field(default_factory=lambda: ["topk", "random", "grid", "oracle"])
    # Budgets at which the other policies are compared with topk; null: every budget.
    baseline_budgets: list[int] | None = None
    include_all: bool = True  # also fuse every window: the dense tiling reference
    lam: float = 4.0
    weight: str = "hann"  # hann | uniform
    hann_floor: float = 0.05
    mode: str = "weighted"  # weighted | max
    window_score_frac: float = 0.1  # top fraction of full-view logits that scores a window
    seed: int = 0  # random policy


@dataclass
class EvalConfig:
    hist_bins: int = 4096
    logit_range: list[float] = field(default_factory=lambda: [-14.0, 14.0])
    prob_eps: float = 1e-6  # probabilities are clamped to [eps, 1 - eps] before the logit
    image_score_frac: float = 0.01
    pixel_fpr: float = 0.01  # operating point for region detection, per category
    # Sensitivity analysis around pixel_fpr (protocol section 13).
    sensitivity_fprs: list[float] = field(default_factory=lambda: [0.0001, 0.001, 0.005, 0.01, 0.05])
    aupro_fpr_limit: float = 0.3
    # Relative component area edges: XS < 0.1% <= S < 0.5% <= M < 2% <= L (protocol section 4).
    size_edges: list[float] = field(default_factory=lambda: [0.001, 0.005, 0.02])
    # Components that touch after a dilation by this many pixels (gaps <= 2 px) form one
    # defect region; chosen on 2026-12-10 from an audit of the masks, before any result.
    region_merge: int = 1
    region_hit_frac: float = 0.5
    min_regions: int = 10  # regions of a size group a category needs to enter its macro average
    bootstrap_samples: int = 1000


@dataclass
class ColabConfig:
    auto_disconnect: bool = True
    max_session_hours: float = 4.0
    # Compute-unit rates shown by Colab on 2026-12-03; check the Resources panel and edit.
    cu_per_hour: dict[str, float] = field(default_factory=lambda: {
        "T4": 1.32, "L4": 2.73, "A100": 11.8, "cpu": 0.1,
    })


@dataclass
class Config:
    run_name: str = "v2"
    seed: int = 42
    save_encodings: bool = True  # keep the score grids on Drive; later runs then reuse them without a GPU
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    zoom: ZoomConfig = field(default_factory=ZoomConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    # Adapter options by method name, e.g. {"anomalyclip": {"checkpoint": "..."}}.
    methods: dict[str, dict] = field(default_factory=dict)
    colab: ColabConfig = field(default_factory=ColabConfig)


def _build(cls: type, data: dict[str, Any]) -> Any:
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise KeyError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for name, value in data.items():
        hint = hints[name]
        kwargs[name] = _build(hint, value or {}) if is_dataclass(hint) else value
    return cls(**kwargs)


def _apply_overrides(raw: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(raw)
    for dotted, value in overrides.items():
        node = merged
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    return merged


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Build a Config from defaults, an optional YAML file and dotted-key overrides."""
    raw: dict[str, Any] = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    raw = _apply_overrides(raw, overrides or {})
    return _build(Config, raw)


def config_dict(cfg: Config) -> dict[str, Any]:
    return asdict(cfg)


def save_config(cfg: Config, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config_dict(cfg), sort_keys=False, allow_unicode=True), encoding="utf-8")
