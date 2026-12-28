"""Small shared helpers: logging, seeding, devices, IO and run folders."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import platform
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from collections.abc import Iterator

import numpy as np
import torch

from .config import Config, save_config

LOGGER_NAME = "sdzs"


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


def setup_logging(log_file: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Log to stdout and, optionally, to a file (one file per stage and session)."""
    logger = get_logger()
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_workers(requested: int) -> int:
    if requested >= 0:
        return requested
    return min(os.cpu_count() or 1, 12)


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def gpu_kind() -> str:
    """Short accelerator name used to look up compute-unit rates (``cpu`` without a GPU)."""
    if not torch.cuda.is_available():
        return "cpu"
    name = torch.cuda.get_device_name(0)
    for key in ("A100", "H100", "L4", "T4", "V100"):
        if key in name:
            return key
    return name


def estimate_cu(seconds: float, rates: dict[str, float]) -> float | None:
    rate = rates.get(gpu_kind())
    return None if rate is None else seconds / 3600.0 * rate


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def env_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "numpy": np.__version__,
    }
    for module in ("torchvision", "PIL", "scipy", "sklearn", "pandas"):
        try:
            info[module] = __import__(module).__version__
        except Exception:  # noqa: BLE001 - optional packages
            info[module] = None
    return info


@contextlib.contextmanager
def timed(name: str, store: dict[str, float] | None = None) -> Iterator[None]:
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    if store is not None:
        store[name] = store.get(name, 0.0) + elapsed
    get_logger().info("%s took %.1fs", name, elapsed)


@dataclass(frozen=True)
class RunPaths:
    """Folder layout of one run on Google Drive."""

    root: Path

    @classmethod
    def from_config(cls, cfg: Config) -> RunPaths:
        return cls(cfg.paths.runs / cfg.run_name)

    def evaluation(self, method: str, dataset: str) -> Path:
        return self.root / "eval" / method / dataset

    @property
    def latency(self) -> Path:
        return self.root / "latency"

    @property
    def figures(self) -> Path:
        return self.root / "figures"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    def init(self, cfg: Config) -> None:
        """Create the run folder and record the resolved config and environment."""
        self.root.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        save_config(cfg, self.root / "config.yaml")
        save_config(cfg, self.logs / f"config_{stamp}.yaml")
        save_json(env_info(), self.logs / f"env_{stamp}.json")
