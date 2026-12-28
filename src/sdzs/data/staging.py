"""Move data between Google Drive and the Colab VM's local disk.

Reading thousands of small files through the Drive mount is slow, so archives and
prepared tars are copied to local disk once per session and extracted there.

Original archives live in ``archives/<dataset>/`` on Drive, one or more files per dataset
(their names do not matter): ``.zip``, ``.tar``, ``.tar.gz``, ``.tgz``, ``.tar.xz`` or ``.txz``.
"""

from __future__ import annotations

import shutil
import subprocess
import tarfile
from pathlib import Path

import pandas as pd

from ..config import Config
from ..utils import get_logger

ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.xz", ".txz")

# Only the members the protocol uses (training folders are skipped where the layout allows).
ARCHIVE_MEMBERS = {
    "visa": [],  # split_csv/1cls.csv points into the category folders
    "mvtec": ["*/test/*", "*/ground_truth/*"],
    "mpdd": ["*/test/*", "*/ground_truth/*"],
    "btad": ["*/test/*", "*/ground_truth/*"],
    "mvtec_ad2": ["*/test_public/*"],
}


def copy_if_changed(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        get_logger().info("Copying %s -> %s (%.2f GB)", src, dst, src.stat().st_size / 1e9)
        tmp = dst.with_name(dst.name + ".part")
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
    return dst


# Name prefixes of the official downloads, for archives left directly in ``archives/``.
ARCHIVE_PREFIXES = {
    "mvtec": ("mvtec_anomaly_detection",),
    "visa": ("visa",),
    "btad": ("btad", "btech"),
    "mpdd": ("mpdd",),
    "mvtec_ad2": ("mvtec_ad_2", "mvtec_ad2"),
}


def _archives_in(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.name.lower().endswith(ARCHIVE_SUFFIXES))


def find_archives(cfg: Config, dataset: str) -> list[Path]:
    """Archives of ``dataset``: every archive in ``archives/<dataset>/``, or else the ones
    directly in ``archives/`` whose name starts like the official download."""
    files = _archives_in(cfg.paths.archives / dataset)
    if files:
        return files
    return [p for p in _archives_in(cfg.paths.archives) if p.name.lower().startswith(ARCHIVE_PREFIXES[dataset])]


def dataset_archives(cfg: Config, dataset: str) -> list[Path]:
    files = find_archives(cfg, dataset)
    if not files:
        raise FileNotFoundError(f"Put the {dataset} archive(s) in {cfg.paths.archives / dataset} (see README)")
    return files


def extract_archive(archive: Path, dest: Path, members: list[str]) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if archive.name.lower().endswith(".zip"):
        cmd = ["unzip", "-q", "-o", str(archive), *members, "-d", str(dest)]
    else:
        cmd = ["tar", "-xf", str(archive), "-C", str(dest)]
        if members:
            cmd += ["--wildcards", "--wildcards-match-slash", *members]
    get_logger().info("Extracting %s", archive.name)
    subprocess.run(cmd, check=True)


def extract_raw(cfg: Config, dataset: str, keep_archive: bool = False) -> Path:
    """Copy a dataset's original archive(s) from Drive and extract the needed members locally."""
    dest = cfg.paths.raw_local / dataset
    marker = dest / ".extracted"
    if marker.exists():
        return dest
    for archive in dataset_archives(cfg, dataset):
        local = copy_if_changed(archive, Path(cfg.paths.local_root) / "archives" / dataset / archive.name)
        extract_archive(local, dest, ARCHIVE_MEMBERS[dataset])
        if not keep_archive:
            local.unlink()
    marker.touch()
    return dest


def stage_prepared(cfg: Config, datasets: list[str]) -> Path:
    """Copy prepared tars from Drive and extract them under ``paths.prepared_local``."""
    root = cfg.paths.prepared_local
    root.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        marker = root / f".staged_{dataset}"
        if marker.exists():
            continue
        src = cfg.paths.prepared_store / f"{dataset}.tar"
        if not src.exists():
            raise FileNotFoundError(f"{src} not found: run notebooks/00_prepare_data.ipynb first")
        local = copy_if_changed(src, Path(cfg.paths.local_root) / "archives" / src.name)
        safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        with tarfile.open(local) as tar:
            tar.extractall(root, **safe)
        local.unlink()
        marker.touch()
        get_logger().info("Staged %s at %s", dataset, root)
    return root


# Identifier columns stay text: BTAD categories are "01"-"03" and would otherwise become integers.
TEXT_COLUMNS = ("dataset", "category", "image_id", "defect_type", "image_path", "mask_path", "mask_status", "sha1",
                "src_image", "src_mask")


def load_manifest(cfg: Config, dataset: str) -> pd.DataFrame:
    path = cfg.paths.prepared_store / f"manifest_{dataset}.csv"
    return pd.read_csv(path, keep_default_na=False, dtype=dict.fromkeys(TEXT_COLUMNS, str))


def load_components(cfg: Config, dataset: str) -> pd.DataFrame:
    """Defect components at native resolution (one row each), from the preparation step."""
    path = cfg.paths.prepared_store / f"components_{dataset}.csv"
    return pd.read_csv(path, dtype=dict.fromkeys(("dataset", "category", "image_id"), str))


def dataset_frame(cfg: Config, dataset: str, categories: list[str] | None = None) -> pd.DataFrame:
    """Usable rows of a dataset sorted by category then image id (the order evaluation uses)."""
    frame = load_manifest(cfg, dataset)
    frame = frame[frame["usable"].astype(str).str.lower() == "true"]
    if categories:
        frame = frame[frame["category"].isin(categories)]
    return frame.sort_values(["category", "image_id"]).reset_index(drop=True)
