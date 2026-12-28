"""Write the prepared copy of each dataset used by every GPU stage (CPU work, done once).

Prepared layout (relative to the prepared root)::

    images/<image_id>.<png|jpg>   native size; longest side shrunk to data.max_side only if larger
    masks/<image_id>.png          native resolution, 0/255
    manifest_<dataset>.csv        one row per image
    components_<dataset>.csv      one row per defect component (8-connected), with its area

Images that keep their size and are PNG/JPEG are copied byte for byte (no re-encoding).
"""

from __future__ import annotations

import hashlib
import io
import tarfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from ..geometry import fit_longest_side
from ..sizes import defect_components, region_sizes, size_bin_index, size_bin_names

COPY_SUFFIXES = {".png": ".png", ".jpg": ".jpg", ".jpeg": ".jpg"}
MANIFEST_COLUMNS = [
    "dataset", "category", "image_id", "image_label", "defect_type", "image_path", "mask_path",
    "height", "width", "prep_height", "prep_width", "mask_status", "usable", "sha1", "src_image", "src_mask",
]
COMPONENT_COLUMNS = ["dataset", "category", "image_id", "component", "area_px", "area_frac"]


def read_binary_mask(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 0


def _write_image(raw: bytes, src: Path, image_id: str, root: Path, max_side: int) -> dict:
    with Image.open(io.BytesIO(raw)) as source:
        width, height = source.size
        prep_h, prep_w = fit_longest_side(height, width, max_side)
        suffix = COPY_SUFFIXES.get(src.suffix.lower())
        if (prep_h, prep_w) == (height, width) and suffix is not None:
            image_path = f"images/{image_id}{suffix}"
            out = root / image_path
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(raw)
        else:
            image = source.convert("RGB")
            if (prep_h, prep_w) != (height, width):
                image = image.resize((prep_w, prep_h), Image.Resampling.LANCZOS)
            image_path = f"images/{image_id}.png"
            out = root / image_path
            out.parent.mkdir(parents=True, exist_ok=True)
            image.save(out)
    return {"image_path": image_path, "height": height, "width": width, "prep_height": prep_h, "prep_width": prep_w}


def prepare_one(task: tuple[dict, str, int, int]) -> dict:
    """Prepare one image (and its mask); returns manifest fields plus defect-region sizes."""
    record, prepared_root, max_side, region_merge = task
    root = Path(prepared_root)
    src = Path(record["src_image"])
    raw = src.read_bytes()
    result = {"image_id": record["image_id"], "mask_path": "", "sha1": hashlib.sha1(raw).hexdigest(),
              "mask_status": "none", "component_sizes": [], "raw_components": 0}
    result.update(_write_image(raw, src, record["image_id"], root, max_side))
    if not record["src_mask"]:
        if record["image_label"] == 1:
            result["mask_status"] = "missing"
        return result
    mask_file = Path(record["src_mask"])
    if not mask_file.is_file():
        result["mask_status"] = "missing"
        return result
    mask = read_binary_mask(mask_file)
    if mask.shape != (result["height"], result["width"]):
        result["mask_status"] = "size_mismatch"
        return result
    sizes = region_sizes(mask, region_merge)
    if record["image_label"] == 1 and len(sizes) == 0:
        result["mask_status"] = "empty"
        return result
    mask_path = f"masks/{record['image_id']}.png"
    (root / mask_path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(root / mask_path)
    result.update(mask_path=mask_path, mask_status="ok", component_sizes=sizes.tolist(),
                  raw_components=defect_components(mask)[1])
    return result


def prepare_dataset(dataset: str, records: pd.DataFrame, prepared_root: Path, max_side: int, workers: int,
                    size_edges: list[float], region_merge: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Write prepared images/masks; return the manifest, the defect-region table and statistics.

    The table keeps the name ``components``; each row is one defect region (see
    :func:`sdzs.sizes.defect_regions`) at native resolution.
    """
    tasks = [(rec, str(prepared_root), max_side, region_merge) for rec in records.to_dict("records")]
    with Pool(processes=max(1, workers)) as pool:
        results = list(tqdm(pool.imap(prepare_one, tasks, chunksize=8), total=len(tasks), desc=f"prepare {dataset}"))
    prepared = pd.DataFrame.from_records(results)
    raw = prepared.set_index("image_id")["raw_components"]
    frame = records.merge(prepared.drop(columns=["component_sizes", "raw_components"]), on="image_id",
                          validate="one_to_one")
    frame["usable"] = (frame["image_label"] == 0) | (frame["mask_status"] == "ok")
    frame = frame[MANIFEST_COLUMNS].sort_values("image_id").reset_index(drop=True)

    usable = set(frame.loc[frame["usable"] & (frame["image_label"] == 1), "image_id"])
    rows = []
    for result, record in zip(results, tasks, strict=True):
        if result["image_id"] not in usable:
            continue
        pixels = result["height"] * result["width"]
        for c, size in enumerate(result["component_sizes"], start=1):
            rows.append({"dataset": dataset, "category": record[0]["category"], "image_id": result["image_id"],
                         "component": c, "area_px": int(size), "area_frac": size / pixels})
    components = pd.DataFrame(rows, columns=COMPONENT_COLUMNS).sort_values(["image_id", "component"])
    stats = dataset_stats(frame, components, max_side, size_edges)
    for category, group in frame[frame["usable"]].groupby("category"):
        stats["categories"][category]["raw_components"] = int(raw.loc[group["image_id"]].sum())
    stats["region_merge"] = region_merge
    return frame, components.reset_index(drop=True), stats


def dataset_stats(frame: pd.DataFrame, components: pd.DataFrame, max_side: int, size_edges: list[float]) -> dict:
    names = size_bin_names(size_edges)
    stats: dict = {"categories": {}, "max_side": max_side, "size_edges": list(size_edges)}
    for category, group in frame.groupby("category"):
        comps = components[components["category"] == category]
        bins = Counter(names[i] for i in size_bin_index(comps["area_frac"].to_numpy(), size_edges).tolist())
        stats["categories"][category] = {
            "normal": int((group["image_label"] == 0).sum()),
            "defect": int((group["image_label"] == 1).sum()),
            "regions_by_size": {name: int(bins.get(name, 0)) for name in names},
            "image_size": [int(group["height"].min()), int(group["width"].min()),
                           int(group["height"].max()), int(group["width"].max())],
            "resized": int(((group["prep_height"] != group["height"]) | (group["prep_width"] != group["width"])).sum()),
            "mask_issues": group.loc[~group["mask_status"].isin(["ok", "none"]), "mask_status"]
            .value_counts().to_dict(),
        }
    duplicated = frame[frame["sha1"].duplicated(keep=False)].sort_values("sha1")
    stats["duplicate_images"] = duplicated.groupby("sha1")["image_id"].apply(list).tolist()
    stats["unusable"] = frame.loc[~frame["usable"], "image_id"].tolist()
    return stats


def pack_prepared(prepared_root: Path, dataset: str, out_tar: Path) -> Path:
    """Bundle a prepared dataset into one uncompressed tar (images are already compressed)."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w") as tar:
        for sub in ("images", "masks"):
            folder = prepared_root / sub / dataset
            if folder.exists():
                tar.add(folder, arcname=f"{sub}/{dataset}")
        for name in (f"manifest_{dataset}.csv", f"components_{dataset}.csv"):
            tar.add(prepared_root / name, arcname=name)
    return out_tar
