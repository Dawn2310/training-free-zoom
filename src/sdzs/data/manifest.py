"""Discover the evaluation images and masks of each dataset in its extracted archive(s).

Only the test sets used by the zero-shot protocol are listed (protocol section 4):

* VisA: rows with ``split == test`` of ``split_csv/1cls.csv`` (columns
  ``object,split,label,image,mask``; paths relative to the VisA root; label ``normal``
  or ``anomaly``).
* MVTec AD and MPDD (MVTec layout): ``<category>/test/<defect>/<stem>.png`` with masks
  in ``<category>/ground_truth/<defect>/`` named ``<stem>_mask.png``.
* BTAD: ``<01|02|03>/test/{ok,ko}`` with masks in ``<product>/ground_truth/ko`` matched
  by stem (BMP or PNG).
* MVTec AD 2: ``<object>/test_public/{good,bad}`` with masks in
  ``<object>/test_public/ground_truth/bad``.

Category folders may sit one level below the extraction root (archives with a top folder).
Masks are matched as ``<stem>_mask.*`` first, then ``<stem>.*``; a defect image without a
mask gets a ``.missing`` path, which the preparation step reports and marks unusable.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MASK_SUFFIXES = (".png", ".bmp", ".tif", ".tiff", ".jpg")
RECORD_COLUMNS = ["dataset", "category", "image_id", "image_label", "defect_type", "src_image", "src_mask"]


def _images_in(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def find_mask(folder: Path, stem: str) -> Path | None:
    for name in (f"{stem}_mask", stem):
        for suffix in MASK_SUFFIXES:
            candidate = folder / f"{name}{suffix}"
            if candidate.is_file():
                return candidate
    return None


def _record(dataset: str, category: str, image_id: str, label: int, defect_type: str, image: Path,
            mask: Path | None) -> dict:
    return {
        "dataset": dataset, "category": category, "image_id": image_id, "image_label": label,
        "defect_type": defect_type, "src_image": str(image), "src_mask": str(mask) if mask is not None else "",
    }


def _mask_or_missing(folder: Path, stem: str) -> Path:
    return find_mask(folder, stem) or folder / f"{stem}.missing"


def _category_dirs(raw_root: Path, required: tuple[str, ...]) -> list[Path]:
    """Folders (at depth 1 or 2) that contain every sub-folder in ``required``."""
    raw_root = Path(raw_root)
    candidates = [p for p in [*raw_root.glob("*"), *raw_root.glob("*/*")] if p.is_dir()]
    return sorted(p for p in candidates if all((p / r).is_dir() for r in required))


def visa_records(raw_root: Path) -> list[dict]:
    split_files = sorted(Path(raw_root).glob("**/split_csv/1cls.csv"))
    if not split_files:
        raise FileNotFoundError(f"No VisA split_csv/1cls.csv under {raw_root}")
    visa_root = split_files[0].parent.parent
    split = pd.read_csv(split_files[0], dtype=str, keep_default_na=False)
    records = []
    for row in split[split["split"].str.strip() == "test"].itertuples(index=False):
        category = row.object.strip()
        label = 0 if row.label.strip() == "normal" else 1
        kind = "anomaly" if label else "normal"
        image = visa_root / row.image.strip()
        mask = visa_root / row.mask.strip() if row.mask.strip() else None
        records.append(_record("visa", category, f"visa/{category}/{kind}/{image.stem}", label, kind, image, mask))
    return records


def mvtec_style_records(dataset: str, raw_root: Path) -> list[dict]:
    """MVTec AD and MPDD: every sub-folder of ``test`` except ``good`` is a defect type."""
    categories = _category_dirs(raw_root, ("test", "ground_truth"))
    if not categories:
        raise FileNotFoundError(f"No {dataset} categories (test/ + ground_truth/) under {raw_root}")
    records = []
    for cat_dir in categories:
        for defect_dir in sorted(p for p in (cat_dir / "test").iterdir() if p.is_dir()):
            defect = defect_dir.name
            label = 0 if defect == "good" else 1
            for image in _images_in(defect_dir):
                mask = _mask_or_missing(cat_dir / "ground_truth" / defect, image.stem) if label else None
                image_id = f"{dataset}/{cat_dir.name}/{defect}/{image.stem}"
                records.append(_record(dataset, cat_dir.name, image_id, label, defect, image, mask))
    return records


def btad_records(raw_root: Path) -> list[dict]:
    products = sorted({p.parent for p in Path(raw_root).glob("**/test")
                       if p.is_dir() and p.parent.name in {"01", "02", "03"}})
    if len(products) != 3:
        raise FileNotFoundError(f"Expected BTAD products 01, 02, 03 under {raw_root}, found {products}")
    records = []
    for product_dir in products:
        product = product_dir.name
        for kind, label in (("ok", 0), ("ko", 1)):
            for image in _images_in(product_dir / "test" / kind):
                mask = _mask_or_missing(product_dir / "ground_truth" / "ko", image.stem) if label else None
                image_id = f"btad/{product}/{kind}/{image.stem}"
                records.append(_record("btad", product, image_id, label, kind, image, mask))
    return records


def mvtec_ad2_records(raw_root: Path) -> list[dict]:
    objects = _category_dirs(raw_root, ("test_public",))
    if not objects:
        raise FileNotFoundError(f"No MVTec AD 2 objects (test_public/) under {raw_root}")
    records = []
    for obj in objects:
        test = obj / "test_public"
        for kind, label in (("good", 0), ("bad", 1)):
            for image in _images_in(test / kind):
                mask = _mask_or_missing(test / "ground_truth" / "bad", image.stem) if label else None
                records.append(_record("mvtec_ad2", obj.name, f"mvtec_ad2/{obj.name}/{kind}/{image.stem}",
                                       label, kind, image, mask))
    return records


def discover(dataset: str, raw_root: Path) -> pd.DataFrame:
    if dataset == "visa":
        records = visa_records(raw_root)
    elif dataset in ("mvtec", "mpdd"):
        records = mvtec_style_records(dataset, raw_root)
    elif dataset == "btad":
        records = btad_records(raw_root)
    elif dataset == "mvtec_ad2":
        records = mvtec_ad2_records(raw_root)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    if not records:
        raise FileNotFoundError(f"No {dataset} test images found under {raw_root}")
    frame = pd.DataFrame.from_records(records, columns=RECORD_COLUMNS)
    duplicated = frame["image_id"].duplicated()
    if duplicated.any():
        raise ValueError(f"Duplicate image ids: {frame.loc[duplicated, 'image_id'].tolist()[:5]}")
    return frame
