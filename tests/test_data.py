"""Dataset discovery on synthetic copies of the five layouts, and the preparation step."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from sdzs.data.manifest import discover
from sdzs.data.prepare import MANIFEST_COLUMNS, prepare_dataset
from sdzs.data.store import EvalDataset, ImageStore


def _image(path: Path, size=(24, 32), square=None, value=255) -> None:
    """Grey image (or a 0/255 mask when ``square`` is given) of ``size`` = (height, width)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.full(size, 90, dtype=np.uint8)
    if square is not None:
        array[:] = 0
        y, x, side = square
        array[y:y + side, x:x + side] = value
    Image.fromarray(array).save(path)


def _mvtec_tree(root: Path, category="bottle") -> None:
    _image(root / category / "train" / "good" / "000.png")
    _image(root / category / "test" / "good" / "000.png")
    _image(root / category / "test" / "crack" / "000.png")
    _image(root / category / "ground_truth" / "crack" / "000_mask.png", square=(2, 3, 4))
    _image(root / category / "test" / "crack" / "001.png")  # mask missing on purpose


def test_mvtec_and_mpdd_layout(tmp_path):
    _mvtec_tree(tmp_path / "mvtec_anomaly_detection")
    frame = discover("mvtec", tmp_path)
    assert list(frame["image_id"]) == ["mvtec/bottle/crack/000", "mvtec/bottle/crack/001", "mvtec/bottle/good/000"]
    assert list(frame["image_label"]) == [1, 1, 0]
    assert frame["src_mask"].iloc[0].endswith("000_mask.png")
    assert frame["src_mask"].iloc[1].endswith(".missing")
    assert frame["src_mask"].iloc[2] == ""
    assert discover("mpdd", tmp_path)["image_id"].iloc[0] == "mpdd/bottle/crack/000"


def test_btad_layout(tmp_path):
    root = tmp_path / "BTech_Dataset_transformed"
    for product in ("01", "02", "03"):
        _image(root / product / "test" / "ok" / "0000.bmp")
        _image(root / product / "test" / "ko" / "0001.bmp")
        _image(root / product / "ground_truth" / "ko" / "0001.png", square=(1, 1, 3))
    frame = discover("btad", tmp_path)
    assert len(frame) == 6
    assert set(frame["category"]) == {"01", "02", "03"}
    assert frame.loc[frame["image_label"] == 1, "src_mask"].str.endswith("0001.png").all()


def test_visa_layout(tmp_path):
    root = tmp_path / "VisA"
    _image(root / "candle" / "Data" / "Images" / "Normal" / "0790.JPG")
    _image(root / "candle" / "Data" / "Images" / "Anomaly" / "000.JPG")
    _image(root / "candle" / "Data" / "Masks" / "Anomaly" / "000.png", square=(4, 4, 5))
    (root / "split_csv").mkdir(parents=True)
    (root / "split_csv" / "1cls.csv").write_text(
        "object,split,label,image,mask\n"
        "candle,train,normal,candle/Data/Images/Normal/0836.JPG,\n"
        "candle,test,anomaly,candle/Data/Images/Anomaly/000.JPG,candle/Data/Masks/Anomaly/000.png\n"
        "candle,test,normal,candle/Data/Images/Normal/0790.JPG,\n", encoding="utf-8")
    frame = discover("visa", tmp_path)
    assert list(frame["image_id"]) == ["visa/candle/anomaly/000", "visa/candle/normal/0790"]
    assert list(frame["image_label"]) == [1, 0]


def test_mvtec_ad2_layout(tmp_path):
    root = tmp_path / "mvtec_ad_2" / "can" / "test_public"
    _image(root / "good" / "000_regular.png")
    _image(root / "bad" / "000_regular.png")
    _image(root / "ground_truth" / "bad" / "000_regular_mask.png", square=(2, 2, 2))
    _image(tmp_path / "mvtec_ad_2" / "can" / "train" / "good" / "000_regular.png")
    frame = discover("mvtec_ad2", tmp_path)
    assert list(frame["image_id"]) == ["mvtec_ad2/can/good/000_regular", "mvtec_ad2/can/bad/000_regular"]
    assert frame["src_mask"].iloc[1].endswith("000_regular_mask.png")


def test_discover_rejects_unknown_dataset(tmp_path):
    with pytest.raises(ValueError):
        discover("kolektor", tmp_path)


def test_prepare_dataset(tmp_path):
    raw = tmp_path / "raw"
    _mvtec_tree(raw)
    _image(raw / "bottle" / "test" / "good" / "001.png", size=(60, 80))  # larger than max_side below
    records = discover("mvtec", raw)
    prepared = tmp_path / "prepared"
    frame, components, stats = prepare_dataset("mvtec", records, prepared, max_side=40, workers=1,
                                               size_edges=[0.001, 0.005, 0.02], region_merge=1)
    assert list(frame.columns) == MANIFEST_COLUMNS
    by_id = frame.set_index("image_id")
    assert by_id.loc["mvtec/bottle/crack/000", "mask_status"] == "ok"
    assert by_id.loc["mvtec/bottle/crack/001", "mask_status"] == "missing"
    assert not by_id.loc["mvtec/bottle/crack/001", "usable"]
    big = by_id.loc["mvtec/bottle/good/001"]
    assert (big["prep_height"], big["prep_width"]) == (30, 40)
    assert big["image_path"].endswith(".png")
    # Unchanged PNGs are copied byte for byte.
    small = by_id.loc["mvtec/bottle/good/000"]
    assert (prepared / small["image_path"]).read_bytes() == Path(small["src_image"]).read_bytes()
    assert len(components) == 1
    assert components["area_px"].iloc[0] == 16
    assert components["area_frac"].iloc[0] == pytest.approx(16 / (24 * 32))
    assert stats["categories"]["bottle"]["regions_by_size"]["L"] == 1
    assert stats["unusable"] == ["mvtec/bottle/crack/001"]

    store = ImageStore(frame[frame["usable"]].reset_index(drop=True), prepared)
    sample = EvalDataset(store, region_merge=1)[0]
    assert sample["image"].shape == (3, 24, 32)
    assert sample["n_components"] == 1 and int((sample["labels"] > 0).sum()) == 16
    assert sample["n_std"] == 1 and torch.equal(sample["std_labels"] > 0, sample["labels"] > 0)


def test_find_archives_in_folders_or_by_name(tmp_path):
    from sdzs.config import load_config
    from sdzs.data.staging import find_archives
    from sdzs.pipeline import available_datasets

    cfg = load_config(None, {"paths.drive_root": str(tmp_path)})
    archives = tmp_path / "archives"
    (archives / "visa").mkdir(parents=True)
    (archives / "visa" / "anything.tar").write_bytes(b"")
    (archives / "mvtec_anomaly_detection.tar.xz").write_bytes(b"")  # left directly in archives/
    (archives / "notes.txt").write_text("not an archive")
    assert [p.name for p in find_archives(cfg, "visa")] == ["anything.tar"]
    assert [p.name for p in find_archives(cfg, "mvtec")] == ["mvtec_anomaly_detection.tar.xz"]
    assert find_archives(cfg, "btad") == []
    assert available_datasets(cfg) == ["mvtec", "visa"]
    assert available_datasets(cfg, []) == []  # an empty choice means none, not all
