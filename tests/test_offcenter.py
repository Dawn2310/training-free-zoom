"""Images cut to one corner (CPU)."""

import zlib

import pandas as pd

from fakes import write_prepared
from sdzs.config import Config
from sdzs.data.store import ImageStore
from sdzs.offcenter import OffCenterStore, offcenter_jobs, whole_regions
from sdzs.placement import region_positions

ITEMS = [{"category": "a", "name": str(i), "height": 240, "width": 300, "square": square}
         for i, square in enumerate([(100, 130, 8), (0, 0, 8), (150, 190, 40), None] * 4)]


def test_a_cut_keeps_the_pixels_of_one_corner(tmp_path):
    frame = write_prepared(tmp_path, "toy", ITEMS)
    whole, cut = ImageStore(frame, tmp_path), OffCenterStore(frame, tmp_path)
    corners = set()
    for i, image_id in enumerate(frame["image_id"]):
        corner = zlib.crc32(f"corner/{image_id}".encode()) % 4
        corners.add(corner)
        rows = slice(80, 240) if corner >= 2 else slice(0, 160)
        columns = slice(100, 300) if corner % 2 else slice(0, 200)
        assert cut.load_uint8(i).equal(whole.load_uint8(i)[:, rows, columns])
        assert cut.eval_mask(i).equal(whole.eval_mask(i)[rows, columns])
        assert cut.frame.at[i, "image_label"] == int(whole.eval_mask(i)[rows, columns].any())
    assert len(corners) > 1
    assert frame["image_label"].sum() == 12  # the caller's table is unchanged


def test_regions_on_the_border_are_left_out(tmp_path):
    store = OffCenterStore(write_prepared(tmp_path, "toy", ITEMS), tmp_path)
    positions = region_positions(store)
    assert positions["on_border"].any() and not positions["on_border"].all()
    regions = pd.concat([positions[["image_id", "component"]].assign(config=name) for name in ("full", "topk")])
    kept = whole_regions(regions, positions)
    assert len(kept) == 2 * int((~positions["on_border"]).sum()) and "on_border" not in kept


def test_jobs_have_no_stored_reference():
    jobs = offcenter_jobs(Config())
    assert len(jobs) == 4 and all(job.live and job.stored is None for job in jobs)
