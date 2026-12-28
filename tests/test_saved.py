"""Views encoded once are reused by later runs, with the same results."""

import pytest
import torch

from fakes import BlurAdapter, write_prepared
from sdzs.config import Config
from sdzs.data.store import ImageStore
from sdzs.evaluate import evaluate_dataset, read_table
from sdzs.methods.saved import SavedAdapter

ITEMS = [
    {"category": "a", "name": "1", "height": 256, "width": 256, "square": (61, 61, 6)},
    {"category": "a", "name": "2", "height": 192, "width": 256, "square": None},
    {"category": "b", "name": "3", "height": 256, "width": 256, "square": (20, 200, 40)},
    {"category": "b", "name": "4", "height": 256, "width": 256, "square": None},
]
CPU = torch.device("cpu")


class OfflineAdapter(BlurAdapter):
    def setup(self, device):
        raise AssertionError("the method must not be loaded when every view is saved")


def run(method, store, root, name, dense=True, lam=4.0):
    cfg = Config()
    cfg.data.num_workers = 0
    cfg.evaluation.hist_bins = 512
    cfg.zoom.lam, cfg.zoom.include_all = lam, dense
    adapter = SavedAdapter(method, root / "encodings")
    adapter.setup(CPU)
    assert evaluate_dataset(adapter, store, cfg, root / name, CPU)
    return adapter, read_table(root / name / "localization.csv")


def test_saved_views_replace_the_encoder(tmp_path):
    store = ImageStore(write_prepared(tmp_path, "toy", ITEMS), tmp_path)
    first, encoded = run(BlurAdapter(), store, tmp_path, "first")
    assert first.encoded == 17 * len(ITEMS)
    again, replayed = run(OfflineAdapter(), store, tmp_path, "again")
    assert again.encoded == 0 and replayed.equals(encoded)
    _, other = run(OfflineAdapter(), store, tmp_path, "other_fusion", lam=1.0)  # a new fusion, still no encoder
    assert not other["siou"].equals(encoded["siou"])

    cfg = Config()
    cfg.data.num_workers, cfg.evaluation.hist_bins = 0, 512
    assert evaluate_dataset(BlurAdapter(), store, cfg, tmp_path / "direct", CPU)
    assert read_table(tmp_path / "direct" / "localization.csv").equals(encoded)  # saving changes nothing


def test_missing_views_are_added_and_other_methods_are_kept_apart(tmp_path):
    store = ImageStore(write_prepared(tmp_path, "toy", ITEMS), tmp_path)
    cfg = Config()
    cfg.data.num_workers, cfg.evaluation.hist_bins = 0, 512
    cfg.zoom.budgets, cfg.zoom.include_all = [], False
    full_only = SavedAdapter(BlurAdapter(), tmp_path / "encodings")
    full_only.setup(CPU)
    assert evaluate_dataset(full_only, store, cfg, tmp_path / "full", CPU)
    assert full_only.encoded == len(ITEMS)
    dense, _ = run(BlurAdapter(), store, tmp_path, "dense")
    assert dense.encoded == 16 * len(ITEMS)  # the full views were already there

    class OtherMethod(BlurAdapter):
        def fingerprint(self):
            return {**super().fingerprint(), "checkpoint": "other"}

    assert SavedAdapter(OtherMethod(), tmp_path / "encodings").root != dense.root
    with pytest.raises(AssertionError):
        offline = SavedAdapter(OfflineAdapter(), tmp_path / "empty")
        offline.setup(CPU)
        evaluate_dataset(offline, store, cfg, tmp_path / "none", CPU)
