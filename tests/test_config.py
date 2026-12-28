import pytest

from sdzs.cli import build_parser
from sdzs.config import load_config, save_config


def test_overrides_and_round_trip(tmp_path):
    cfg = load_config(None, {"zoom.lam": 2.0, "run_name": "t", "methods": {"anomalyclip": {"checkpoint": "x"}}})
    assert cfg.zoom.lam == 2.0 and cfg.run_name == "t"
    assert cfg.methods["anomalyclip"]["checkpoint"] == "x"
    assert cfg.zoom.grid == 4 and cfg.evaluation.size_edges == [0.001, 0.005, 0.02]  # locked defaults
    save_config(cfg, tmp_path / "config.yaml")
    assert load_config(tmp_path / "config.yaml") == cfg


def test_unknown_key_is_rejected():
    with pytest.raises(KeyError):
        load_config(None, {"zoom.lamda": 2})


def test_cli_parses_overrides():
    args = build_parser().parse_args(["--set", "zoom.lam=2", "--set", "data.datasets=[visa]", "evaluate",
                                      "--method", "blur"])
    assert dict(args.overrides) == {"zoom.lam": 2, "data.datasets": ["visa"]}
    assert args.stage == "evaluate" and args.method == "blur"
