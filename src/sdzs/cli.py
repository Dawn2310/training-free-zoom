"""Command line: ``python -m sdzs [--config FILE] [--set KEY=VALUE ...] <stage> ...``.

Stages: ``prepare``, ``stats``, ``evaluate``, ``reproduce``, ``latency``, ``report``. Overrides use
dotted keys of :class:`sdzs.config.Config`, e.g. ``--set zoom.lam=2 --set run_name=test``.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import yaml

from . import pipeline
from .config import load_config
from .utils import setup_logging


def _override(item: str) -> tuple[str, Any]:
    key, sep, value = item.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"Expected KEY=VALUE, got {item!r}")
    return key.strip(), yaml.safe_load(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sdzs", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", help="YAML file overriding the defaults of sdzs.config")
    parser.add_argument("--set", dest="overrides", type=_override, action="append", default=[], metavar="KEY=VALUE")
    stages = parser.add_subparsers(dest="stage", required=True)

    prepare = stages.add_parser("prepare", help="extract, check and prepare datasets (CPU)")
    prepare.add_argument("--datasets", nargs="+")
    prepare.add_argument("--force", action="store_true", help="prepare again even if already on Drive")

    stats = stages.add_parser("stats", help="defect size statistics and Figure 1 (E0)")
    stats.add_argument("--datasets", nargs="+")

    evaluate = stages.add_parser("evaluate", help="evaluate a method with every zoom configuration")
    evaluate.add_argument("--method", required=True)
    evaluate.add_argument("--datasets", nargs="+")
    evaluate.add_argument("--categories", nargs="+")

    reproduce = stages.add_parser("reproduce", help="gate G1: full-view results against published numbers")
    reproduce.add_argument("--method", required=True)
    reproduce.add_argument("--datasets", nargs="+")

    latency = stages.add_parser("latency", help="latency per zoom budget at batch size 1 (E5)")
    latency.add_argument("--method", required=True)
    latency.add_argument("--dataset", required=True)
    latency.add_argument("--images", type=int, default=50)

    stages.add_parser("report", help="headline table and figures of the run")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, dict(args.overrides))
    setup_logging()
    if args.stage == "prepare":
        result: Any = pipeline.prepare_data(cfg, args.datasets, force=args.force)
        print(json.dumps({d: s["categories"] for d, s in result.items()}, indent=2))
    elif args.stage == "stats":
        print(pipeline.data_statistics(cfg, args.datasets).to_string(index=False))
    elif args.stage == "evaluate":
        print(pipeline.evaluate(cfg, args.method, args.datasets, args.categories))
    elif args.stage == "reproduce":
        print(pipeline.reproduction_check(cfg, args.method, args.datasets).to_string(index=False))
    elif args.stage == "latency":
        print(pipeline.latency(cfg, args.method, args.dataset, args.images).to_string(index=False))
    elif args.stage == "report":
        print(pipeline.build_report(cfg)["headline"].to_string(index=False))


if __name__ == "__main__":
    main()
