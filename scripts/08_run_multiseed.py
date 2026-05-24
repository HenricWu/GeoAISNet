"""Run quick multi-seed GeoAISNet stability experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments.multi_seed_runner import run_multiseed
from src.utils.config import add_common_args


def main() -> None:
    """CLI entry point."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--seeds", default="2024,2025,2026", help="Comma-separated random seeds.")
    args = parser.parse_args()
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    table = run_multiseed(args.config or "configs/quick.yaml", seeds=seeds, quick=bool(args.quick or not args.config))
    print(table)


if __name__ == "__main__":
    main()
