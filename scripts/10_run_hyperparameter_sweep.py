"""Run a bounded GeoAISNet hyperparameter sweep."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments.hyperparameter_sweep import run_hyperparameter_sweep
from src.utils.config import add_common_args


def main() -> None:
    """CLI entry point."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    table = run_hyperparameter_sweep(args.config or "configs/quick.yaml", quick=bool(args.quick or not args.config))
    print(table)


if __name__ == "__main__":
    main()
