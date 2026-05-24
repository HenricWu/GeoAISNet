"""Run environment-stratified cross-validation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments.cross_validation import run_cross_validation
from src.utils.config import add_common_args


def main() -> None:
    """CLI entry point."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--folds", type=int, default=None, help="Override number of folds.")
    args = parser.parse_args()
    table = run_cross_validation(args.config or "configs/quick.yaml", quick=bool(args.quick or not args.config), k=args.folds)
    print(table)


if __name__ == "__main__":
    main()
