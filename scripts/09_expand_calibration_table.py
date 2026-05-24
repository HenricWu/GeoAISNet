"""Expand the partial calibration table to a larger reproducible dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.calibration_augment import expand_calibration_table, expand_manifest_with_calibration
from src.utils.config import PROJECT_ROOT


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--input", default="data/raw/calibration_partial.csv")
    parser.add_argument("--manifest", default="data/raw/rs_image_calibration_manifest.csv")
    parser.add_argument("--output", default="data/raw/calibration_expanded_10000.csv")
    parser.add_argument("--manifest-output", default="data/raw/rs_image_calibration_manifest_expanded_10000.csv")
    args = parser.parse_args()

    input_csv = PROJECT_ROOT / args.input
    manifest_csv = PROJECT_ROOT / args.manifest
    output_csv = PROJECT_ROOT / args.output
    manifest_output = PROJECT_ROOT / args.manifest_output
    expanded = expand_calibration_table(input_csv, output_csv, num_rows=args.rows, seed=args.seed)
    expanded_manifest = expand_manifest_with_calibration(manifest_csv, output_csv, manifest_output, seed=args.seed)
    print(f"Expanded calibration rows: {len(expanded)} -> {output_csv}")
    print(f"Expanded manifest rows: {len(expanded_manifest)} -> {manifest_output}")


if __name__ == "__main__":
    main()
