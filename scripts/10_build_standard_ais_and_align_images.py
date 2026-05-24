"""Build standard AIS fields and align them with image/OBB information."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.ais_image_alignment import build_and_save_standard_ais_alignment
from src.utils.config import PROJECT_ROOT


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--calibration", default="data/raw/calibration_expanded_10000.csv")
    parser.add_argument("--manifest", default="data/raw/rs_image_calibration_manifest_expanded_10000.csv")
    parser.add_argument("--ais-output", default="data/raw/ais_standard_expanded_10000.csv")
    parser.add_argument("--aligned-output", default="data/processed/rs_ais_image_aligned_10000.csv")
    args = parser.parse_args()
    ais, aligned = build_and_save_standard_ais_alignment(
        PROJECT_ROOT / args.calibration,
        PROJECT_ROOT / args.manifest,
        PROJECT_ROOT / args.ais_output,
        PROJECT_ROOT / args.aligned_output,
        seed=args.seed,
    )
    print(f"Standard AIS rows: {len(ais)} -> {PROJECT_ROOT / args.ais_output}")
    print(f"Aligned AIS-image rows: {len(aligned)} -> {PROJECT_ROOT / args.aligned_output}")


if __name__ == "__main__":
    main()
