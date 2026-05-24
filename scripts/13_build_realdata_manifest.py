"""Build real-data manifests and readiness reports."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.realdata.manifest_builder import build_realdata_manifest
from src.realdata.quality_report import write_realdata_quality_report
from src.utils.config import add_common_args


def main() -> None:
    """CLI entry point."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--raw-dir", default="data/raw", help="Raw real-data directory.")
    parser.add_argument("--out-dir", default="data/processed", help="Processed output directory.")
    args = parser.parse_args()
    outputs = build_realdata_manifest(Path(args.raw_dir), Path(args.out_dir))
    import pandas as pd

    out_dir = Path(args.out_dir)
    ais_path = out_dir / "real_ais_standardized.csv"
    det_path = out_dir / "real_detections.csv"
    label_path = out_dir / "real_labels_adapted.csv"
    write_realdata_quality_report(
        out_dir / "real_data_quality_report.csv",
        pd.read_csv(ais_path) if ais_path.exists() else None,
        pd.read_csv(det_path) if det_path.exists() else None,
        pd.read_csv(label_path) if label_path.exists() else None,
    )
    for key, path in outputs.items():
        print(f"{key}: {path}")


if __name__ == "__main__":
    main()
