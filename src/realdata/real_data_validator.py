"""Readiness checks for real AIS and remote-sensing inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.realdata.schema import AISSchema, DetectionSchema, LabelSchema
from src.utils.io import save_csv


def assess_real_data_readiness(
    ais_df: pd.DataFrame | None = None,
    detection_df: pd.DataFrame | None = None,
    label_df: pd.DataFrame | None = None,
    image_manifest: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assess whether real data supports strict, weak, or visual use."""
    rows: list[dict[str, Any]] = []
    ais_valid = ais_df is not None and AISSchema.validate_dataframe(ais_df)["is_valid"]
    det_valid = detection_df is not None and DetectionSchema.validate_dataframe(detection_df)["is_valid"]
    label_valid = label_df is not None and LabelSchema.validate_dataframe(label_df)["is_valid"]
    image_valid = image_manifest is not None and not image_manifest.empty
    strict = bool(ais_valid and det_valid and label_valid)
    weak = bool(ais_valid and (det_valid or image_valid))
    visual = bool(image_valid or det_valid)
    rows.append(
        {
            "mode": "strict_supervised_training",
            "is_ready": strict,
            "reason": "requires AIS, detection, and label tables with ground-truth correction offsets",
        }
    )
    rows.append(
        {
            "mode": "weak_candidate_alignment",
            "is_ready": weak,
            "reason": "requires AIS plus detections or image manifest; outputs candidates without supervised labels",
        }
    )
    rows.append(
        {
            "mode": "visualization_only",
            "is_ready": visual,
            "reason": "requires at least image or detection metadata",
        }
    )
    return pd.DataFrame(rows)


def validate_real_data_files(raw_dir: str | Path, out_path: str | Path) -> pd.DataFrame:
    """Load available raw files and write a readiness report."""
    raw = Path(raw_dir)
    ais = pd.read_csv(raw / "ais.csv") if (raw / "ais.csv").exists() else None
    det = pd.read_csv(raw / "detections.csv") if (raw / "detections.csv").exists() else None
    labels = pd.read_csv(raw / "labels.csv") if (raw / "labels.csv").exists() else None
    manifest_path = raw.parent / "processed" / "image_manifest.csv"
    manifest = pd.read_csv(manifest_path) if manifest_path.exists() else None
    report = assess_real_data_readiness(ais, det, labels, manifest)
    save_csv(report, out_path)
    return report
