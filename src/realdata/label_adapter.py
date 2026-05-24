"""Adapt real label or calibration tables without fabricating supervision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.realdata.ais_standardizer import standardize_ais_dataframe
from src.realdata.schema import CalibrationSchema, LabelSchema
from src.utils.io import save_csv


def normalize_label_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common label field aliases."""
    aliases = {
        "dx": "true_dx",
        "dy": "true_dy",
        "x_corrected": "corrected_x",
        "y_corrected": "corrected_y",
        "image": "image_id",
        "ImageID": "image_id",
        "MMSI": "mmsi",
        "Lon": "lon",
        "Lat": "lat",
    }
    rename = {col: aliases[col] for col in df.columns if col in aliases}
    out = df.rename(columns=rename).copy()
    if {"mmsi", "lon", "lat"}.issubset(out.columns):
        out = standardize_ais_dataframe(out)
    return out


def infer_label_mode(df: pd.DataFrame) -> dict[str, Any]:
    """Infer whether labels support strict supervised training."""
    normalized = normalize_label_columns(df)
    strict_validation = LabelSchema.validate_dataframe(normalized)
    calibration_validation = CalibrationSchema.validate_dataframe(normalized)
    has_identity = "image_id" in normalized.columns or "sample_id" in normalized.columns
    has_time = "timestamp" in normalized.columns
    has_offsets = {"true_dx", "true_dy"}.issubset(normalized.columns)
    if strict_validation["is_valid"] and has_identity:
        mode = "strict_supervised"
        warnings: list[str] = []
    elif calibration_validation["is_valid"]:
        mode = "candidate_only"
        warnings = ["Calibration data lacks full supervised offsets or image-time identity."]
    elif has_offsets and not has_identity:
        mode = "candidate_only"
        warnings = ["Offsets are present but image identity is missing."]
    else:
        mode = "visualization_only"
        warnings = ["Label table does not satisfy strict or candidate alignment requirements."]
    if not has_time:
        warnings.append("timestamp missing; time-window matching will be limited.")
    return {
        "mode": mode,
        "has_identity": bool(has_identity),
        "has_timestamp": bool(has_time),
        "has_offsets": bool(has_offsets),
        "warnings": warnings,
        "strict_validation": strict_validation,
        "calibration_validation": calibration_validation,
    }


def adapt_label_csv(input_path: str | Path, output_path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize a label/calibration CSV and return its inferred mode."""
    df = pd.read_csv(input_path)
    out = normalize_label_columns(df)
    mode = infer_label_mode(out)
    out["label_mode"] = mode["mode"]
    save_csv(out, output_path)
    return out, mode
