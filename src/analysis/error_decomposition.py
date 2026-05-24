"""Error decomposition for GeoAISNet correction predictions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics_extended import angle_to_bin, numeric_bin
from src.utils.io import save_csv


def append_error_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add raw, residual, radial, and angular error columns."""
    out = df.copy()
    out["raw_localization_error"] = np.sqrt((out["corrected_x"] - out["raw_image_x"]) ** 2 + (out["corrected_y"] - out["raw_image_y"]) ** 2)
    out["residual_x"] = out["pred_dx"] - out["true_dx"]
    out["residual_y"] = out["pred_dy"] - out["true_dy"]
    out["correction_residual"] = np.sqrt(out["residual_x"] ** 2 + out["residual_y"] ** 2)
    out["radial_error"] = out["correction_residual"]
    true_angle = np.degrees(np.arctan2(out["true_dy"], out["true_dx"]))
    pred_angle = np.degrees(np.arctan2(out["pred_dy"], out["pred_dx"]))
    out["angular_error"] = np.abs((pred_angle - true_angle + 180.0) % 360.0 - 180.0)
    out["speed_bin"] = [numeric_bin(value, [0, 5, 10, 15, 100], ["0-5", "5-10", "10-15", "15+"]) for value in out["speed"]]
    out["heading_bin"] = [angle_to_bin(value) for value in out["heading"]]
    return out


def _summary_row(group_name: str, group_value: str, group: pd.DataFrame) -> dict[str, float | str | int]:
    """Summarize one error group."""
    return {
        "group": group_name,
        "value": group_value,
        "count": int(len(group)),
        "raw_localization_error": float(group["raw_localization_error"].mean()),
        "correction_residual": float(group["correction_residual"].mean()),
        "x_axis_residual": float(group["residual_x"].mean()),
        "y_axis_residual": float(group["residual_y"].mean()),
        "radial_error": float(group["radial_error"].mean()),
        "angular_error": float(group["angular_error"].mean()),
    }


def decompose_errors(prediction_df: pd.DataFrame) -> pd.DataFrame:
    """Create overall and sliced error decomposition rows."""
    enriched = append_error_columns(prediction_df)
    rows = [_summary_row("overall", "all", enriched)]
    for col, group_name in [("environment", "per_environment"), ("speed_bin", "per_speed_bin"), ("heading_bin", "per_heading_bin")]:
        if col in enriched.columns:
            for value, group in enriched.groupby(col, dropna=False):
                rows.append(_summary_row(group_name, str(value), group))
    return pd.DataFrame(rows)


def run_error_decomposition(prediction_csv: str | Path, output_path: str | Path) -> pd.DataFrame:
    """Read predictions, compute decomposition, and save CSV."""
    df = pd.read_csv(prediction_csv)
    out = decompose_errors(df)
    save_csv(out, output_path)
    return out
