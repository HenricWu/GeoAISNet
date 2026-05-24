"""Extended geolocation correction metrics used by reports and audits."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd


def as_2d_array(values: np.ndarray | pd.DataFrame | Iterable[Iterable[float]]) -> np.ndarray:
    """Convert input values to a two-column floating point array."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected an array with shape [n, 2], got {arr.shape}")
    return arr


def euclidean_errors(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return per-sample Euclidean errors."""
    true = as_2d_array(y_true)
    pred = as_2d_array(y_pred)
    return np.sqrt(np.sum((true - pred) ** 2, axis=1))


def vector_angle_errors(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return absolute angular differences between true and predicted correction vectors."""
    true = as_2d_array(y_true)
    pred = as_2d_array(y_pred)
    true_angle = np.degrees(np.arctan2(true[:, 1], true[:, 0]))
    pred_angle = np.degrees(np.arctan2(pred[:, 1], pred[:, 0]))
    return np.abs((true_angle - pred_angle + 180.0) % 360.0 - 180.0)


def success_rate(errors: np.ndarray, threshold: float) -> float:
    """Return fraction of samples with error not larger than a threshold."""
    if len(errors) == 0:
        return 0.0
    return float(np.mean(np.asarray(errors, dtype=float) <= float(threshold)))


def improvement_ratio(raw_errors: np.ndarray | None, corrected_errors: np.ndarray) -> float:
    """Return relative improvement over raw localization error."""
    corrected = np.asarray(corrected_errors, dtype=float)
    if raw_errors is None:
        return 0.0
    raw = np.asarray(raw_errors, dtype=float)
    raw_mean = float(np.mean(raw)) if len(raw) else 0.0
    if raw_mean <= 1e-8:
        return 0.0
    return float((raw_mean - float(np.mean(corrected))) / raw_mean)


def extended_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    raw_error: np.ndarray | None = None,
    scale: float | None = None,
) -> dict[str, float]:
    """Compute an expanded set of correction metrics.

    The function keeps the original report metrics while adding tail errors,
    signed bias, angular consistency, raw-error improvement and thresholded
    success rates. All metrics are deterministic and computed from inputs.
    """
    true = as_2d_array(y_true)
    pred = as_2d_array(y_pred)
    errors = euclidean_errors(true, pred)
    squared = np.sum((true - pred) ** 2, axis=1)
    if scale is None:
        scale = float(np.sqrt(np.mean(np.sum(true**2, axis=1)))) if len(true) else 1.0
    scale = max(float(scale), 1e-8)
    angle = vector_angle_errors(true, pred)
    diff = pred - true
    raw_arr = None if raw_error is None else np.asarray(raw_error, dtype=float)
    return {
        "MSE_m": float(np.mean(squared)) if len(errors) else 0.0,
        "RMSE_m": float(np.sqrt(np.mean(squared))) if len(errors) else 0.0,
        "MAE_m": float(np.mean(errors)) if len(errors) else 0.0,
        "NRMSE": float(np.sqrt(np.mean(squared)) / scale) if len(errors) else 0.0,
        "MeanRadialError_m": float(np.mean(errors)) if len(errors) else 0.0,
        "MaxError_m": float(np.max(errors)) if len(errors) else 0.0,
        "P50Error_m": float(np.percentile(errors, 50)) if len(errors) else 0.0,
        "P75Error_m": float(np.percentile(errors, 75)) if len(errors) else 0.0,
        "P90Error_m": float(np.percentile(errors, 90)) if len(errors) else 0.0,
        "P95Error_m": float(np.percentile(errors, 95)) if len(errors) else 0.0,
        "P99Error_m": float(np.percentile(errors, 99)) if len(errors) else 0.0,
        "SignedBiasX_m": float(np.mean(diff[:, 0])) if len(errors) else 0.0,
        "SignedBiasY_m": float(np.mean(diff[:, 1])) if len(errors) else 0.0,
        "VectorAngleError_deg": float(np.mean(angle)) if len(angle) else 0.0,
        "ImprovementRatioOverRaw": improvement_ratio(raw_arr, errors),
        "SuccessRate_1m": success_rate(errors, 1.0),
        "SuccessRate_2m": success_rate(errors, 2.0),
        "SuccessRate_5m": success_rate(errors, 5.0),
    }


def metrics_by_group(
    df: pd.DataFrame,
    group_col: str,
    true_cols: tuple[str, str] = ("true_dx", "true_dy"),
    pred_cols: tuple[str, str] = ("pred_dx", "pred_dy"),
) -> pd.DataFrame:
    """Compute extended metrics for each group in a dataframe."""
    rows: list[dict[str, float | str]] = []
    if df.empty or group_col not in df.columns:
        return pd.DataFrame(rows)
    for name, group in df.groupby(group_col, dropna=False):
        true = group[list(true_cols)].to_numpy(float)
        pred = group[list(pred_cols)].to_numpy(float)
        raw = None
        if {"raw_image_x", "raw_image_y", "corrected_x", "corrected_y"}.issubset(group.columns):
            raw = np.sqrt((group["corrected_x"] - group["raw_image_x"]) ** 2 + (group["corrected_y"] - group["raw_image_y"]) ** 2)
        row: dict[str, float | str] = {group_col: str(name)}
        row.update(extended_regression_metrics(true, pred, raw))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_metric_frame(df: pd.DataFrame, metric_cols: list[str] | None = None) -> dict[str, float]:
    """Summarize metric columns with mean and standard deviation."""
    if metric_cols is None:
        metric_cols = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
    summary: dict[str, float] = {}
    for col in metric_cols:
        values = pd.to_numeric(df[col], errors="coerce").dropna()
        if values.empty:
            summary[f"{col}_mean"] = 0.0
            summary[f"{col}_std"] = 0.0
        else:
            summary[f"{col}_mean"] = float(values.mean())
            summary[f"{col}_std"] = float(values.std(ddof=0))
    return summary


def angle_to_bin(angle_deg: float, width: float = 45.0) -> str:
    """Convert a heading angle into a readable fixed-width bin."""
    value = float(angle_deg) % 360.0
    start = math.floor(value / width) * width
    end = start + width
    return f"{int(start):03d}-{int(end):03d}"


def numeric_bin(value: float, bins: list[float], labels: list[str]) -> str:
    """Assign a numeric value to a configured bin label."""
    if len(labels) != len(bins) - 1:
        raise ValueError("labels must be one shorter than bin edges")
    val = float(value)
    for idx in range(len(labels)):
        if bins[idx] <= val < bins[idx + 1]:
            return labels[idx]
    return labels[-1] if val >= bins[-1] else labels[0]
