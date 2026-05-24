"""Metrics for geolocation correction, matching, and grouped evaluation."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd


def _errors(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return Euclidean correction errors per sample."""
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return np.sqrt(np.sum(diff * diff, axis=1))


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error over dx and dy."""
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(diff * diff))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared Euclidean error."""
    return float(np.sqrt(np.mean(_errors(y_true, y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute Euclidean error."""
    return float(np.mean(_errors(y_true, y_pred)))


def median_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Median Euclidean error."""
    return float(np.median(_errors(y_true, y_pred)))


def p95_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """95th percentile Euclidean error."""
    return float(np.percentile(_errors(y_true, y_pred), 95))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return the metric set used in report tables."""
    return {
        "MSE_m": mse(y_true, y_pred),
        "RMSE_m": rmse(y_true, y_pred),
        "MAE_m": mae(y_true, y_pred),
        "MedianError_m": median_error(y_true, y_pred),
        "P95Error_m": p95_error(y_true, y_pred),
    }


def inference_time(fn: Callable[[], object], repeats: int = 3) -> float:
    """Average elapsed seconds for a callable."""
    times = []
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return float(np.mean(times))


def precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute binary precision, recall, and F1."""
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = float(np.sum(y_true & y_pred))
    fp = float(np.sum(~y_true & y_pred))
    fn = float(np.sum(y_true & ~y_pred))
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return {"Precision": precision, "Recall": recall, "F1": f1}


def per_environment_metrics(df: pd.DataFrame, pred_cols: tuple[str, str] = ("pred_dx", "pred_dy")) -> pd.DataFrame:
    """Compute regression metrics for each environment group."""
    rows: list[dict[str, float | str]] = []
    for env, group in df.groupby("environment"):
        y_true = group[["true_dx", "true_dy"]].to_numpy(float)
        y_pred = group[list(pred_cols)].to_numpy(float)
        row: dict[str, float | str] = {"environment": env}
        row.update(regression_metrics(y_true, y_pred))
        rows.append(row)
    order = ["calm_sea", "bad_weather", "night", "dense_traffic"]
    out = pd.DataFrame(rows)
    if not out.empty:
        out["environment"] = pd.Categorical(out["environment"], order, ordered=True)
        out = out.sort_values("environment").reset_index(drop=True)
    return out


def format_metrics_table(df: pd.DataFrame) -> str:
    """Format a dataframe as a Markdown table with rounded numeric values."""
    rounded = df.copy()
    for col in rounded.select_dtypes(include=[float]).columns:
        rounded[col] = rounded[col].map(lambda x: f"{x:.4f}")
    cols = list(rounded.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in rounded.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in cols) + " |")
    return "\n".join(lines)
