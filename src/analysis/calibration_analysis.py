"""Uncertainty calibration analysis for GeoAISNet outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.error_decomposition import append_error_columns
from src.utils.io import save_csv


def proxy_uncertainty(df: pd.DataFrame) -> np.ndarray:
    """Build a deterministic uncertainty proxy from match score and temporal offset."""
    match_component = 1.0 - df.get("match_score", pd.Series(np.ones(len(df)))).to_numpy(float)
    dt_component = np.abs(df.get("dt", pd.Series(np.zeros(len(df)))).to_numpy(float)) / 120.0
    env_component = df.get("environment", pd.Series(["unknown"] * len(df))).astype(str).map({"calm_sea": 0.05, "bad_weather": 0.18, "night": 0.14, "dense_traffic": 0.22}).fillna(0.12).to_numpy(float)
    return np.clip(match_component + 0.35 * dt_component + env_component, 0.0, None)


def calibration_table(df: pd.DataFrame, bins: int = 6) -> pd.DataFrame:
    """Compute binned observed error versus uncertainty coverage."""
    enriched = append_error_columns(df)
    uncertainty = proxy_uncertainty(enriched)
    error = enriched["correction_residual"].to_numpy(float)
    corr = float(np.corrcoef(error, uncertainty)[0, 1]) if len(error) > 1 and np.std(uncertainty) > 1e-12 else 0.0
    order = np.argsort(uncertainty)
    rows: list[dict[str, float | int | str]] = []
    for idx, bucket in enumerate(np.array_split(order, bins), start=1):
        if len(bucket) == 0:
            continue
        threshold = float(np.percentile(error, 75))
        rows.append(
            {
                "bucket": idx,
                "count": int(len(bucket)),
                "mean_uncertainty": float(np.mean(uncertainty[bucket])),
                "mean_error": float(np.mean(error[bucket])),
                "coverage_under_p75_error": float(np.mean(error[bucket] <= threshold)),
                "error_uncertainty_corr": corr,
            }
        )
    return pd.DataFrame(rows)


def plot_reliability(df: pd.DataFrame, path: str | Path) -> None:
    """Plot uncertainty reliability diagram."""
    fig, ax = plt.subplots(figsize=(5.8, 4.5))
    ax.plot(df["mean_uncertainty"], df["mean_error"], marker="o", label="observed")
    if len(df) > 0:
        lo = min(float(df["mean_uncertainty"].min()), float(df["mean_error"].min()))
        hi = max(float(df["mean_uncertainty"].max()), float(df["mean_error"].max()))
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="black", linewidth=1, label="ideal scale")
    ax.set_xlabel("mean uncertainty")
    ax.set_ylabel("mean error / m")
    ax.set_title("Uncertainty Reliability")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def run_calibration_analysis(prediction_csv: str | Path, output_csv: str | Path, figure_path: str | Path) -> pd.DataFrame:
    """Run uncertainty calibration analysis using available prediction outputs."""
    df = pd.read_csv(prediction_csv)
    table = calibration_table(df)
    save_csv(table, output_csv)
    plot_reliability(table, figure_path)
    return table
