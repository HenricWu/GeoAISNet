"""Sliced robustness analysis for GeoAISNet predictions."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.error_decomposition import append_error_columns
from src.evaluation.metrics_extended import numeric_bin
from src.utils.io import save_csv


def add_robustness_slices(df: pd.DataFrame) -> pd.DataFrame:
    """Add grouping columns for robustness analysis."""
    out = append_error_columns(df)
    out["noise_group"] = out["environment"].astype(str).map({"calm_sea": "low", "night": "medium", "bad_weather": "high", "dense_traffic": "structured"}).fillna("unknown")
    out["time_delta_group"] = [numeric_bin(abs(value), [0, 5, 15, 30, 10_000], ["0-5s", "5-15s", "15-30s", "30s+"]) for value in out.get("dt", pd.Series(np.zeros(len(out))))]
    out["match_score_group"] = [numeric_bin(value, [0, 0.4, 0.6, 0.8, 1.1], ["low", "medium", "high", "very_high"]) for value in out.get("match_score", pd.Series(np.ones(len(out))))]
    return out


def robustness_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute sliced robustness metrics."""
    sliced = add_robustness_slices(df)
    rows: list[dict[str, float | str | int]] = []
    for col in ["environment", "noise_group", "time_delta_group", "match_score_group"]:
        for value, group in sliced.groupby(col, dropna=False):
            err = group["correction_residual"].to_numpy(float)
            rows.append(
                {
                    "slice": col,
                    "value": str(value),
                    "count": int(len(group)),
                    "RMSE_m": float(np.sqrt(np.mean(err**2))),
                    "MAE_m": float(np.mean(err)),
                    "P90Error_m": float(np.percentile(err, 90)),
                }
            )
    return pd.DataFrame(rows)


def plot_robustness(table: pd.DataFrame, path: str | Path) -> None:
    """Plot robustness metrics for key slices."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    shown = table[table["slice"].isin(["environment", "match_score_group"])].copy()
    shown["label"] = shown["slice"] + ":" + shown["value"]
    ax.bar(shown["label"], shown["RMSE_m"], color="#f58518")
    ax.set_ylabel("RMSE / m")
    ax.set_title("Robustness Slices")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def run_robustness_report(prediction_csv: str | Path, output_csv: str | Path, figure_path: str | Path) -> pd.DataFrame:
    """Run sliced robustness analysis."""
    df = pd.read_csv(prediction_csv)
    table = robustness_metrics(df)
    save_csv(table, output_csv)
    plot_robustness(table, figure_path)
    return table
