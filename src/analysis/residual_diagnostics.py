"""Residual diagnostics and plots for correction predictions."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.error_decomposition import append_error_columns
from src.utils.io import save_csv


def _skew(values: np.ndarray) -> float:
    centered = values - values.mean()
    std = values.std(ddof=0)
    return 0.0 if std < 1e-12 else float(np.mean((centered / std) ** 3))


def _kurtosis(values: np.ndarray) -> float:
    centered = values - values.mean()
    std = values.std(ddof=0)
    return 0.0 if std < 1e-12 else float(np.mean((centered / std) ** 4) - 3.0)


def residual_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute residual mean, variance, skewness, and kurtosis."""
    enriched = append_error_columns(df)
    rows = []
    for col in ["residual_x", "residual_y", "correction_residual", "angular_error"]:
        values = enriched[col].to_numpy(float)
        rows.append(
            {
                "residual": col,
                "mean": float(values.mean()),
                "variance": float(values.var(ddof=0)),
                "skewness": _skew(values),
                "kurtosis": _kurtosis(values),
                "p95_abs": float(np.percentile(np.abs(values), 95)),
            }
        )
    return pd.DataFrame(rows)


def plot_residual_histogram(df: pd.DataFrame, path: str | Path) -> None:
    """Save residual histogram figure."""
    enriched = append_error_columns(df)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.hist(enriched["residual_x"], bins=20, alpha=0.65, label="x")
    ax.hist(enriched["residual_y"], bins=20, alpha=0.65, label="y")
    ax.set_xlabel("residual / m")
    ax.set_ylabel("count")
    ax.set_title("Residual Histogram")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_residual_xy_scatter(df: pd.DataFrame, path: str | Path) -> None:
    """Save residual scatter with Q-Q style marginal ordering."""
    enriched = append_error_columns(df)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    axes[0].scatter(enriched["residual_x"], enriched["residual_y"], c=enriched["correction_residual"], cmap="viridis", s=28)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].set_xlabel("x residual / m")
    axes[0].set_ylabel("y residual / m")
    axes[0].set_title("Residual XY Scatter")
    sorted_residual = np.sort(enriched["correction_residual"].to_numpy(float))
    theoretical = np.linspace(0, 1, len(sorted_residual), endpoint=False)
    axes[1].plot(theoretical, sorted_residual, marker=".", linestyle="")
    axes[1].set_xlabel("ordered quantile")
    axes[1].set_ylabel("radial residual / m")
    axes[1].set_title("Q-Q Style Residual Profile")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def run_residual_diagnostics(prediction_csv: str | Path, output_csv: str | Path, figures_dir: str | Path) -> pd.DataFrame:
    """Compute residual diagnostics and write table plus figures."""
    df = pd.read_csv(prediction_csv)
    stats = residual_statistics(df)
    save_csv(stats, output_csv)
    plot_residual_histogram(df, Path(figures_dir) / "residual_histogram.png")
    plot_residual_xy_scatter(df, Path(figures_dir) / "residual_xy_scatter.png")
    return stats
