"""AIS trajectory visualization before and after cleaning or smoothing."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_ais_cleaning_trajectory(raw_ais: pd.DataFrame, smooth_ais: pd.DataFrame, path: str | Path) -> None:
    """Plot raw and smoothed AIS trajectories."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    if not raw_ais.empty and {"ais_x", "ais_y"}.issubset(raw_ais.columns):
        ax.plot(raw_ais["ais_x"], raw_ais["ais_y"], marker=".", linestyle="-", alpha=0.45, label="raw")
    if not smooth_ais.empty:
        x_col = "ais_x_smooth" if "ais_x_smooth" in smooth_ais.columns else "ais_x"
        y_col = "ais_y_smooth" if "ais_y_smooth" in smooth_ais.columns else "ais_y"
        if {x_col, y_col}.issubset(smooth_ais.columns):
            ax.plot(smooth_ais[x_col], smooth_ais[y_col], marker=".", linestyle="-", linewidth=1.5, label="cleaned")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_title("AIS Cleaning Trajectory")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_from_demo_files(ais_csv: str | Path, output_path: str | Path) -> None:
    """Build a trajectory plot from demo AIS CSV."""
    from src.data.ais_preprocess import kalman_smooth, remove_outliers

    raw = pd.read_csv(ais_csv)
    clean = remove_outliers(raw)
    smooth = kalman_smooth(clean)
    plot_ais_cleaning_trajectory(raw.head(120), smooth.head(120), output_path)
