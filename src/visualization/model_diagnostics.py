"""Model diagnostic figures for training and predictions."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_prediction_vs_target(predictions: pd.DataFrame, path: str | Path) -> None:
    """Plot predicted offsets against target offsets."""
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4))
    for ax, true_col, pred_col, title in [
        (axes[0], "true_dx", "pred_dx", "dx"),
        (axes[1], "true_dy", "pred_dy", "dy"),
    ]:
        ax.scatter(predictions[true_col], predictions[pred_col], s=26, alpha=0.75)
        lo = min(float(predictions[true_col].min()), float(predictions[pred_col].min()))
        hi = max(float(predictions[true_col].max()), float(predictions[pred_col].max()))
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="black", linewidth=1)
        ax.set_xlabel("target / m")
        ax.set_ylabel("prediction / m")
        ax.set_title(f"Prediction vs Target {title}")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_prediction_vs_target_from_csv(prediction_csv: str | Path, output_path: str | Path) -> None:
    """Read prediction CSV and write diagnostic plot."""
    plot_prediction_vs_target(pd.read_csv(prediction_csv), output_path)
