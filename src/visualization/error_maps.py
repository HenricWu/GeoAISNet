"""Error-map and vector-field visualizations."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_error_vector_field(predictions: pd.DataFrame, path: str | Path, max_items: int = 100) -> None:
    """Plot raw, true, predicted positions and residual vectors."""
    df = predictions.head(max_items).copy()
    raw_x = df["raw_image_x"]
    raw_y = df["raw_image_y"]
    true_x = df["corrected_x"]
    true_y = df["corrected_y"]
    pred_x = raw_x + df["pred_dx"]
    pred_y = raw_y + df["pred_dy"]
    fig, ax = plt.subplots(figsize=(6.5, 5.8))
    ax.scatter(raw_x, raw_y, s=20, alpha=0.5, label="raw")
    ax.scatter(true_x, true_y, s=24, alpha=0.75, label="true")
    ax.scatter(pred_x, pred_y, s=24, alpha=0.75, label="pred")
    ax.quiver(pred_x, pred_y, true_x - pred_x, true_y - pred_y, angles="xy", scale_units="xy", scale=1, width=0.003, color="#e45756", alpha=0.75)
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_title("Error Vector Field")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_error_vector_field_from_csv(prediction_csv: str | Path, output_path: str | Path) -> None:
    """Read predictions and save vector-field figure."""
    plot_error_vector_field(pd.read_csv(prediction_csv), output_path)
