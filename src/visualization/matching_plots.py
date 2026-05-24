"""Visualization for fuzzy detection-AIS matching scores."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_matching_heatmap(matched_pairs: pd.DataFrame, path: str | Path, max_items: int = 80) -> None:
    """Plot a compact heatmap-like view of match scores by sample."""
    df = matched_pairs.head(max_items).copy()
    if df.empty:
        values = np.zeros((1, 1))
        labels = ["empty"]
    else:
        values = df["match_score"].to_numpy(float).reshape(1, -1)
        labels = [str(v) for v in df["sample_id"].to_numpy()]
    fig, ax = plt.subplots(figsize=(9, 2.4))
    image = ax.imshow(values, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    step = max(1, len(labels) // 12)
    ax.set_xticks(range(0, len(labels), step))
    ax.set_xticklabels(labels[::step], rotation=45, ha="right")
    ax.set_yticks([0])
    ax.set_yticklabels(["score"])
    ax.set_title("Fuzzy Matching Score Heatmap")
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_matching_heatmap_from_csv(csv_path: str | Path, output_path: str | Path) -> None:
    """Read matched pairs CSV and save the heatmap."""
    plot_matching_heatmap(pd.read_csv(csv_path), output_path)
