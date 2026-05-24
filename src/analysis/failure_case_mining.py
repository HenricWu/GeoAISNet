"""Failure-case mining for high-error GeoAISNet samples."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.analysis.error_decomposition import append_error_columns
from src.utils.io import save_csv


def mine_failure_cases(df: pd.DataFrame, top_k: int = 12) -> pd.DataFrame:
    """Return the top-k largest residual samples with required report columns."""
    enriched = append_error_columns(df)
    cols = [
        "sample_id",
        "image_path",
        "environment",
        "true_dx",
        "true_dy",
        "pred_dx",
        "pred_dy",
        "correction_residual",
        "match_score",
    ]
    out = enriched.sort_values("correction_residual", ascending=False).head(top_k)[cols].copy()
    out = out.rename(columns={"sample_id": "image_id", "correction_residual": "error"})
    return out


def plot_failure_grid(failures: pd.DataFrame, project_root: str | Path, path: str | Path) -> None:
    """Plot a small grid of failure image patches."""
    n = len(failures)
    cols = min(4, max(1, n))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.4))
    axes_arr = np.atleast_1d(axes).reshape(rows, cols)
    root = Path(project_root)
    for ax in axes_arr.ravel():
        ax.axis("off")
    for ax, (_, row) in zip(axes_arr.ravel(), failures.iterrows()):
        img_path = root / str(row["image_path"])
        if img_path.exists():
            ax.imshow(Image.open(img_path))
        ax.set_title(f"id={row['image_id']} err={row['error']:.2f}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def run_failure_case_mining(
    prediction_csv: str | Path,
    output_csv: str | Path,
    figure_path: str | Path,
    project_root: str | Path,
    top_k: int = 12,
) -> pd.DataFrame:
    """Mine top-k failures and write table plus image grid."""
    df = pd.read_csv(prediction_csv)
    failures = mine_failure_cases(df, top_k=top_k)
    save_csv(failures, output_csv)
    plot_failure_grid(failures, project_root, figure_path)
    return failures
