"""Report figure generation for GeoAISNet experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig: plt.Figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_correction_vectors(df: pd.DataFrame, path: str | Path, n: int = 40) -> None:
    """Plot raw, true, and predicted corrected positions."""
    sample = df.head(n).copy()
    fig, ax = plt.subplots(figsize=(7, 6))
    raw_x = sample["raw_image_x"].to_numpy()
    raw_y = sample["raw_image_y"].to_numpy()
    true_x = sample["corrected_x"].to_numpy()
    true_y = sample["corrected_y"].to_numpy()
    pred_x = raw_x + sample["pred_dx"].to_numpy()
    pred_y = raw_y + sample["pred_dy"].to_numpy()
    ax.scatter(raw_x, raw_y, s=20, label="raw", alpha=0.7)
    ax.scatter(true_x, true_y, s=20, label="true", alpha=0.7)
    ax.scatter(pred_x, pred_y, s=20, label="pred", alpha=0.7)
    ax.quiver(raw_x, raw_y, pred_x - raw_x, pred_y - raw_y, angles="xy", scale_units="xy", scale=1, width=0.003)
    ax.set_title("GeoAISNet Correction Vectors")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, path)


def plot_method_comparison(df: pd.DataFrame, path: str | Path) -> None:
    """Plot RMSE and MAE for correction methods."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(df))
    ax.bar(x - 0.18, df["RMSE_m"], width=0.36, label="RMSE")
    ax.bar(x + 0.18, df["MAE_m"], width=0.36, label="MAE")
    ax.set_xticks(x)
    ax.set_xticklabels(df["method"], rotation=25, ha="right")
    ax.set_ylabel("error / m")
    ax.set_title("Method Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    _save(fig, path)


def plot_environment_rmse(df: pd.DataFrame, path: str | Path) -> None:
    """Plot RMSE by environment."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(df["environment"], df["RMSE_m"], color=["#4c78a8", "#f58518", "#54a24b", "#b279a2"])
    ax.set_ylabel("RMSE / m")
    ax.set_title("Environment Robustness")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, path)


def plot_ablation_detector(df: pd.DataFrame, path: str | Path) -> None:
    """Plot detector feature ablation F1."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(df["config"], df["F1"], color="#4c78a8")
    ax.set_ylabel("F1")
    ax.set_title("Detector Feature Ablation")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, path)


def plot_ablation_geoaisnet(df: pd.DataFrame, path: str | Path) -> None:
    """Plot GeoAISNet ablation RMSE."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(df["config"], df["RMSE_m"], color="#e45756")
    ax.set_ylabel("RMSE / m")
    ax.set_title("GeoAISNet Framework Ablation")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, path)


def plot_uncertainty_scatter(df: pd.DataFrame, path: str | Path) -> None:
    """Plot uncertainty against prediction error."""
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    ax.scatter(df["MeanUncertainty"], df["RMSE_m"], s=60, alpha=0.8)
    for _, row in df.iterrows():
        ax.annotate(str(row["method"]), (row["MeanUncertainty"], row["RMSE_m"]), fontsize=8)
    ax.set_xlabel("mean uncertainty")
    ax.set_ylabel("RMSE / m")
    ax.set_title("Uncertainty vs Error")
    ax.grid(alpha=0.25)
    _save(fig, path)


def plot_calibration_curve(errors: np.ndarray, uncertainties: np.ndarray, path: str | Path) -> None:
    """Plot a simple uncertainty calibration curve."""
    order = np.argsort(uncertainties)
    errors = np.asarray(errors)[order]
    uncertainties = np.asarray(uncertainties)[order]
    bins = np.array_split(np.arange(len(errors)), 6)
    x_vals = [float(np.mean(uncertainties[idx])) for idx in bins if len(idx) > 0]
    y_vals = [float(np.mean(errors[idx])) for idx in bins if len(idx) > 0]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(x_vals, y_vals, marker="o")
    ax.set_xlabel("predicted uncertainty")
    ax.set_ylabel("observed error / m")
    ax.set_title("Calibration Curve")
    ax.grid(alpha=0.25)
    _save(fig, path)


def plot_training_curve(log_df: pd.DataFrame, path: str | Path) -> None:
    """Plot training and validation loss curves."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(log_df["epoch"], log_df["train_loss"], label="train")
    ax.plot(log_df["epoch"], log_df["val_loss"], label="val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("Training Curve")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, path)
