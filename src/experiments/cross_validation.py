"""Environment-stratified cross-validation for correction baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.data.dataset import AIS_FEATURE_COLUMNS, DET_FEATURE_COLUMNS
from src.evaluation.metrics_extended import extended_regression_metrics
from src.models.baselines import RidgeCorrection
from src.utils.config import load_config
from src.utils.io import save_csv


def _feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Build structured feature matrix for cross-validation."""
    return df[AIS_FEATURE_COLUMNS + DET_FEATURE_COLUMNS].to_numpy(float)


def make_stratified_folds(df: pd.DataFrame, k: int, seed: int = 2026) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create environment-stratified folds."""
    if "environment" not in df.columns:
        labels = np.zeros(len(df), dtype=int)
    else:
        labels = df["environment"].astype(str).to_numpy()
    k = max(2, min(int(k), len(df)))
    counts = pd.Series(labels).value_counts()
    min_count = int(counts.min()) if not counts.empty else 1
    if min_count < k:
        k = max(2, min_count)
    splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(df)), labels))


def run_cross_validation(
    config_path: str | Path = "configs/quick.yaml",
    quick: bool = True,
    k: int | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Run stratified K-fold evaluation with a robust structured baseline."""
    cfg = load_config(config_path, quick=quick)
    samples_path = Path(cfg["paths"]["data_processed"]) / "samples.csv"
    if not samples_path.exists():
        raise FileNotFoundError(f"Processed samples missing: {samples_path}")
    df = pd.read_csv(samples_path)
    folds = make_stratified_folds(df, k or (3 if quick else 5), int(cfg["seed"]))
    rows: list[dict[str, float | int]] = []
    for fold_idx, (train_idx, test_idx) in enumerate(folds, start=1):
        train = df.iloc[train_idx]
        test = df.iloc[test_idx]
        model = RidgeCorrection(alpha=1.0)
        model.fit(_feature_matrix(train), train[["true_dx", "true_dy"]].to_numpy(float))
        pred = model.predict(_feature_matrix(test))
        raw_error = np.sqrt((test["corrected_x"] - test["raw_image_x"]) ** 2 + (test["corrected_y"] - test["raw_image_y"]) ** 2)
        metrics = extended_regression_metrics(test[["true_dx", "true_dy"]].to_numpy(float), pred, raw_error)
        rows.append({"fold": fold_idx, "train_size": int(len(train)), "test_size": int(len(test)), **metrics})
    detail = pd.DataFrame(rows)
    numeric = detail.select_dtypes(include=[float, int]).drop(columns=["fold"], errors="ignore")
    summary = {"fold": "mean", "train_size": float(detail["train_size"].mean()), "test_size": float(detail["test_size"].mean())}
    for col in numeric.columns:
        if col not in summary:
            summary[col] = float(numeric[col].mean())
    out = pd.concat([detail, pd.DataFrame([summary])], ignore_index=True)
    dest = Path(output_path) if output_path is not None else Path(cfg["paths"]["tables"]) / "cross_validation_metrics.csv"
    save_csv(out, dest)
    return out
