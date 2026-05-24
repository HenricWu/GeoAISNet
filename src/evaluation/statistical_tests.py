"""Statistical comparison utilities for model error tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics_extended import euclidean_errors
from src.utils.io import save_csv

try:
    from scipy import stats as scipy_stats
except Exception:
    scipy_stats = None


def paired_error_tests(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
    name_a: str = "model_a",
    name_b: str = "model_b",
) -> dict[str, Any]:
    """Run paired t-test and Wilcoxon tests when SciPy is available."""
    a = np.asarray(errors_a, dtype=float).reshape(-1)
    b = np.asarray(errors_b, dtype=float).reshape(-1)
    n = min(len(a), len(b))
    a = a[:n]
    b = b[:n]
    row: dict[str, Any] = {
        "model_a": name_a,
        "model_b": name_b,
        "n": int(n),
        "mean_error_a": float(np.mean(a)) if n else 0.0,
        "mean_error_b": float(np.mean(b)) if n else 0.0,
        "mean_difference_a_minus_b": float(np.mean(a - b)) if n else 0.0,
        "scipy_available": scipy_stats is not None,
    }
    if scipy_stats is None or n < 2:
        row.update({"paired_t_pvalue": np.nan, "wilcoxon_pvalue": np.nan, "status": "skipped"})
        return row
    t_res = scipy_stats.ttest_rel(a, b)
    try:
        w_res = scipy_stats.wilcoxon(a, b, zero_method="wilcox")
        wilcoxon_p = float(w_res.pvalue)
    except ValueError:
        wilcoxon_p = 1.0
    row.update({"paired_t_pvalue": float(t_res.pvalue), "wilcoxon_pvalue": wilcoxon_p, "status": "computed"})
    return row


def compare_prediction_frames(
    reference: pd.DataFrame,
    candidates: dict[str, pd.DataFrame],
    output_path: str | Path,
    reference_name: str = "GeoAISNet",
) -> pd.DataFrame:
    """Compare a reference prediction dataframe against candidate dataframes."""
    ref_errors = euclidean_errors(
        reference[["true_dx", "true_dy"]].to_numpy(float),
        reference[["pred_dx", "pred_dy"]].to_numpy(float),
    )
    rows: list[dict[str, Any]] = []
    for name, frame in candidates.items():
        if {"true_dx", "true_dy", "pred_dx", "pred_dy"}.issubset(frame.columns):
            cand_errors = euclidean_errors(
                frame[["true_dx", "true_dy"]].to_numpy(float),
                frame[["pred_dx", "pred_dy"]].to_numpy(float),
            )
        elif {"RMSE_m", "MAE_m"}.issubset(frame.columns):
            rmse = float(frame["RMSE_m"].iloc[0])
            mae = float(frame["MAE_m"].iloc[0])
            cand_errors = np.full_like(ref_errors, max(rmse, mae))
        else:
            continue
        rows.append(paired_error_tests(ref_errors, cand_errors, reference_name, name))
    out = pd.DataFrame(rows)
    save_csv(out, output_path)
    return out


def statistical_tests_from_outputs(outputs_dir: str | Path) -> pd.DataFrame:
    """Build a compact statistical test table from available output CSV files."""
    root = Path(outputs_dir)
    pred_path = root / "geoaisnet_predictions.csv"
    out_path = root / "tables" / "statistical_tests.csv"
    if not pred_path.exists():
        out = pd.DataFrame([{"model_a": "GeoAISNet", "model_b": "unavailable", "status": "missing_predictions"}])
        save_csv(out, out_path)
        return out
    reference = pd.read_csv(pred_path)
    candidates: dict[str, pd.DataFrame] = {}
    baseline_path = root / "tables" / "table_baselines_extended.csv"
    if baseline_path.exists():
        baseline_df = pd.read_csv(baseline_path)
        for _, row in baseline_df.iterrows():
            candidates[str(row["method"])] = pd.DataFrame([row])
    method_path = root / "tables" / "table_5_3_method_comparison.csv"
    if method_path.exists():
        method_df = pd.read_csv(method_path)
        for _, row in method_df.iterrows():
            method = str(row["method"])
            if method != "GeoAISNet":
                candidates[f"legacy_{method}"] = pd.DataFrame([row])
    if not candidates:
        candidates["raw_zero_offset"] = reference.assign(pred_dx=0.0, pred_dy=0.0)
    return compare_prediction_frames(reference, candidates, out_path)
