"""Model ranking helpers for report-friendly comparison tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.io import save_csv


def minmax_score(values: pd.Series, lower_is_better: bool = True) -> pd.Series:
    """Return min-max normalized scores where larger is better."""
    numeric = pd.to_numeric(values, errors="coerce").fillna(values.mean() if len(values) else 0.0)
    lo = float(numeric.min()) if len(numeric) else 0.0
    hi = float(numeric.max()) if len(numeric) else 0.0
    if abs(hi - lo) < 1e-12:
        return pd.Series(np.ones(len(numeric)), index=values.index)
    scaled = (numeric - lo) / (hi - lo)
    return 1.0 - scaled if lower_is_better else scaled


def rank_models(df: pd.DataFrame) -> pd.DataFrame:
    """Rank models by error, speed, and stability-oriented metrics."""
    if df.empty:
        return pd.DataFrame()
    out = df.copy()
    name_col = "method" if "method" in out.columns else "config"
    out["model"] = out[name_col].astype(str)
    out["score_rmse"] = minmax_score(out.get("RMSE_m", pd.Series([0.0] * len(out))), True)
    out["score_mae"] = minmax_score(out.get("MAE_m", pd.Series([0.0] * len(out))), True)
    out["score_time"] = minmax_score(out.get("InferenceTime_s", pd.Series([0.0] * len(out))), True)
    stability_source = out.get("RMSE_std", out.get("std_RMSE_m", pd.Series([0.0] * len(out))))
    out["score_stability"] = minmax_score(stability_source, True)
    out["composite_score"] = (
        0.42 * out["score_rmse"]
        + 0.28 * out["score_mae"]
        + 0.15 * out["score_time"]
        + 0.15 * out["score_stability"]
    )
    out = out.sort_values("composite_score", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out[["rank", "model", "composite_score", "score_rmse", "score_mae", "score_time", "score_stability"]]


def build_model_ranking(tables_dir: str | Path, output_path: str | Path | None = None) -> pd.DataFrame:
    """Read available comparison tables and produce a unified ranking."""
    tables = Path(tables_dir)
    frames: list[pd.DataFrame] = []
    for name in ["table_baselines_extended.csv", "table_5_3_method_comparison.csv", "hyperparameter_sweep.csv"]:
        path = tables / name
        if path.exists():
            df = pd.read_csv(path)
            if "config" in df.columns and "method" not in df.columns:
                df = df.rename(columns={"config": "method"})
            frames.append(df)
    if not frames:
        out = pd.DataFrame()
    else:
        combined = pd.concat(frames, ignore_index=True, sort=False)
        combined = combined.drop_duplicates(subset=["method"], keep="first")
        out = rank_models(combined)
    dest = Path(output_path) if output_path is not None else tables / "model_ranking.csv"
    save_csv(out, dest)
    return out
