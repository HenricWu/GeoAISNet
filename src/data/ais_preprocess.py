"""AIS cleaning, interpolation, smoothing, temporal alignment, and feature scaling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from scipy.interpolate import CubicSpline
except Exception:
    CubicSpline = None


def remove_outliers(
    ais_df: pd.DataFrame,
    speed_threshold: float = 35.0,
    jump_threshold: float = 65.0,
    z_threshold: float = 3.5,
) -> pd.DataFrame:
    """Remove AIS points with implausible speed, position jump, or robust z-score."""
    df = ais_df.sort_values(["mmsi", "timestamp"]).copy()
    df["jump"] = (
        df.groupby("mmsi")[["ais_x", "ais_y"]]
        .diff()
        .pow(2)
        .sum(axis=1)
        .pow(0.5)
        .fillna(0.0)
    )
    keep = (df["speed"].abs() <= speed_threshold) & (df["jump"] <= jump_threshold)
    for col in ["ais_x", "ais_y", "speed"]:
        med = float(df[col].median())
        mad = float(np.median(np.abs(df[col] - med)) + 1e-6)
        robust_z = 0.6745 * (df[col] - med) / mad
        keep &= robust_z.abs() <= z_threshold
    return df.loc[keep].drop(columns=["jump"]).reset_index(drop=True)


def interpolate_tracks(ais_df: pd.DataFrame, step_seconds: int = 35, method: str = "linear") -> pd.DataFrame:
    """Interpolate AIS tracks by MMSI on a regular timestamp grid."""
    rows: list[pd.DataFrame] = []
    for _, group in ais_df.sort_values("timestamp").groupby("mmsi"):
        group = group.drop_duplicates("timestamp").sort_values("timestamp")
        if len(group) < 2:
            rows.append(group)
            continue
        times = group["timestamp"].to_numpy(float)
        grid = np.arange(times.min(), times.max() + step_seconds, step_seconds, dtype=float)
        out = pd.DataFrame({"timestamp": grid})
        out["mmsi"] = group["mmsi"].iloc[0]
        for col in ["ais_x", "ais_y", "speed", "course", "heading", "lon", "lat"]:
            values = group[col].to_numpy(float)
            if method == "cubic" and CubicSpline is not None and len(group) >= 4:
                out[col] = CubicSpline(times, values)(grid)
            else:
                out[col] = np.interp(grid, times, values)
        out["environment"] = group["environment"].iloc[0]
        out["sample_id"] = -1
        rows.append(out)
    return pd.concat(rows, ignore_index=True) if rows else ais_df.copy()


def kalman_smooth(ais_df: pd.DataFrame, process_var: float = 1.0, measurement_var: float = 4.0) -> pd.DataFrame:
    """Apply a simple 2D constant-velocity Kalman smoother per vessel."""
    smoothed: list[pd.DataFrame] = []
    for _, group in ais_df.sort_values("timestamp").groupby("mmsi"):
        group = group.copy().reset_index(drop=True)
        if group.empty:
            smoothed.append(group)
            continue
        x = np.array([group.loc[0, "ais_x"], group.loc[0, "ais_y"], 0.0, 0.0], dtype=float)
        p = np.eye(4) * 10.0
        h = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        r = np.eye(2) * measurement_var
        xs, ys = [], []
        prev_t = float(group.loc[0, "timestamp"])
        for _, row in group.iterrows():
            t = float(row["timestamp"])
            dt = max(1.0, t - prev_t)
            prev_t = t
            f = np.array([[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
            q = np.eye(4) * process_var
            x = f @ x
            p = f @ p @ f.T + q
            z = np.array([row["ais_x"], row["ais_y"]], dtype=float)
            y = z - h @ x
            s = h @ p @ h.T + r
            k = p @ h.T @ np.linalg.inv(s)
            x = x + k @ y
            p = (np.eye(4) - k @ h) @ p
            xs.append(x[0])
            ys.append(x[1])
        group["ais_x_smooth"] = xs
        group["ais_y_smooth"] = ys
        smoothed.append(group)
    return pd.concat(smoothed, ignore_index=True) if smoothed else ais_df.copy()


def temporal_align(detections: pd.DataFrame, ais_points: pd.DataFrame, max_dt: float = 90.0) -> pd.DataFrame:
    """Align each remote-sensing detection to the closest AIS point by sample id or timestamp."""
    ais = ais_points.copy()
    ais["timestamp"] = ais["timestamp"].astype(float)
    rows: list[dict[str, Any]] = []
    for _, det in detections.iterrows():
        subset = ais[ais["sample_id"] == det["sample_id"]]
        if subset.empty:
            subset = ais.iloc[(ais["timestamp"] - float(det["timestamp"])).abs().argsort()[:3]]
        idx = (subset["timestamp"] - float(det["timestamp"])).abs().idxmin()
        point = subset.loc[idx]
        dt = float(point["timestamp"] - float(det["timestamp"]))
        if abs(dt) <= max_dt:
            merged = det.to_dict()
            for col in ["mmsi", "lon", "lat", "ais_x", "ais_y", "speed", "course", "heading", "ais_x_smooth", "ais_y_smooth"]:
                merged[col] = point.get(col, point.get(col.replace("_smooth", ""), np.nan))
            merged["dt"] = dt
            rows.append(merged)
    return pd.DataFrame(rows)


def normalize_ais_features(df: pd.DataFrame, image_size: int = 128) -> pd.DataFrame:
    """Create normalized AIS feature columns used by model training."""
    out = df.copy()
    course_rad = np.deg2rad(out["course"].astype(float).to_numpy())
    heading_rad = np.deg2rad(out["heading"].astype(float).to_numpy())
    out["speed_norm"] = (out["speed"].astype(float) - 10.0) / 8.0
    out["course_sin"] = np.sin(course_rad)
    out["course_cos"] = np.cos(course_rad)
    out["heading_sin"] = np.sin(heading_rad)
    out["heading_cos"] = np.cos(heading_rad)
    out["dt_norm"] = out["dt"].astype(float) / 60.0
    out["ais_x_norm"] = (out["ais_x_smooth"].fillna(out["ais_x"]).astype(float) - image_size / 2) / image_size
    out["ais_y_norm"] = (out["ais_y_smooth"].fillna(out["ais_y"]).astype(float) - image_size / 2) / image_size
    return out
