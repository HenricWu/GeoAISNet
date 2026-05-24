"""Cauchy-membership fuzzy matching between rotated detections and AIS points."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.io import save_csv


DEFAULT_WEIGHTS = {
    "alpha": 0.55,
    "beta": 0.25,
    "gamma_weight": 0.20,
    "pos_gamma": 12.0,
    "heading_gamma": 25.0,
    "speed_gamma": 6.0,
}


def cauchy_membership(x: float | np.ndarray, gamma: float) -> float | np.ndarray:
    """Compute Cauchy membership mu = 1 / (1 + (x / gamma)^2)."""
    arr = np.asarray(x, dtype=float)
    mu = 1.0 / (1.0 + (arr / float(gamma)) ** 2)
    return float(mu) if np.isscalar(x) else mu


def angle_diff_deg(a: float, b: float) -> float:
    """Return the smallest absolute angular difference in degrees."""
    return float(abs((a - b + 180.0) % 360.0 - 180.0))


def compute_match_score(det: dict[str, Any] | pd.Series, ais: dict[str, Any] | pd.Series, weights: dict[str, float] | None = None) -> float:
    """Compute weighted fuzzy score for a detection-AIS candidate pair."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    dx = float(det["cx"]) - float(ais.get("ais_x_smooth", ais["ais_x"]))
    dy = float(det["cy"]) - float(ais.get("ais_y_smooth", ais["ais_y"]))
    pos_dist = float(np.sqrt(dx * dx + dy * dy))
    heading_diff = angle_diff_deg(float(det["theta"]), float(ais["heading"]))
    det_speed = float(det.get("speed", ais["speed"]))
    speed_diff = abs(det_speed - float(ais["speed"]))
    mu_pos = cauchy_membership(pos_dist, w["pos_gamma"])
    mu_heading = cauchy_membership(heading_diff, w["heading_gamma"])
    mu_speed = cauchy_membership(speed_diff, w["speed_gamma"])
    return float(w["alpha"] * mu_pos + w["beta"] * mu_heading + w["gamma_weight"] * mu_speed)


def match_detections_to_ais(
    detections: pd.DataFrame,
    ais_points: pd.DataFrame,
    threshold: float = 0.45,
    output_path: str | Path | None = None,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Match detections to AIS points and optionally write matched_pairs.csv."""
    rows: list[dict[str, Any]] = []
    for _, det in detections.iterrows():
        candidates = ais_points[ais_points["sample_id"] == det["sample_id"]]
        if candidates.empty:
            candidates = ais_points.iloc[(ais_points["timestamp"] - det["timestamp"]).abs().argsort()[:5]]
        best_score = -1.0
        best = None
        for _, ais in candidates.iterrows():
            score = compute_match_score(det, ais, weights)
            if score > best_score:
                best_score = score
                best = ais
        if best is not None:
            rows.append(
                {
                    "sample_id": int(det["sample_id"]),
                    "mmsi": int(best["mmsi"]),
                    "det_cx": float(det["cx"]),
                    "det_cy": float(det["cy"]),
                    "ais_x": float(best.get("ais_x_smooth", best["ais_x"])),
                    "ais_y": float(best.get("ais_y_smooth", best["ais_y"])),
                    "match_score": float(best_score),
                    "is_match": bool(best_score >= threshold),
                }
            )
    out = pd.DataFrame(rows)
    if output_path is not None:
        save_csv(out, output_path)
    return out
