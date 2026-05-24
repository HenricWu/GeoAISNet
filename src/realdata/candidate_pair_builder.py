"""Build candidate AIS-image alignment pairs when strict labels are unavailable."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.io import save_csv


def _distance(a_x: float, a_y: float, b_x: float, b_y: float) -> float:
    return float(np.sqrt((a_x - b_x) ** 2 + (a_y - b_y) ** 2))


def candidate_score(spatial_m: float, time_s: float, same_mmsi: bool) -> float:
    """Compute a bounded candidate alignment score."""
    spatial_score = 1.0 / (1.0 + spatial_m / 50.0)
    time_score = 1.0 / (1.0 + abs(time_s) / 300.0)
    mmsi_score = 1.0 if same_mmsi else 0.4
    return float(0.48 * spatial_score + 0.34 * time_score + 0.18 * mmsi_score)


def build_candidate_pairs(
    ais_df: pd.DataFrame,
    image_or_detection_df: pd.DataFrame,
    max_pairs_per_image: int = 5,
    time_window_s: float = 900.0,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Build weak candidate pairs from shared MMSI, space, and time cues."""
    if ais_df.empty or image_or_detection_df.empty:
        out = pd.DataFrame()
        if output_path is not None:
            save_csv(out, output_path)
        return out
    ais = ais_df.copy()
    det = image_or_detection_df.copy()
    if "timestamp" not in det.columns:
        det["timestamp"] = ais["timestamp"].median() if "timestamp" in ais.columns else 0.0
    for col in ["ais_x", "ais_y"]:
        if col not in ais.columns:
            ais[col] = 0.0
    for col in ["cx", "cy"]:
        if col not in det.columns:
            det[col] = 0.0
    rows: list[dict[str, object]] = []
    for _, image in det.iterrows():
        candidates = ais
        if "timestamp" in ais.columns:
            dt_all = (candidates["timestamp"].astype(float) - float(image.get("timestamp", 0.0))).abs()
            candidates = candidates.loc[dt_all <= time_window_s]
        if "mmsi" in image and "mmsi" in candidates.columns:
            same = candidates[candidates["mmsi"].astype(str) == str(image["mmsi"])]
            if not same.empty:
                candidates = same
        scored: list[dict[str, object]] = []
        for _, point in candidates.iterrows():
            spatial = _distance(float(point.get("ais_x", 0.0)), float(point.get("ais_y", 0.0)), float(image.get("cx", 0.0)), float(image.get("cy", 0.0)))
            dt = float(point.get("timestamp", 0.0)) - float(image.get("timestamp", 0.0))
            same_mmsi = "mmsi" in image and "mmsi" in point and str(image["mmsi"]) == str(point["mmsi"])
            scored.append(
                {
                    "image_id": str(image.get("image_id", image.get("sample_id", image.get("image_path", "")))),
                    "sample_id": int(image.get("sample_id", -1)) if pd.notna(image.get("sample_id", -1)) else -1,
                    "mmsi": str(point.get("mmsi", "")),
                    "ais_timestamp": float(point.get("timestamp", 0.0)),
                    "image_timestamp": float(image.get("timestamp", 0.0)),
                    "time_delta_s": dt,
                    "spatial_distance": spatial,
                    "candidate_score": candidate_score(spatial, dt, same_mmsi),
                    "candidate_only": True,
                }
            )
        rows.extend(sorted(scored, key=lambda item: float(item["candidate_score"]), reverse=True)[:max_pairs_per_image])
    out = pd.DataFrame(rows)
    if output_path is not None:
        save_csv(out, output_path)
    return out
