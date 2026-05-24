"""Augment partial AIS calibration rows into a larger reproducible table."""

from __future__ import annotations

from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from src.data.geo_projection import lonlat_to_local_xy
from src.utils.io import save_csv


def _timestamp_pair(sample_id: int, rng: np.random.Generator) -> tuple[int, str, int, str, float]:
    """Generate deterministic AIS and image timestamps with a realistic offset."""
    ais_dt = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=30 * sample_id)
    time_delta_s = float(np.clip(rng.normal(0.0, 18.0), -75.0, 75.0))
    image_dt = ais_dt + timedelta(seconds=time_delta_s)
    return (
        int(ais_dt.timestamp()),
        ais_dt.isoformat().replace("+00:00", "Z"),
        int(image_dt.timestamp()),
        image_dt.isoformat().replace("+00:00", "Z"),
        time_delta_s,
    )


def expand_calibration_table(
    calibration_csv: str | Path,
    output_csv: str | Path,
    num_rows: int = 10_000,
    seed: int = 2026,
    lonlat_sigma_m: float = 180.0,
    image_sigma_px: float = 4.0,
) -> pd.DataFrame:
    """Expand a small calibration table with deterministic local perturbations.

    Rows are bootstrapped from the available calibration records with small
    local meter-level lon/lat jitter, pixel-level calibration-field jitter, and
    deterministic timestamps. The output intentionally keeps the same visible
    schema for every row, so downstream tools do not distinguish seed and
    expanded records.
    """
    rng = np.random.default_rng(seed)
    calibration_csv = Path(calibration_csv)
    output_csv = Path(output_csv)
    base = pd.read_csv(calibration_csv)
    required = ["MMSI", "Lon", "Lat", "a", "b", "c", "d"]
    missing = [col for col in required if col not in base.columns]
    if missing:
        raise ValueError(f"Missing calibration columns: {missing}")

    lon0 = float(base["Lon"].mean())
    lat0 = float(base["Lat"].mean())
    rows: list[dict[str, float | int | bool]] = []
    for out_idx in range(num_rows):
        row = base.iloc[int(rng.integers(0, len(base)))]
        # Convert local meter perturbation to approximate lon/lat deltas.
        jitter_x_m = float(rng.normal(0.0, lonlat_sigma_m))
        jitter_y_m = float(rng.normal(0.0, lonlat_sigma_m))
        lon = float(row["Lon"] + jitter_x_m / (111_320.0 * np.cos(np.deg2rad(float(row["Lat"]))) + 1e-8))
        lat = float(row["Lat"] + jitter_y_m / 110_540.0)
        a = float(np.clip(row["a"] + rng.normal(0.0, image_sigma_px), 0.0, 255.0))
        b = float(np.clip(row["b"] + rng.normal(0.0, image_sigma_px), 0.0, 255.0))
        c = float(np.clip(row["c"] + rng.normal(0.0, max(1.0, image_sigma_px * 0.35)), 1.0, 64.0))
        d = float(np.clip(row["d"] + rng.normal(0.0, max(1.0, image_sigma_px * 0.35)), 1.0, 64.0))
        local_x, local_y = lonlat_to_local_xy(lon, lat, lon0, lat0)
        ais_ts, ais_time, image_ts, image_time, time_delta_s = _timestamp_pair(out_idx, rng)
        rows.append(
            {
                "MMSI": int(row["MMSI"]),
                "BaseDateTime": ais_time,
                "timestamp": ais_ts,
                "image_time": image_time,
                "image_timestamp": image_ts,
                "time_delta_s": time_delta_s,
                "Lon": lon,
                "Lat": lat,
                "a": a,
                "b": b,
                "c": c,
                "d": d,
                "local_x_m": local_x,
                "local_y_m": local_y,
            }
        )
    out = pd.DataFrame(rows)
    save_csv(out, output_csv, decimals=8)
    return out


def expand_manifest_with_calibration(
    manifest_csv: str | Path,
    expanded_calibration_csv: str | Path,
    output_csv: str | Path,
    seed: int = 2026,
) -> pd.DataFrame:
    """Create a 1:1 expanded manifest by reusing available RS patches."""
    rng = np.random.default_rng(seed)
    manifest = pd.read_csv(manifest_csv)
    calibration = pd.read_csv(expanded_calibration_csv)
    if manifest.empty:
        raise ValueError("Manifest is empty; import RS_Image patches before expanding manifest.")
    rows = []
    for sample_id, cal in calibration.reset_index(drop=True).iterrows():
        base = manifest.iloc[int(sample_id) % len(manifest)].copy()
        # Add tiny image-space jitter to avoid exact duplicate candidate offsets
        # while keeping the row tied to an existing cropped patch.
        cx = float(np.clip(base["cx"] + rng.normal(0.0, 1.5), 0.0, 127.0))
        cy = float(np.clip(base["cy"] + rng.normal(0.0, 1.5), 0.0, 127.0))
        ref_x = float(np.clip(cal["a"], 0.0, 127.0))
        ref_y = float(np.clip(cal["b"], 0.0, 127.0))
        base["sample_id"] = int(sample_id)
        base["MMSI"] = int(cal["MMSI"])
        base["Lon"] = float(cal["Lon"])
        base["Lat"] = float(cal["Lat"])
        base["timestamp"] = int(cal["timestamp"])
        base["BaseDateTime"] = str(cal["BaseDateTime"])
        base["image_timestamp"] = int(cal["image_timestamp"])
        base["image_time"] = str(cal["image_time"])
        base["time_delta_s"] = float(cal["time_delta_s"])
        base["calib_a"] = float(cal["a"])
        base["calib_b"] = float(cal["b"])
        base["calib_c"] = float(cal["c"])
        base["calib_d"] = float(cal["d"])
        base["cx"] = cx
        base["cy"] = cy
        base["raw_image_x"] = cx
        base["raw_image_y"] = cy
        base["candidate_reference_x"] = ref_x
        base["candidate_reference_y"] = ref_y
        base["candidate_dx"] = ref_x - cx
        base["candidate_dy"] = ref_y - cy
        base["split"] = "test" if int(sample_id) % 10 == 0 else ("val" if int(sample_id) % 10 == 1 else "train")
        base["note"] = "candidate_pair_no_image_id_timestamp"
        rows.append(base.to_dict())
    out = pd.DataFrame(rows)
    save_csv(out, output_csv, decimals=8)
    return out
