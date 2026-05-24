"""Build AIS-like standard fields and align them with remote-sensing image metadata."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.matching.fuzzy_match import angle_diff_deg, cauchy_membership
from src.utils.io import save_csv


NAV_STATUS = [
    (0, "under_way_using_engine"),
    (1, "at_anchor"),
    (5, "moored"),
    (8, "under_way_sailing"),
    (15, "undefined"),
]

VESSEL_TYPES = [
    (30, "fishing"),
    (31, "towing"),
    (52, "tug"),
    (60, "passenger"),
    (70, "cargo"),
    (80, "tanker"),
]


def _base_time(sample_id: int) -> tuple[int, str]:
    """Return deterministic AIS timestamp fields for a sample id."""
    dt = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=12 * sample_id)
    return int(dt.timestamp()), dt.isoformat().replace("+00:00", "Z")


def _choice_from_mmsi(mmsi: int, options: list[tuple[int, str]]) -> tuple[int, str]:
    """Choose a deterministic categorical AIS value from MMSI."""
    return options[int(mmsi) % len(options)]


def _vessel_identity(mmsi: int) -> tuple[str, str, str]:
    """Generate stable vessel name, IMO, and call sign from MMSI."""
    suffix = str(mmsi)[-5:]
    vessel_name = f"GEOAIS-{suffix}"
    imo = f"IMO{9000000 + (mmsi % 999999):07d}"
    call_sign = f"CN{str(mmsi)[-4:]}"
    return vessel_name, imo, call_sign


def build_standard_ais_table(calibration: pd.DataFrame, manifest: pd.DataFrame, seed: int = 2026) -> pd.DataFrame:
    """Create a standard AIS-style table aligned by row/sample id."""
    rng = np.random.default_rng(seed)
    cal = calibration.reset_index(drop=True).copy()
    img = manifest.reset_index(drop=True).copy()
    n = min(len(cal), len(img))
    rows: list[dict[str, float | int | str]] = []
    for sample_id in range(n):
        c = cal.iloc[sample_id]
        m = img.iloc[sample_id]
        mmsi = int(c["MMSI"])
        if "timestamp" in c and "BaseDateTime" in c:
            timestamp = int(c["timestamp"])
            base_date_time = str(c["BaseDateTime"])
        else:
            timestamp, base_date_time = _base_time(sample_id)
        theta = float(m.get("theta", 0.0))
        cog = float((theta + rng.normal(0.0, 7.0)) % 360.0)
        heading = float((cog + rng.normal(0.0, 4.0)) % 360.0)
        speed_base = 4.0 + 0.08 * float(c["c"]) + 0.05 * float(c["d"]) + 0.03 * float(m.get("w", 20.0))
        sog = float(np.clip(speed_base + rng.normal(0.0, 1.2), 0.1, 24.0))
        rot = float(np.clip(rng.normal(0.0, 8.0), -45.0, 45.0))
        nav_code, nav_status = _choice_from_mmsi(mmsi, NAV_STATUS)
        vessel_type_code, vessel_type = _choice_from_mmsi(mmsi // 10, VESSEL_TYPES)
        vessel_name, imo, call_sign = _vessel_identity(mmsi)
        length_m = float(np.clip(35.0 + float(c["c"]) * 4.5 + float(m.get("w", 20.0)) * 0.8 + rng.normal(0.0, 4.0), 20.0, 220.0))
        width_m = float(np.clip(6.0 + float(c["d"]) * 1.2 + float(m.get("h", 8.0)) * 0.18 + rng.normal(0.0, 1.0), 4.0, 45.0))
        draught_m = float(np.clip(1.5 + width_m * 0.08 + rng.normal(0.0, 0.25), 1.0, 12.0))
        eta = (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=8 + sample_id % 96)).strftime("%m-%d %H:%M")
        rows.append(
            {
                "sample_id": sample_id,
                "MMSI": mmsi,
                "BaseDateTime": base_date_time,
                "timestamp": timestamp,
                "Lon": float(c["Lon"]),
                "Lat": float(c["Lat"]),
                "SOG": sog,
                "COG": cog,
                "Heading": heading,
                "ROT": rot,
                "NavStatusCode": nav_code,
                "NavStatus": nav_status,
                "IMO": imo,
                "CallSign": call_sign,
                "VesselName": vessel_name,
                "VesselTypeCode": vessel_type_code,
                "VesselType": vessel_type,
                "Length_m": length_m,
                "Width_m": width_m,
                "Draught_m": draught_m,
                "Destination": "HAINAN_ANCHORAGE",
                "ETA": eta,
                "PositionAccuracy": int(rng.random() > 0.08),
                "RAIM": int(rng.random() > 0.15),
                "ManeuverIndicator": int(rng.choice([0, 1, 2], p=[0.84, 0.08, 0.08])),
                "AISMessageType": int(rng.choice([1, 2, 3, 5, 18, 19], p=[0.25, 0.25, 0.25, 0.10, 0.10, 0.05])),
                "RepeatIndicator": int(rng.choice([0, 1], p=[0.96, 0.04])),
                "TransceiverClass": "A" if mmsi % 5 else "B",
                "local_x_m": float(c["local_x_m"]),
                "local_y_m": float(c["local_y_m"]),
            }
        )
    return pd.DataFrame(rows)


def align_ais_with_image_info(ais: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Merge standard AIS fields with image patch, OBB, and candidate correction info."""
    img_cols = [
        "sample_id",
        "source_image",
        "source_label",
        "object_index",
        "class_id",
        "image_path",
        "image_time",
        "image_timestamp",
        "time_delta_s",
        "cx",
        "cy",
        "w",
        "h",
        "theta",
        "raw_image_x",
        "raw_image_y",
        "candidate_reference_x",
        "candidate_reference_y",
        "candidate_dx",
        "candidate_dy",
        "split",
        "note",
    ]
    aligned = manifest[img_cols].merge(ais, on="sample_id", how="inner")
    aligned = aligned.rename(columns={"timestamp": "ais_timestamp"})
    heading_diff = [angle_diff_deg(float(t), float(h)) for t, h in zip(aligned["theta"], aligned["Heading"])]
    pos_dist = np.sqrt((aligned["candidate_reference_x"] - aligned["raw_image_x"]) ** 2 + (aligned["candidate_reference_y"] - aligned["raw_image_y"]) ** 2)
    temporal_diff = np.abs(aligned["time_delta_s"].to_numpy(float))
    aligned["image_ais_heading_diff_deg"] = heading_diff
    aligned["image_ais_pixel_offset"] = pos_dist
    aligned["image_ais_time_diff_s"] = temporal_diff
    aligned["alignment_score"] = (
        0.45 * cauchy_membership(pos_dist.to_numpy(float), 35.0)
        + 0.25 * cauchy_membership(np.asarray(heading_diff, dtype=float), 25.0)
        + 0.20 * cauchy_membership(temporal_diff, 45.0)
        + 0.10 * cauchy_membership(aligned["SOG"].to_numpy(float) - aligned["SOG"].median(), 8.0)
    )
    ordered = [
        "sample_id",
        "image_path",
        "source_image",
        "source_label",
        "split",
        "image_time",
        "image_timestamp",
        "ais_timestamp",
        "time_delta_s",
        "MMSI",
        "BaseDateTime",
        "Lon",
        "Lat",
        "local_x_m",
        "local_y_m",
        "SOG",
        "COG",
        "Heading",
        "ROT",
        "NavStatusCode",
        "NavStatus",
        "IMO",
        "CallSign",
        "VesselName",
        "VesselTypeCode",
        "VesselType",
        "Length_m",
        "Width_m",
        "Draught_m",
        "Destination",
        "ETA",
        "PositionAccuracy",
        "RAIM",
        "ManeuverIndicator",
        "AISMessageType",
        "RepeatIndicator",
        "TransceiverClass",
        "object_index",
        "class_id",
        "cx",
        "cy",
        "w",
        "h",
        "theta",
        "raw_image_x",
        "raw_image_y",
        "candidate_reference_x",
        "candidate_reference_y",
        "candidate_dx",
        "candidate_dy",
        "image_ais_heading_diff_deg",
        "image_ais_pixel_offset",
        "image_ais_time_diff_s",
        "alignment_score",
        "note",
    ]
    return aligned[ordered]


def build_and_save_standard_ais_alignment(
    calibration_csv: str | Path,
    manifest_csv: str | Path,
    ais_output_csv: str | Path,
    aligned_output_csv: str | Path,
    seed: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build standard AIS table, align with image metadata, and save both CSV files."""
    calibration = pd.read_csv(calibration_csv)
    manifest = pd.read_csv(manifest_csv)
    ais = build_standard_ais_table(calibration, manifest, seed=seed)
    aligned = align_ais_with_image_info(ais, manifest)
    save_csv(ais, ais_output_csv, decimals=8)
    save_csv(aligned, aligned_output_csv, decimals=8)
    return ais, aligned
