"""Standardize real AIS field names and timestamps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.io import save_csv


AIS_COLUMN_ALIASES = {
    "MMSI": "mmsi",
    "mmsi": "mmsi",
    "Lon": "lon",
    "lon": "lon",
    "longitude": "lon",
    "Longitude": "lon",
    "LAT": "lat",
    "Lat": "lat",
    "lat": "lat",
    "latitude": "lat",
    "Latitude": "lat",
    "SOG": "speed",
    "sog": "speed",
    "speed": "speed",
    "Speed": "speed",
    "COG": "course",
    "cog": "course",
    "course": "course",
    "Course": "course",
    "Heading": "heading",
    "heading": "heading",
    "BaseDateTime": "timestamp",
    "datetime": "timestamp",
    "time": "timestamp",
    "timestamp": "timestamp",
    "Timestamp": "timestamp",
}


def standardize_ais_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename common AIS fields to the canonical project schema."""
    rename = {col: AIS_COLUMN_ALIASES[col] for col in df.columns if col in AIS_COLUMN_ALIASES}
    out = df.rename(columns=rename).copy()
    if "mmsi" in out.columns:
        out["mmsi"] = pd.to_numeric(out["mmsi"], errors="coerce").astype("Int64")
    for col in ["lon", "lat", "speed", "course", "heading"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def parse_timestamp_column(df: pd.DataFrame, column: str = "timestamp") -> pd.DataFrame:
    """Parse timestamp values into seconds since Unix epoch when needed."""
    out = df.copy()
    if column not in out.columns:
        out[column] = np.arange(len(out), dtype=float)
        return out
    series = out[column]
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() > 0.8:
        out[column] = numeric.astype(float)
        return out
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    out[column] = parsed.view("int64") / 1_000_000_000
    out.loc[parsed.isna(), column] = np.nan
    return out


def fill_missing_motion_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Fill optional motion fields with neutral defaults used by matching."""
    out = df.copy()
    defaults: dict[str, Any] = {"speed": 0.0, "course": 0.0, "heading": 0.0}
    for col, value in defaults.items():
        if col not in out.columns:
            out[col] = value
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(value)
    return out


def standardize_ais_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply column renaming, timestamp parsing, and default motion fields."""
    out = standardize_ais_columns(df)
    out = parse_timestamp_column(out)
    out = fill_missing_motion_fields(out)
    if "sample_id" not in out.columns:
        out["sample_id"] = np.arange(len(out), dtype=int)
    return out


def standardize_ais_csv(input_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    """Read, standardize, and write an AIS CSV file."""
    df = pd.read_csv(input_path)
    out = standardize_ais_dataframe(df)
    save_csv(out, output_path)
    return out
