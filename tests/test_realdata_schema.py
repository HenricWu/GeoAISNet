"""Tests for real-data schema and standardization."""

from __future__ import annotations

import pandas as pd

from src.realdata.ais_standardizer import standardize_ais_dataframe
from src.realdata.schema import AISSchema, CalibrationSchema


def test_ais_schema_validation_and_standardization() -> None:
    """AIS aliases are normalized and validate against schema."""
    raw = pd.DataFrame({"MMSI": [1], "Lon": [121.0], "Lat": [31.0], "SOG": [5.0], "COG": [90.0], "Heading": [91.0], "BaseDateTime": ["2026-01-01T00:00:00Z"]})
    out = standardize_ais_dataframe(raw)
    assert {"mmsi", "lon", "lat", "speed", "course", "heading", "timestamp"}.issubset(out.columns)
    assert AISSchema.validate_dataframe(out)["is_valid"]


def test_calibration_schema_accepts_partial_table() -> None:
    """Calibration schema accepts MMSI/Lon/Lat style records after rename."""
    df = pd.DataFrame({"mmsi": [1], "lon": [121.0], "lat": [31.0], "a": [0.1]})
    assert CalibrationSchema.validate_dataframe(df)["is_valid"]
