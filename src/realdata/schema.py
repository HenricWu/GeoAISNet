"""Schema definitions for real AIS, detection, label, and calibration tables."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class ColumnSpec:
    """Description of a table column expected by a schema."""

    name: str
    dtype: str
    description: str
    required: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Return a dictionary representation."""
        return {
            "name": self.name,
            "dtype": self.dtype,
            "description": self.description,
            "required": self.required,
        }


@dataclass(frozen=True)
class TableSchema:
    """Reusable CSV table schema with dataframe validation."""

    name: str
    columns: tuple[ColumnSpec, ...] = field(default_factory=tuple)

    @property
    def required_columns(self) -> list[str]:
        """Return required column names."""
        return [col.name for col in self.columns if col.required]

    @property
    def optional_columns(self) -> list[str]:
        """Return optional column names."""
        return [col.name for col in self.columns if not col.required]

    def describe(self) -> pd.DataFrame:
        """Return a dataframe describing the schema."""
        return pd.DataFrame([col.to_dict() for col in self.columns])

    def validate_dataframe(self, df: pd.DataFrame, strict_types: bool = False) -> dict[str, Any]:
        """Validate required columns and optionally check simple dtypes."""
        missing = [col for col in self.required_columns if col not in df.columns]
        extra = [col for col in df.columns if col not in self.required_columns + self.optional_columns]
        dtype_warnings: list[str] = []
        if strict_types:
            for spec in self.columns:
                if spec.name not in df.columns:
                    continue
                series = df[spec.name]
                if spec.dtype in {"float", "int"} and not pd.api.types.is_numeric_dtype(series):
                    dtype_warnings.append(f"{spec.name} expected numeric {spec.dtype}")
                if spec.dtype == "str" and pd.api.types.is_numeric_dtype(series):
                    dtype_warnings.append(f"{spec.name} expected string-like values")
        return {
            "schema": self.name,
            "is_valid": len(missing) == 0,
            "missing_columns": missing,
            "extra_columns": extra,
            "dtype_warnings": dtype_warnings,
            "num_rows": int(len(df)),
        }


AISSchema = TableSchema(
    "ais",
    (
        ColumnSpec("sample_id", "int", "Sample identifier shared with image and label records", False),
        ColumnSpec("mmsi", "int", "Vessel MMSI identifier"),
        ColumnSpec("timestamp", "float", "Unix timestamp or parsed seconds"),
        ColumnSpec("lon", "float", "Longitude in degrees"),
        ColumnSpec("lat", "float", "Latitude in degrees"),
        ColumnSpec("ais_x", "float", "Projected x coordinate in local meters", False),
        ColumnSpec("ais_y", "float", "Projected y coordinate in local meters", False),
        ColumnSpec("speed", "float", "Speed over ground"),
        ColumnSpec("course", "float", "Course over ground in degrees"),
        ColumnSpec("heading", "float", "Heading in degrees"),
        ColumnSpec("environment", "str", "Scene condition label", False),
    ),
)

DetectionSchema = TableSchema(
    "detection",
    (
        ColumnSpec("sample_id", "int", "Sample identifier shared with AIS and label records"),
        ColumnSpec("image_path", "str", "Relative path to image patch"),
        ColumnSpec("timestamp", "float", "Image capture timestamp"),
        ColumnSpec("cx", "float", "Rotated box center x"),
        ColumnSpec("cy", "float", "Rotated box center y"),
        ColumnSpec("w", "float", "Rotated box width"),
        ColumnSpec("h", "float", "Rotated box height"),
        ColumnSpec("theta", "float", "Rotated box angle in degrees"),
        ColumnSpec("raw_image_x", "float", "Raw image localization x", False),
        ColumnSpec("raw_image_y", "float", "Raw image localization y", False),
        ColumnSpec("confidence", "float", "Detector confidence", False),
        ColumnSpec("environment", "str", "Scene condition label", False),
    ),
)

LabelSchema = TableSchema(
    "label",
    (
        ColumnSpec("sample_id", "int", "Sample identifier shared with AIS and detection records"),
        ColumnSpec("true_dx", "float", "Ground-truth correction offset x"),
        ColumnSpec("true_dy", "float", "Ground-truth correction offset y"),
        ColumnSpec("corrected_x", "float", "Ground-truth corrected x"),
        ColumnSpec("corrected_y", "float", "Ground-truth corrected y"),
        ColumnSpec("image_id", "str", "Image identifier for strict supervision", False),
        ColumnSpec("timestamp", "float", "Label timestamp when available", False),
        ColumnSpec("environment", "str", "Scene condition label", False),
    ),
)

CalibrationSchema = TableSchema(
    "calibration",
    (
        ColumnSpec("mmsi", "int", "Vessel MMSI identifier"),
        ColumnSpec("lon", "float", "AIS calibration longitude"),
        ColumnSpec("lat", "float", "AIS calibration latitude"),
        ColumnSpec("a", "float", "Image calibration field a", False),
        ColumnSpec("b", "float", "Image calibration field b", False),
        ColumnSpec("c", "float", "Image calibration field c", False),
        ColumnSpec("d", "float", "Image calibration field d", False),
        ColumnSpec("image_id", "str", "Image identifier", False),
        ColumnSpec("timestamp", "float", "Calibration timestamp", False),
    ),
)


def validate_known_schema(name: str, df: pd.DataFrame, strict_types: bool = False) -> dict[str, Any]:
    """Validate a dataframe by a schema name."""
    schemas = {
        "ais": AISSchema,
        "detection": DetectionSchema,
        "detections": DetectionSchema,
        "label": LabelSchema,
        "labels": LabelSchema,
        "calibration": CalibrationSchema,
    }
    if name not in schemas:
        raise ValueError(f"Unknown schema: {name}")
    return schemas[name].validate_dataframe(df, strict_types=strict_types)
