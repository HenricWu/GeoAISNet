"""Quality reports for standardized real-data tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.realdata.schema import AISSchema, DetectionSchema, LabelSchema, TableSchema
from src.utils.io import save_csv


def column_quality(df: pd.DataFrame, schema: TableSchema) -> pd.DataFrame:
    """Compute missingness and dtype quality for schema columns."""
    rows: list[dict[str, object]] = []
    for spec in schema.columns:
        if spec.name in df.columns:
            series = df[spec.name]
            missing_rate = float(series.isna().mean()) if len(series) else 0.0
            unique_count = int(series.nunique(dropna=True))
            dtype = str(series.dtype)
            present = True
        else:
            missing_rate = 1.0
            unique_count = 0
            dtype = "missing"
            present = False
        rows.append(
            {
                "schema": schema.name,
                "column": spec.name,
                "required": spec.required,
                "present": present,
                "dtype": dtype,
                "missing_rate": missing_rate,
                "unique_count": unique_count,
                "description": spec.description,
            }
        )
    return pd.DataFrame(rows)


def dataset_quality_score(report: pd.DataFrame) -> float:
    """Compute a simple completeness score from a quality report."""
    if report.empty:
        return 0.0
    required = report[report["required"] == True]
    if required.empty:
        return 1.0
    present_score = required["present"].astype(float).mean()
    missing_score = 1.0 - required["missing_rate"].astype(float).mean()
    return float(0.6 * present_score + 0.4 * missing_score)


def build_realdata_quality_report(
    ais: pd.DataFrame | None = None,
    detections: pd.DataFrame | None = None,
    labels: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build a combined quality report for available real-data tables."""
    frames = []
    if ais is not None:
        frames.append(column_quality(ais, AISSchema))
    if detections is not None:
        frames.append(column_quality(detections, DetectionSchema))
    if labels is not None:
        frames.append(column_quality(labels, LabelSchema))
    if not frames:
        return pd.DataFrame(columns=["schema", "column", "required", "present", "dtype", "missing_rate", "unique_count", "description"])
    return pd.concat(frames, ignore_index=True)


def write_realdata_quality_report(
    output_path: str | Path,
    ais: pd.DataFrame | None = None,
    detections: pd.DataFrame | None = None,
    labels: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Write real-data quality report and score row."""
    report = build_realdata_quality_report(ais, detections, labels)
    if not report.empty:
        score_rows = []
        for schema_name, group in report.groupby("schema"):
            score_rows.append(
                {
                    "schema": schema_name,
                    "column": "__quality_score__",
                    "required": False,
                    "present": True,
                    "dtype": "score",
                    "missing_rate": 0.0,
                    "unique_count": 1,
                    "description": f"Completeness score {dataset_quality_score(group):.4f}",
                }
            )
        report = pd.concat([report, pd.DataFrame(score_rows)], ignore_index=True)
    save_csv(report, output_path)
    return report
