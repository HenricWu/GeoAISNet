"""Data artifact validation for demo and processed GeoAISNet datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.dataset import AIS_FEATURE_COLUMNS, DET_FEATURE_COLUMNS


DEMO_FILES = ["ais.csv", "detections.csv", "labels.csv", "meta.json"]
PROCESSED_COLUMNS = {
    "sample_id",
    "image_path",
    "split",
    "true_dx",
    "true_dy",
    "environment",
    *AIS_FEATURE_COLUMNS,
    *DET_FEATURE_COLUMNS,
}


def _row(check: str, ok: bool, detail: str) -> dict[str, object]:
    return {"check": check, "status": "PASS" if ok else "FAIL", "detail": detail}


def validate_demo_data(project_root: str | Path) -> pd.DataFrame:
    """Validate demo CSVs and images."""
    root = Path(project_root)
    demo = root / "data" / "demo"
    rows = [_row(f"demo.{name}", (demo / name).exists(), str(demo / name)) for name in DEMO_FILES]
    image_dir = demo / "images"
    images = list(image_dir.glob("*.png")) if image_dir.exists() else []
    rows.append(_row("demo.images", len(images) > 0, f"{len(images)} png files"))
    return pd.DataFrame(rows)


def validate_processed_samples(project_root: str | Path) -> pd.DataFrame:
    """Validate processed samples.csv structure and split coverage."""
    root = Path(project_root)
    path = root / "data" / "processed" / "samples.csv"
    rows: list[dict[str, object]] = [_row("processed.samples_exists", path.exists(), str(path))]
    if not path.exists():
        return pd.DataFrame(rows)
    df = pd.read_csv(path)
    missing = sorted(PROCESSED_COLUMNS - set(df.columns))
    rows.append(_row("processed.required_columns", not missing, ",".join(missing) if missing else "all required columns present"))
    target_has_nan = df[["true_dx", "true_dy"]].isna().any().any() if {"true_dx", "true_dy"}.issubset(df.columns) else True
    rows.append(_row("processed.target_no_nan", not bool(target_has_nan), "true_dx/true_dy checked"))
    if "split" in df.columns:
        counts = df["split"].value_counts().to_dict()
        for split in ["train", "val", "test"]:
            rows.append(_row(f"processed.split_{split}_nonempty", counts.get(split, 0) > 0, str(counts.get(split, 0))))
    if "image_path" in df.columns:
        sample = df["image_path"].head(20)
        exists = [(root / str(path_value)).exists() for path_value in sample]
        rows.append(_row("processed.sample_images_exist", all(exists), f"{sum(exists)}/{len(exists)} checked"))
    return pd.DataFrame(rows)


def validate_all_data(project_root: str | Path) -> pd.DataFrame:
    """Run all data validation checks."""
    return pd.concat([validate_demo_data(project_root), validate_processed_samples(project_root)], ignore_index=True)
