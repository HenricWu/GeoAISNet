"""Build a unified real-data manifest from raw AIS, images, detections, and labels."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.realdata.ais_standardizer import standardize_ais_dataframe
from src.realdata.candidate_pair_builder import build_candidate_pairs
from src.realdata.image_manifest import build_manifest_from_raw_dir
from src.realdata.label_adapter import infer_label_mode, normalize_label_columns
from src.realdata.real_data_validator import assess_real_data_readiness
from src.utils.io import save_csv


def _read_csv_if_exists(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def build_realdata_manifest(raw_dir: str | Path, out_dir: str | Path) -> dict[str, Path]:
    """Build standardized real-data manifest files without inventing labels."""
    raw = Path(raw_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    ais_raw = _read_csv_if_exists(raw / "ais.csv")
    detections = _read_csv_if_exists(raw / "detections.csv")
    labels_raw = _read_csv_if_exists(raw / "labels.csv")
    if not ais_raw.empty:
        ais = standardize_ais_dataframe(ais_raw)
        outputs["ais_standardized"] = out / "real_ais_standardized.csv"
        save_csv(ais, outputs["ais_standardized"])
    else:
        ais = pd.DataFrame()
    if not labels_raw.empty:
        labels = normalize_label_columns(labels_raw)
        label_mode = infer_label_mode(labels)
        labels["label_mode"] = label_mode["mode"]
        outputs["labels_adapted"] = out / "real_labels_adapted.csv"
        save_csv(labels, outputs["labels_adapted"])
    else:
        labels = pd.DataFrame()
    image_manifest = build_manifest_from_raw_dir(raw, out)
    outputs["image_manifest"] = out / "image_manifest.csv"
    if not detections.empty:
        outputs["detections"] = out / "real_detections.csv"
        save_csv(detections, outputs["detections"])
    pair_source = detections if not detections.empty else image_manifest
    pairs = build_candidate_pairs(ais, pair_source, output_path=out / "real_candidate_pairs.csv")
    outputs["candidate_pairs"] = out / "real_candidate_pairs.csv"
    readiness = assess_real_data_readiness(
        ais if not ais.empty else None,
        detections if not detections.empty else None,
        labels if not labels.empty else None,
        image_manifest if not image_manifest.empty else None,
    )
    project_root = raw.parent.parent if raw.name == "raw" and raw.parent.name == "data" else out.parent
    outputs["readiness_report"] = project_root / "outputs" / "tables" / "real_data_readiness_report.csv"
    if not outputs["readiness_report"].parent.exists():
        outputs["readiness_report"] = out / "real_data_readiness_report.csv"
    save_csv(readiness, outputs["readiness_report"])
    manifest_rows = [
        {
            "artifact": key,
            "path": str(path),
            "exists": path.exists(),
            "num_rows": int(pd.read_csv(path).shape[0]) if path.exists() and path.suffix == ".csv" else 0,
        }
        for key, path in outputs.items()
    ]
    outputs["manifest"] = out / "realdata_manifest.csv"
    save_csv(pd.DataFrame(manifest_rows), outputs["manifest"])
    if pairs.empty and not ais.empty:
        save_csv(pd.DataFrame(columns=["image_id", "mmsi", "candidate_score", "candidate_only"]), outputs["candidate_pairs"])
    return outputs
