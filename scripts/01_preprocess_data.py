"""Preprocess AIS and detection data into model-ready samples."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.ais_preprocess import kalman_smooth, normalize_ais_features, remove_outliers, temporal_align
from src.matching.fuzzy_match import match_detections_to_ais
from src.utils.config import PROJECT_ROOT, add_common_args, ensure_output_dirs, load_config_from_args
from src.utils.io import save_csv
from src.utils.seed import seed_everything


def build_processed_samples(cfg: dict) -> Path:
    """Create processed sample CSV from demo source files."""
    seed_everything(int(cfg["seed"]))
    demo = Path(cfg["paths"]["data_demo"])
    processed = Path(cfg["paths"]["data_processed"])
    processed.mkdir(parents=True, exist_ok=True)
    ais = pd.read_csv(demo / "ais.csv")
    detections = pd.read_csv(demo / "detections.csv")
    labels = pd.read_csv(demo / "labels.csv")

    clean = remove_outliers(ais)
    smooth = kalman_smooth(clean)
    aligned = temporal_align(detections, smooth, max_dt=120.0)
    matched = match_detections_to_ais(aligned, smooth, threshold=float(cfg.get("match_threshold", 0.45)), output_path=processed / "matched_pairs.csv")
    aligned = aligned.merge(matched[["sample_id", "match_score", "is_match"]], on="sample_id", how="left")
    aligned["match_score"] = aligned["match_score"].fillna(0.0)
    aligned["is_match"] = aligned["is_match"].fillna(False)
    merged = aligned.merge(labels[["sample_id", "true_dx", "true_dy", "corrected_x", "corrected_y"]], on="sample_id", how="inner")
    merged = normalize_ais_features(merged, image_size=int(cfg["image_size"]))

    image_size = float(cfg["image_size"])
    theta = np.deg2rad(merged["theta"].astype(float).to_numpy())
    merged["cx_norm"] = (merged["cx"].astype(float) - image_size / 2) / image_size
    merged["cy_norm"] = (merged["cy"].astype(float) - image_size / 2) / image_size
    merged["w_norm"] = merged["w"].astype(float) / image_size
    merged["h_norm"] = merged["h"].astype(float) / image_size
    merged["theta_sin"] = np.sin(theta)
    merged["theta_cos"] = np.cos(theta)
    merged["raw_x_norm"] = (merged["raw_image_x"].astype(float) - image_size / 2) / image_size
    merged["raw_y_norm"] = (merged["raw_image_y"].astype(float) - image_size / 2) / image_size

    rng = np.random.default_rng(int(cfg["seed"]))
    ids = merged["sample_id"].to_numpy()
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(n * float(cfg.get("train_ratio", 0.7)))
    n_val = int(n * float(cfg.get("val_ratio", 0.15)))
    split_map = {int(i): "train" for i in ids[:n_train]}
    split_map.update({int(i): "val" for i in ids[n_train : n_train + n_val]})
    split_map.update({int(i): "test" for i in ids[n_train + n_val :]})
    merged["split"] = merged["sample_id"].map(split_map)
    merged = merged.sort_values("sample_id").reset_index(drop=True)

    keep_cols = [
        "sample_id",
        "image_path",
        "split",
        "environment",
        "timestamp",
        "mmsi",
        "cx",
        "cy",
        "w",
        "h",
        "theta",
        "raw_image_x",
        "raw_image_y",
        "confidence",
        "corrected_x",
        "corrected_y",
        "true_dx",
        "true_dy",
        "ais_x",
        "ais_y",
        "speed",
        "course",
        "heading",
        "dt",
        "match_score",
        "is_match",
        "speed_norm",
        "course_sin",
        "course_cos",
        "heading_sin",
        "heading_cos",
        "dt_norm",
        "ais_x_norm",
        "ais_y_norm",
        "cx_norm",
        "cy_norm",
        "w_norm",
        "h_norm",
        "theta_sin",
        "theta_cos",
        "raw_x_norm",
        "raw_y_norm",
    ]
    out_path = processed / "samples.csv"
    save_csv(merged[keep_cols], out_path)
    return out_path


def main() -> None:
    """CLI entry point."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = load_config_from_args(args)
    ensure_output_dirs(cfg)
    path = build_processed_samples(cfg)
    print(f"Processed samples saved to {path}")


if __name__ == "__main__":
    main()
