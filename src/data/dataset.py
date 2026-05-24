"""PyTorch dataset for processed GeoAISNet samples."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.image_preprocess import load_image_array, normalize_image

AIS_FEATURE_COLUMNS = [
    "speed_norm",
    "course_sin",
    "course_cos",
    "heading_sin",
    "heading_cos",
    "dt_norm",
    "ais_x_norm",
    "ais_y_norm",
]

DET_FEATURE_COLUMNS = [
    "cx_norm",
    "cy_norm",
    "w_norm",
    "h_norm",
    "theta_sin",
    "theta_cos",
    "match_score",
    "raw_x_norm",
    "raw_y_norm",
]


class GeoAISDataset(Dataset):
    """Dataset returning image, AIS features, detection features, and target offset."""

    def __init__(self, csv_path: str | Path, split: str = "train", image_size: int = 128, root: str | Path | None = None):
        self.csv_path = Path(csv_path)
        self.root = Path(root) if root is not None else self.csv_path.parents[2]
        self.image_size = image_size
        df = pd.read_csv(self.csv_path)
        if split != "all":
            df = df[df["split"] == split].reset_index(drop=True)
        self.df = df

    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return one training or evaluation sample."""
        row = self.df.iloc[idx]
        image_path = self.root / str(row["image_path"])
        image = normalize_image(load_image_array(image_path, self.image_size))
        ais = row[AIS_FEATURE_COLUMNS].to_numpy(np.float32)
        det = row[DET_FEATURE_COLUMNS].to_numpy(np.float32)
        target = row[["true_dx", "true_dy"]].to_numpy(np.float32)
        return {
            "image": torch.from_numpy(image),
            "ais_features": torch.from_numpy(ais),
            "det_features": torch.from_numpy(det),
            "target": torch.from_numpy(target),
            "sample_id": int(row["sample_id"]),
            "environment": str(row["environment"]),
        }


def make_datasets(processed_csv: str | Path, image_size: int = 128, root: str | Path | None = None) -> dict[str, GeoAISDataset]:
    """Create train, val, test, and all dataset objects."""
    return {
        "train": GeoAISDataset(processed_csv, "train", image_size, root),
        "val": GeoAISDataset(processed_csv, "val", image_size, root),
        "test": GeoAISDataset(processed_csv, "test", image_size, root),
        "all": GeoAISDataset(processed_csv, "all", image_size, root),
    }
