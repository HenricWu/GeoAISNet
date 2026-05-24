"""Minimal self-check used by run_all.py."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import GeoAISDataset
from src.models.geoaisnet import GeoAISNet
from src.utils.config import PROJECT_ROOT, add_common_args, load_config_from_args
from src.utils.seed import get_device


def quick_self_check(cfg: dict) -> None:
    """Check essential artifacts and a single model forward computation."""
    required = [
        Path(cfg["paths"]["data_demo"]) / "ais.csv",
        Path(cfg["paths"]["data_demo"]) / "detections.csv",
        Path(cfg["paths"]["data_demo"]) / "labels.csv",
        Path(cfg["paths"]["data_processed"]) / "samples.csv",
        Path(cfg["paths"]["tables"]) / "table_5_3_method_comparison.csv",
        Path(cfg["paths"]["outputs"]) / "course_report_results.md",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required artifacts: {missing}")
    samples = pd.read_csv(Path(cfg["paths"]["data_processed"]) / "samples.csv")
    if samples.empty:
        raise RuntimeError("Processed samples are empty.")
    ds = GeoAISDataset(Path(cfg["paths"]["data_processed"]) / "samples.csv", "test", int(cfg["image_size"]), PROJECT_ROOT)
    item = ds[0]
    batch = {k: v.unsqueeze(0) for k, v in item.items() if torch.is_tensor(v)}
    model = GeoAISNet(cfg["model"]).to(get_device(str(cfg.get("device", "auto"))))
    batch = {k: v.to(next(model.parameters()).device) for k, v in batch.items()}
    out = model(batch)
    if tuple(out.shape) != (1, 2):
        raise RuntimeError(f"Unexpected GeoAISNet output shape: {tuple(out.shape)}")
    print("Quick self-check passed.")


def main() -> None:
    """CLI entry point."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = load_config_from_args(args)
    quick_self_check(cfg)


if __name__ == "__main__":
    main()
