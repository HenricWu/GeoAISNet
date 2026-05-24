"""Train GeoAISNet and save checkpoint, logs, metrics, and predictions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import GeoAISDataset
from src.models.geoaisnet import GeoAISNet, model_summary
from src.training.evaluator import evaluate_model, prediction_dataframe
from src.training.trainer import Trainer
from src.utils.config import PROJECT_ROOT, add_common_args, ensure_output_dirs, load_config_from_args
from src.utils.io import save_csv
from src.utils.seed import get_device, seed_everything


def train_geoaisnet(cfg: dict) -> dict[str, float]:
    """Train the full GeoAISNet model and return test metrics."""
    seed_everything(int(cfg["seed"]))
    device = get_device(str(cfg.get("device", "auto")))
    csv_path = Path(cfg["paths"]["data_processed"]) / "samples.csv"
    train_ds = GeoAISDataset(csv_path, "train", int(cfg["image_size"]), PROJECT_ROOT)
    val_ds = GeoAISDataset(csv_path, "val", int(cfg["image_size"]), PROJECT_ROOT)
    test_ds = GeoAISDataset(csv_path, "test", int(cfg["image_size"]), PROJECT_ROOT)
    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=int(cfg["batch_size"]), shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=int(cfg["batch_size"]), shuffle=False)
    model = GeoAISNet(cfg["model"])
    print(model_summary(model))
    trainer = Trainer(
        model,
        train_loader,
        val_loader,
        device,
        cfg,
        Path(cfg["paths"]["checkpoints"]) / "best_geoaisnet.pt",
        Path(cfg["paths"]["logs"]) / "train_log.csv",
    )
    trainer.fit(epochs=int(cfg["epochs"]), patience=8, show_progress=True)
    metrics = evaluate_model(trainer.model, test_loader, device)
    pred_df = prediction_dataframe(trainer.model, test_loader, device, csv_path)
    save_csv(pred_df, Path(cfg["paths"]["outputs"]) / "geoaisnet_predictions.csv")
    save_csv(pd.DataFrame([{**{"method": "GeoAISNet"}, **metrics}]), Path(cfg["paths"]["tables"]) / "geoaisnet_test_metrics.csv")
    print(f"GeoAISNet test metrics: {metrics}")
    return metrics


def main() -> None:
    """CLI entry point."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = load_config_from_args(args)
    ensure_output_dirs(cfg)
    train_geoaisnet(cfg)


if __name__ == "__main__":
    main()
