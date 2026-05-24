"""Small hyperparameter sweep for GeoAISNet."""

from __future__ import annotations

import copy
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import GeoAISDataset
from src.models.geoaisnet import GeoAISNet
from src.training.evaluator import evaluate_model
from src.training.trainer import Trainer
from src.utils.config import PROJECT_ROOT, load_config
from src.utils.io import save_csv
from src.utils.seed import get_device, seed_everything


def sweep_grid(quick: bool = True) -> list[dict[str, object]]:
    """Build a bounded grid of hyperparameter combinations."""
    values = {
        "learning_rate": [1e-3, 5e-4],
        "dropout": [0.05, 0.15, 0.25],
        "fusion": ["concat", "add"],
        "use_cbam": [True, False],
        "use_depthwise": [True, False],
        "fc_depth": [2, 3],
    }
    combos = []
    for lr, dropout, fusion, cbam, depthwise, fc_depth in itertools.product(
        values["learning_rate"],
        values["dropout"],
        values["fusion"],
        values["use_cbam"],
        values["use_depthwise"],
        values["fc_depth"],
    ):
        combos.append(
            {
                "learning_rate": lr,
                "dropout": dropout,
                "fusion": fusion,
                "use_cbam": cbam,
                "use_depthwise": depthwise,
                "fc_depth": fc_depth,
            }
        )
    limit = 6 if quick else 24
    return combos[:limit]


def _plot_sweep(df: pd.DataFrame, path: str | Path) -> None:
    """Plot sweep RMSE values."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"cfg{i}" for i in range(1, len(df) + 1)]
    ax.bar(labels, df["RMSE_m"], color="#4c78a8")
    ax.set_ylabel("RMSE / m")
    ax.set_xlabel("configuration")
    ax.set_title("Hyperparameter Sweep RMSE")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _train_config(cfg: dict, params: dict[str, object], idx: int, quick: bool) -> dict[str, object]:
    """Train one sweep configuration and return metrics."""
    local = copy.deepcopy(cfg)
    local["learning_rate"] = float(params["learning_rate"])
    local["epochs"] = 1 if quick else min(4, int(local.get("epochs", 4)))
    local["model"]["dropout"] = float(params["dropout"])
    local["model"]["fusion"] = str(params["fusion"])
    local["model"]["use_cbam"] = bool(params["use_cbam"])
    local["model"]["use_depthwise"] = bool(params["use_depthwise"])
    local["model"]["fc_depth"] = int(params["fc_depth"])
    seed_everything(int(local["seed"]) + idx)
    device = get_device(str(local.get("device", "auto")))
    csv_path = Path(local["paths"]["data_processed"]) / "samples.csv"
    train_ds = GeoAISDataset(csv_path, "train", int(local["image_size"]), PROJECT_ROOT)
    val_ds = GeoAISDataset(csv_path, "val", int(local["image_size"]), PROJECT_ROOT)
    test_ds = GeoAISDataset(csv_path, "test", int(local["image_size"]), PROJECT_ROOT)
    train_loader = DataLoader(train_ds, batch_size=int(local["batch_size"]), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=int(local["batch_size"]), shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=int(local["batch_size"]), shuffle=False)
    model = GeoAISNet(local["model"])
    name = f"sweep_{idx:02d}"
    trainer = Trainer(
        model,
        train_loader,
        val_loader,
        device,
        local,
        Path(local["paths"]["checkpoints"]) / f"{name}.pt",
        Path(local["paths"]["logs"]) / f"{name}.csv",
    )
    trainer.fit(epochs=int(local["epochs"]), patience=2, show_progress=False)
    metrics = evaluate_model(trainer.model, test_loader, device)
    return {"config": name, **params, **metrics}


def run_hyperparameter_sweep(config_path: str | Path = "configs/quick.yaml", quick: bool = True) -> pd.DataFrame:
    """Run a bounded GeoAISNet hyperparameter sweep."""
    cfg = load_config(config_path, quick=quick)
    rows = [_train_config(cfg, params, idx, quick) for idx, params in enumerate(sweep_grid(quick), start=1)]
    out = pd.DataFrame(rows).sort_values("RMSE_m").reset_index(drop=True)
    save_csv(out, Path(cfg["paths"]["tables"]) / "hyperparameter_sweep.csv")
    _plot_sweep(out, Path(cfg["paths"]["figures"]) / "hyperparameter_sweep_rmse.png")
    return out
