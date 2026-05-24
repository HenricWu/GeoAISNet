"""Multi-seed stability experiments for GeoAISNet."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import GeoAISDataset
from src.data.synthetic_dataset import generate_synthetic_dataset
from src.models.geoaisnet import GeoAISNet
from src.training.evaluator import evaluate_model
from src.training.trainer import Trainer
from src.utils.config import PROJECT_ROOT, ensure_output_dirs, load_config
from src.utils.io import save_csv
from src.utils.seed import get_device, seed_everything


def _load_preprocess_function() -> Callable[[dict], Path]:
    """Load build_processed_samples from the numbered preprocessing script."""
    script_path = PROJECT_ROOT / "scripts" / "01_preprocess_data.py"
    spec = importlib.util.spec_from_file_location("geoaisnet_preprocess_script", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load preprocessing script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_processed_samples


def _prepare_seed_data(cfg: dict) -> Path:
    """Generate synthetic data and processed samples for one seed."""
    generate_synthetic_dataset(
        cfg["paths"]["data_demo"],
        num_samples=int(cfg["num_samples"]),
        image_size=int(cfg["image_size"]),
        seed=int(cfg["seed"]),
    )
    return _load_preprocess_function()(cfg)


def _train_one_seed(cfg: dict, seed: int, epochs: int) -> dict[str, float | int]:
    """Train GeoAISNet for one seed and return test metrics."""
    local = copy.deepcopy(cfg)
    local["seed"] = int(seed)
    local["epochs"] = int(epochs)
    seed_everything(int(seed))
    ensure_output_dirs(local)
    csv_path = _prepare_seed_data(local)
    device = get_device(str(local.get("device", "auto")))
    train_ds = GeoAISDataset(csv_path, "train", int(local["image_size"]), PROJECT_ROOT)
    val_ds = GeoAISDataset(csv_path, "val", int(local["image_size"]), PROJECT_ROOT)
    test_ds = GeoAISDataset(csv_path, "test", int(local["image_size"]), PROJECT_ROOT)
    train_loader = DataLoader(train_ds, batch_size=int(local["batch_size"]), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=int(local["batch_size"]), shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=int(local["batch_size"]), shuffle=False)
    model = GeoAISNet(local["model"])
    trainer = Trainer(
        model,
        train_loader,
        val_loader,
        device,
        local,
        Path(local["paths"]["checkpoints"]) / f"multiseed_{seed}.pt",
        Path(local["paths"]["logs"]) / f"multiseed_{seed}.csv",
    )
    trainer.fit(epochs=epochs, patience=max(2, epochs), show_progress=False)
    metrics = evaluate_model(trainer.model, test_loader, device)
    return {"seed": int(seed), **metrics}


def summarize_multiseed(rows: list[dict[str, float | int]]) -> pd.DataFrame:
    """Append summary rows with mean, standard deviation, best, and worst values."""
    detail = pd.DataFrame(rows)
    if detail.empty:
        return detail
    metric_cols = [col for col in detail.columns if col != "seed"]
    summary_rows: list[dict[str, float | str]] = []
    for label, fn in [
        ("mean", pd.Series.mean),
        ("std", lambda series: series.std(ddof=0)),
        ("best", pd.Series.min),
        ("worst", pd.Series.max),
    ]:
        row: dict[str, float | str] = {"seed": label}
        for col in metric_cols:
            row[col] = float(fn(detail[col]))
        summary_rows.append(row)
    return pd.concat([detail, pd.DataFrame(summary_rows)], ignore_index=True)


def run_multiseed(
    config_path: str | Path = "configs/quick.yaml",
    seeds: list[int] | None = None,
    quick: bool = True,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Run multi-seed training and write metrics to CSV."""
    cfg = load_config(config_path, quick=quick)
    seeds = seeds or [2024, 2025, 2026]
    cfg["epochs"] = 2 if quick else int(cfg.get("epochs", 10))
    cfg["num_samples"] = min(int(cfg.get("num_samples", 120)), 120 if quick else int(cfg.get("num_samples", 800)))
    rows = [_train_one_seed(cfg, seed, int(cfg["epochs"])) for seed in seeds]
    out = summarize_multiseed(rows)
    dest = Path(output_path) if output_path is not None else Path(cfg["paths"]["tables"]) / "multiseed_metrics.csv"
    save_csv(out, dest)
    return out
