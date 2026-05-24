"""Run classical and neural baselines and produce method comparison table."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import AIS_FEATURE_COLUMNS, DET_FEATURE_COLUMNS, GeoAISDataset
from src.models.baselines import AISOnlyMLP, AffineCorrection, ImageOnlyCNN, PolynomialRegressionCorrection, SimpleFusionMLP, extended_baseline_models
from src.models.geoaisnet import GeoAISNet
from src.training.evaluator import predict
from src.training.trainer import Trainer
from src.utils.config import PROJECT_ROOT, add_common_args, ensure_output_dirs, load_config_from_args
from src.utils.io import save_csv
from src.utils.metrics import regression_metrics
from src.utils.seed import get_device, seed_everything


def _feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Return structured feature matrix for classical baselines."""
    return df[AIS_FEATURE_COLUMNS + DET_FEATURE_COLUMNS].to_numpy(float)


def _train_torch_baseline(name: str, model: torch.nn.Module, cfg: dict, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    """Train and evaluate a neural baseline."""
    csv_path = Path(cfg["paths"]["data_processed"]) / "samples.csv"
    train_ds = GeoAISDataset(csv_path, "train", int(cfg["image_size"]), PROJECT_ROOT)
    val_ds = GeoAISDataset(csv_path, "val", int(cfg["image_size"]), PROJECT_ROOT)
    test_ds = GeoAISDataset(csv_path, "test", int(cfg["image_size"]), PROJECT_ROOT)
    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=int(cfg["batch_size"]), shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=int(cfg["batch_size"]), shuffle=False)
    local_cfg = dict(cfg)
    local_cfg["epochs"] = min(int(cfg["epochs"]), 6 if not cfg.get("quick") else 3)
    trainer = Trainer(
        model,
        train_loader,
        val_loader,
        device,
        local_cfg,
        Path(cfg["paths"]["checkpoints"]) / f"best_{name}.pt",
        Path(cfg["paths"]["logs"]) / f"{name}_train_log.csv",
    )
    trainer.fit(epochs=int(local_cfg["epochs"]), patience=4, show_progress=False)
    start = time.perf_counter()
    pred, target, _, _ = predict(trainer.model, test_loader, device)
    elapsed = time.perf_counter() - start
    return pred, target, elapsed


def run_baselines(cfg: dict) -> pd.DataFrame:
    """Run all method comparisons and save table_5_3_method_comparison.csv."""
    seed_everything(int(cfg["seed"]))
    device = get_device(str(cfg.get("device", "auto")))
    samples = pd.read_csv(Path(cfg["paths"]["data_processed"]) / "samples.csv")
    train = samples[samples["split"] == "train"]
    test = samples[samples["split"] == "test"]
    x_train, y_train = _feature_matrix(train), train[["true_dx", "true_dy"]].to_numpy(float)
    x_test, y_test = _feature_matrix(test), test[["true_dx", "true_dy"]].to_numpy(float)
    rows: list[dict[str, float | str]] = []

    for method_name, model in [
        ("PolynomialRegressionCorrection", PolynomialRegressionCorrection(2)),
        ("AffineCorrection", AffineCorrection()),
    ]:
        model.fit(x_train, y_train)
        start = time.perf_counter()
        pred = model.predict(x_test)
        elapsed = time.perf_counter() - start
        rows.append({"method": method_name, **regression_metrics(y_test, pred), "InferenceTime_s": elapsed})

    neural = [
        ("AISOnlyMLP", AISOnlyMLP()),
        ("ImageOnlyCNN", ImageOnlyCNN()),
        ("SimpleFusionMLP", SimpleFusionMLP()),
    ]
    for name, model in neural:
        pred, target, elapsed = _train_torch_baseline(name, model, cfg, device)
        rows.append({"method": name, **regression_metrics(target, pred), "InferenceTime_s": elapsed})

    geo = GeoAISNet(cfg["model"]).to(device)
    ckpt = Path(cfg["paths"]["checkpoints"]) / "best_geoaisnet.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device)
        geo.load_state_dict(state["model"])
    test_ds = GeoAISDataset(Path(cfg["paths"]["data_processed"]) / "samples.csv", "test", int(cfg["image_size"]), PROJECT_ROOT)
    test_loader = DataLoader(test_ds, batch_size=int(cfg["batch_size"]), shuffle=False)
    start = time.perf_counter()
    pred, target, _, _ = predict(geo, test_loader, device)
    elapsed = time.perf_counter() - start
    rows.append({"method": "GeoAISNet", **regression_metrics(target, pred), "InferenceTime_s": elapsed})

    table = pd.DataFrame(rows)
    save_csv(table, Path(cfg["paths"]["tables"]) / "table_5_3_method_comparison.csv")
    run_extended_classical_baselines(cfg, train, test, x_train, y_train, x_test, y_test)
    print(table)
    return table


def _plot_extended_baselines(df: pd.DataFrame, path: Path) -> None:
    """Plot extended baseline RMSE values."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ordered = df.sort_values("RMSE_m", ascending=True)
    ax.bar(ordered["method"], ordered["RMSE_m"], color="#4c78a8")
    ax.set_ylabel("RMSE / m")
    ax.set_title("Extended Classical Baselines")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def run_extended_classical_baselines(
    cfg: dict,
    train: pd.DataFrame,
    test: pd.DataFrame,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> pd.DataFrame:
    """Run expanded sklearn-style baseline suite and save table plus figure."""
    rows: list[dict[str, float | str]] = []
    for method_name, model in extended_baseline_models(seed=int(cfg["seed"])):
        start = time.perf_counter()
        model.fit(x_train, y_train)
        fit_elapsed = time.perf_counter() - start
        start = time.perf_counter()
        pred = model.predict(x_test)
        infer_elapsed = time.perf_counter() - start
        metrics = model.evaluate(x_test, y_test)
        rows.append(
            {
                "method": method_name,
                **metrics,
                "FitTime_s": fit_elapsed,
                "InferenceTime_s": infer_elapsed,
                "train_size": int(len(train)),
                "test_size": int(len(test)),
            }
        )
    table = pd.DataFrame(rows).sort_values("RMSE_m", ascending=True).reset_index(drop=True)
    save_csv(table, Path(cfg["paths"]["tables"]) / "table_baselines_extended.csv")
    _plot_extended_baselines(table, Path(cfg["paths"]["figures"]) / "baselines_extended_rmse.png")
    return table


def main() -> None:
    """CLI entry point."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = load_config_from_args(args)
    ensure_output_dirs(cfg)
    run_baselines(cfg)


if __name__ == "__main__":
    main()
