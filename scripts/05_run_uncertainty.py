"""Run MC Dropout, BNN, and Input Perturbation uncertainty experiments."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import GeoAISDataset
from src.models.geoaisnet import GeoAISNet
from src.uncertainty.bnn import bnn_predict, train_bnn_head
from src.uncertainty.input_perturbation import input_perturbation_predict
from src.uncertainty.mc_dropout import mc_dropout_predict
from src.utils.config import PROJECT_ROOT, add_common_args, ensure_output_dirs, load_config_from_args
from src.utils.io import save_csv
from src.utils.metrics import regression_metrics
from src.utils.plotting import plot_calibration_curve, plot_uncertainty_scatter
from src.utils.seed import get_device, seed_everything


def _corr_error_uncertainty(target: np.ndarray, pred: np.ndarray, unc: np.ndarray) -> float:
    """Correlation between Euclidean error and uncertainty."""
    errors = np.sqrt(np.sum((target - pred) ** 2, axis=1))
    unc = np.asarray(unc, dtype=float)
    if float(np.std(errors)) < 1e-8 or float(np.std(unc)) < 1e-8:
        return 0.0
    return float(np.corrcoef(errors, unc)[0, 1])


def _row(method: str, target: np.ndarray, pred: np.ndarray, uncertainty: np.ndarray, elapsed: float) -> dict[str, float | str]:
    """Create one uncertainty table row."""
    metrics = regression_metrics(target, pred)
    return {
        "method": method,
        "RMSE_m": metrics["RMSE_m"],
        "MAE_m": metrics["MAE_m"],
        "MeanUncertainty": float(np.mean(uncertainty)),
        "Corr_Error_Uncertainty": _corr_error_uncertainty(target, pred, uncertainty),
        "InferenceTime_s": elapsed,
    }


def run_uncertainty(cfg: dict) -> pd.DataFrame:
    """Run uncertainty experiments and save outputs."""
    seed_everything(int(cfg["seed"]))
    device = get_device(str(cfg.get("device", "auto")))
    csv_path = Path(cfg["paths"]["data_processed"]) / "samples.csv"
    train_ds = GeoAISDataset(csv_path, "train", int(cfg["image_size"]), PROJECT_ROOT)
    test_ds = GeoAISDataset(csv_path, "test", int(cfg["image_size"]), PROJECT_ROOT)
    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=int(cfg["batch_size"]), shuffle=False)
    model = GeoAISNet(cfg["model"]).to(device)
    ckpt = Path(cfg["paths"]["checkpoints"]) / "best_geoaisnet.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state["model"])

    rows: list[dict[str, float | str]] = []
    start = time.perf_counter()
    mc_pred, mc_var, target = mc_dropout_predict(model, test_loader, device, samples=int(cfg["mc_samples"]))
    mc_elapsed = time.perf_counter() - start
    mc_unc = np.sqrt(np.sum(mc_var, axis=1))
    rows.append(_row("MC Dropout", target, mc_pred, mc_unc, mc_elapsed))

    start = time.perf_counter()
    bnn = train_bnn_head(train_loader, device, epochs=max(2, int(cfg.get("ablation_epochs", 2))), lr=float(cfg.get("learning_rate", 1e-3)))
    bnn_pred, bnn_var, bnn_target, _ = bnn_predict(bnn, test_loader, device, samples=int(cfg["mc_samples"]))
    bnn_elapsed = time.perf_counter() - start
    bnn_unc = np.sqrt(np.sum(bnn_var, axis=1))
    rows.append(_row("Bayesian NN Head", bnn_target, bnn_pred, bnn_unc, bnn_elapsed))

    start = time.perf_counter()
    ipp_pred, ipp_std, ipp_target = input_perturbation_predict(model, test_loader, device, samples=int(cfg["ipp_samples"]))
    ipp_elapsed = time.perf_counter() - start
    ipp_unc = np.sqrt(np.sum(ipp_std**2, axis=1))
    rows.append(_row("Input Perturbation", ipp_target, ipp_pred, ipp_unc, ipp_elapsed))

    table = pd.DataFrame(rows)
    save_csv(table, Path(cfg["paths"]["tables"]) / "table_uncertainty.csv")
    plot_uncertainty_scatter(table, Path(cfg["paths"]["figures"]) / "uncertainty_scatter.png")
    errors = np.sqrt(np.sum((target - mc_pred) ** 2, axis=1))
    plot_calibration_curve(errors, mc_unc, Path(cfg["paths"]["figures"]) / "calibration_curve.png")
    print(table)
    return table


def main() -> None:
    """CLI entry point."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = load_config_from_args(args)
    ensure_output_dirs(cfg)
    run_uncertainty(cfg)


if __name__ == "__main__":
    main()
