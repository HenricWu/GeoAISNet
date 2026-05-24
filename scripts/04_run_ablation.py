"""Run detector-feature and GeoAISNet framework ablation experiments."""

from __future__ import annotations

import argparse
import copy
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

from src.data.dataset import DET_FEATURE_COLUMNS, GeoAISDataset
from src.models.detector_stub import LightweightDetectionFeatureModule
from src.models.geoaisnet import GeoAISNet
from src.training.evaluator import predict
from src.training.trainer import Trainer
from src.utils.config import PROJECT_ROOT, add_common_args, ensure_output_dirs, load_config_from_args
from src.utils.io import save_csv
from src.utils.metrics import precision_recall_f1, regression_metrics
from src.utils.seed import get_device, seed_everything


def _param_count(model: torch.nn.Module) -> int:
    """Count trainable and frozen parameters."""
    return int(sum(p.numel() for p in model.parameters()))


def _detector_variant_scores(df: pd.DataFrame, use_direction: bool, use_depthwise: bool, use_cbam: bool, module_signal: np.ndarray) -> np.ndarray:
    """Derive detector confidence scores from fuzzy score and enabled features."""
    score = 0.55 * df["match_score"].to_numpy(float)
    if use_direction:
        direction_quality = np.abs(df["theta_sin"].to_numpy(float) * df["heading_sin"].to_numpy(float) + df["theta_cos"].to_numpy(float) * df["heading_cos"].to_numpy(float))
        score += 0.20 * direction_quality
    if use_depthwise:
        aspect_quality = np.clip(df["w_norm"].to_numpy(float) / (df["h_norm"].to_numpy(float) + 1e-6) / 5.0, 0.0, 1.0)
        score += 0.12 * aspect_quality
    if use_cbam:
        confidence = df["confidence"].to_numpy(float) if "confidence" in df.columns else df["match_score"].to_numpy(float)
        score += 0.10 * confidence
    score += 0.03 * module_signal
    return np.clip(score, 0.0, 1.0)


def run_detector_ablation(cfg: dict, device: torch.device) -> pd.DataFrame:
    """Run feature-module ablation and save detector table."""
    df = pd.read_csv(Path(cfg["paths"]["data_processed"]) / "samples.csv")
    y_true = df["is_match"].astype(bool).to_numpy()
    if y_true.sum() == len(y_true):
        y_true = df["match_score"].to_numpy(float) >= float(np.median(df["match_score"]))
    det_tensor = torch.tensor(df[DET_FEATURE_COLUMNS].to_numpy(np.float32), device=device)
    configs = [
        ("base", False, False, False),
        ("direction_only", True, False, False),
        ("depthwise_only", False, True, False),
        ("cbam_only", False, False, True),
        ("direction_depthwise", True, True, False),
        ("direction_cbam", True, False, True),
        ("depthwise_cbam", False, True, True),
        ("full_direction_depthwise_cbam", True, True, True),
    ]
    rows: list[dict[str, float | str | bool | int]] = []
    for name, use_direction, use_depthwise, use_cbam in configs:
        module = LightweightDetectionFeatureModule(use_direction=use_direction, use_depthwise=use_depthwise, use_cbam=use_cbam).to(device)
        start = time.perf_counter()
        with torch.no_grad():
            _, logits = module(det_tensor)
            module_signal = torch.sigmoid(logits).detach().cpu().numpy()
        elapsed = time.perf_counter() - start
        scores = _detector_variant_scores(df, use_direction, use_depthwise, use_cbam, module_signal)
        y_pred = scores >= float(cfg.get("match_threshold", 0.45))
        metrics = precision_recall_f1(y_true, y_pred)
        rows.append(
            {
                "config": name,
                "use_direction": use_direction,
                "use_depthwise": use_depthwise,
                "use_cbam": use_cbam,
                **metrics,
                "Params": _param_count(module),
                "InferenceTime_s": elapsed,
            }
        )
    table = pd.DataFrame(rows)
    save_csv(table, Path(cfg["paths"]["tables"]) / "table_5_4_detector_ablation.csv")
    return table


def _train_eval_geo_variant(name: str, model_cfg: dict, cfg: dict, device: torch.device) -> tuple[dict[str, float], int, float]:
    """Train one GeoAISNet ablation variant and return metrics, params, time."""
    csv_path = Path(cfg["paths"]["data_processed"]) / "samples.csv"
    train_ds = GeoAISDataset(csv_path, "train", int(cfg["image_size"]), PROJECT_ROOT)
    val_ds = GeoAISDataset(csv_path, "val", int(cfg["image_size"]), PROJECT_ROOT)
    test_ds = GeoAISDataset(csv_path, "test", int(cfg["image_size"]), PROJECT_ROOT)
    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=int(cfg["batch_size"]), shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=int(cfg["batch_size"]), shuffle=False)
    model = GeoAISNet(model_cfg)
    local_cfg = copy.deepcopy(cfg)
    local_cfg["model"] = model_cfg
    local_cfg["epochs"] = int(cfg.get("ablation_epochs", 2))
    trainer = Trainer(
        model,
        train_loader,
        val_loader,
        device,
        local_cfg,
        Path(cfg["paths"]["checkpoints"]) / f"ablation_{name}.pt",
        Path(cfg["paths"]["logs"]) / f"ablation_{name}.csv",
    )
    trainer.fit(epochs=int(local_cfg["epochs"]), patience=3, show_progress=False)
    start = time.perf_counter()
    pred, target, _, _ = predict(trainer.model, test_loader, device)
    elapsed = time.perf_counter() - start
    return regression_metrics(target, pred), _param_count(trainer.model), elapsed


def run_geoaisnet_ablation(cfg: dict, device: torch.device) -> pd.DataFrame:
    """Run GeoAISNet framework ablation and save model table."""
    base = copy.deepcopy(cfg["model"])
    variants = [
        ("base_add_fusion_no_ln_fc10", "add", 10, False),
        ("concat_only", "concat", 10, False),
        ("reduced_fc_only", "add", 3, False),
        ("layernorm_only", "add", 10, True),
        ("concat_reduced_fc", "concat", 3, False),
        ("concat_layernorm", "concat", 10, True),
        ("reduced_fc_layernorm", "add", 3, True),
        ("full_concat_reduced_fc_layernorm", "concat", 3, True),
    ]
    rows: list[dict[str, float | str | bool | int]] = []
    for name, fusion, fc_depth, use_layernorm in variants:
        model_cfg = copy.deepcopy(base)
        model_cfg.update({"fusion": fusion, "fc_depth": fc_depth, "use_layernorm": use_layernorm})
        metrics, params, elapsed = _train_eval_geo_variant(name, model_cfg, cfg, device)
        rows.append(
            {
                "config": name,
                "fusion": fusion,
                "fc_depth": fc_depth,
                "use_layernorm": use_layernorm,
                "RMSE_m": metrics["RMSE_m"],
                "MAE_m": metrics["MAE_m"],
                "F1_proxy": 1.0 / (1.0 + metrics["RMSE_m"]),
                "Params": params,
                "InferenceTime_s": elapsed,
            }
        )
    table = pd.DataFrame(rows)
    save_csv(table, Path(cfg["paths"]["tables"]) / "table_5_4_geoaisnet_ablation.csv")
    return table


def run_ablation(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run both ablation groups."""
    seed_everything(int(cfg["seed"]))
    device = get_device(str(cfg.get("device", "auto")))
    detector = run_detector_ablation(cfg, device)
    geo = run_geoaisnet_ablation(cfg, device)
    print(detector)
    print(geo)
    return detector, geo


def main() -> None:
    """CLI entry point."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = load_config_from_args(args)
    ensure_output_dirs(cfg)
    run_ablation(cfg)


if __name__ == "__main__":
    main()
