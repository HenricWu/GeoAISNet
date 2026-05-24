"""Evaluation helpers for GeoAISNet and baselines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.utils.metrics import regression_metrics


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
    """Run model inference and return predictions, targets, ids, and environments."""
    model.eval()
    preds, targets, sample_ids, envs = [], [], [], []
    for batch in loader:
        tensor_batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
        out = model(tensor_batch)[..., :2].detach().cpu().numpy()
        preds.append(out)
        targets.append(batch["target"].numpy())
        sample_ids.extend([int(x) for x in batch["sample_id"]])
        envs.extend([str(x) for x in batch["environment"]])
    return np.vstack(preds), np.vstack(targets), sample_ids, envs


def evaluate_model(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Evaluate a torch model using correction metrics."""
    pred, target, _, _ = predict(model, loader, device)
    return regression_metrics(target, pred)


def prediction_dataframe(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    samples_csv: str | Path,
) -> pd.DataFrame:
    """Return the processed dataframe with appended model predictions."""
    pred, _, sample_ids, _ = predict(model, loader, device)
    pred_df = pd.DataFrame({"sample_id": sample_ids, "pred_dx": pred[:, 0], "pred_dy": pred[:, 1]})
    samples = pd.read_csv(samples_csv)
    return samples.merge(pred_df, on="sample_id", how="inner")
