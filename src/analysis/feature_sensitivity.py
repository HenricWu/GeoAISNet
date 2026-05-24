"""Input perturbation feature sensitivity analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import AIS_FEATURE_COLUMNS, DET_FEATURE_COLUMNS, GeoAISDataset
from src.models.geoaisnet import GeoAISNet
from src.training.evaluator import predict
from src.utils.config import PROJECT_ROOT
from src.utils.io import save_csv
from src.utils.seed import get_device


FEATURES_TO_PERTURB = {
    "ais_x": ("ais_features", AIS_FEATURE_COLUMNS.index("ais_x_norm"), 0.05),
    "ais_y": ("ais_features", AIS_FEATURE_COLUMNS.index("ais_y_norm"), 0.05),
    "speed": ("ais_features", AIS_FEATURE_COLUMNS.index("speed_norm"), 0.10),
    "course": ("ais_features", AIS_FEATURE_COLUMNS.index("course_sin"), 0.05),
    "heading": ("ais_features", AIS_FEATURE_COLUMNS.index("heading_sin"), 0.05),
    "match_score": ("det_features", DET_FEATURE_COLUMNS.index("match_score"), 0.05),
    "bbox_theta": ("det_features", DET_FEATURE_COLUMNS.index("theta_sin"), 0.05),
}


@torch.no_grad()
def _batched_prediction_change(model: torch.nn.Module, loader: DataLoader, device: torch.device, tensor_name: str, feature_idx: int, delta: float) -> float:
    """Compute mean prediction change under one feature perturbation."""
    changes: list[np.ndarray] = []
    model.eval()
    for batch in loader:
        tensor_batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
        base = model(tensor_batch)[..., :2]
        perturbed = {key: value.clone() for key, value in tensor_batch.items()}
        perturbed[tensor_name][:, feature_idx] += float(delta)
        out = model(perturbed)[..., :2]
        changes.append(torch.norm(out - base, dim=1).detach().cpu().numpy())
    return float(np.mean(np.concatenate(changes))) if changes else 0.0


def feature_sensitivity(
    cfg: dict,
    checkpoint_path: str | Path,
    samples_csv: str | Path,
    output_csv: str | Path,
    figure_path: str | Path,
) -> pd.DataFrame:
    """Run feature sensitivity analysis and save results."""
    device = get_device(str(cfg.get("device", "auto")))
    model = GeoAISNet(cfg["model"]).to(device)
    ckpt = Path(checkpoint_path)
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state["model"])
    ds = GeoAISDataset(samples_csv, "test", int(cfg["image_size"]), PROJECT_ROOT)
    loader = DataLoader(ds, batch_size=int(cfg["batch_size"]), shuffle=False)
    rows = []
    for feature, (tensor_name, idx, delta) in FEATURES_TO_PERTURB.items():
        rows.append(
            {
                "feature": feature,
                "tensor": tensor_name,
                "feature_index": idx,
                "delta": delta,
                "mean_prediction_change": _batched_prediction_change(model, loader, device, tensor_name, idx, delta),
            }
        )
    table = pd.DataFrame(rows).sort_values("mean_prediction_change", ascending=False)
    save_csv(table, output_csv)
    plot_feature_sensitivity(table, figure_path)
    return table


def plot_feature_sensitivity(table: pd.DataFrame, path: str | Path) -> None:
    """Plot feature sensitivity bars."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(table["feature"], table["mean_prediction_change"], color="#54a24b")
    ax.set_ylabel("mean prediction change / m")
    ax.set_title("Feature Sensitivity")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)
