"""Input Perturbation Propagation uncertainty estimation."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def input_perturbation_predict(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    samples: int = 30,
    image_noise: float = 0.03,
    feature_noise: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perturb images and structured features repeatedly and return mean/std."""
    model.eval()
    draws: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for t in range(samples):
        preds: list[np.ndarray] = []
        batch_targets: list[np.ndarray] = []
        for batch in loader:
            tensor_batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
            tensor_batch["image"] = tensor_batch["image"] + torch.randn_like(tensor_batch["image"]) * image_noise
            tensor_batch["ais_features"] = tensor_batch["ais_features"] + torch.randn_like(tensor_batch["ais_features"]) * feature_noise
            tensor_batch["det_features"] = tensor_batch["det_features"] + torch.randn_like(tensor_batch["det_features"]) * feature_noise
            preds.append(model(tensor_batch)[..., :2].detach().cpu().numpy())
            if t == 0:
                batch_targets.append(batch["target"].numpy())
        draws.append(np.vstack(preds))
        if t == 0:
            targets.append(np.vstack(batch_targets))
    stack = np.stack(draws, axis=0)
    return stack.mean(axis=0), stack.std(axis=0), targets[0]
