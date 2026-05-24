"""MC Dropout uncertainty estimation."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader


def _enable_dropout(model: torch.nn.Module) -> None:
    """Keep dropout layers active during inference."""
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.train()


@torch.no_grad()
def mc_dropout_predict(model: torch.nn.Module, loader: DataLoader, device: torch.device, samples: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return mean prediction, predictive variance, and targets."""
    model.eval()
    _enable_dropout(model)
    all_samples: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for t in range(samples):
        preds: list[np.ndarray] = []
        batch_targets: list[np.ndarray] = []
        for batch in loader:
            tensor_batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
            preds.append(model(tensor_batch)[..., :2].detach().cpu().numpy())
            if t == 0:
                batch_targets.append(batch["target"].numpy())
        all_samples.append(np.vstack(preds))
        if t == 0:
            targets.append(np.vstack(batch_targets))
    stack = np.stack(all_samples, axis=0)
    return stack.mean(axis=0), stack.var(axis=0), targets[0]
