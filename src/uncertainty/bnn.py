"""Bayesian regression-head training and prediction utilities."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.bayesian_layers import BayesianRegressionHead


def collect_structured_features(loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect AIS and detection features for lightweight BNN experiments."""
    xs, ys = [], []
    for batch in loader:
        xs.append(torch.cat([batch["ais_features"], batch["det_features"]], dim=1))
        ys.append(batch["target"])
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def train_bnn_head(
    train_loader: DataLoader,
    device: torch.device,
    epochs: int = 3,
    lr: float = 1e-3,
    kl_weight: float = 1e-5,
) -> BayesianRegressionHead:
    """Train a Bayesian regression head on structured features."""
    x, y = collect_structured_features(train_loader)
    x = x.to(device)
    y = y.to(device)
    model = BayesianRegressionHead(x.shape[1], hidden_dim=48).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(max(1, epochs)):
        pred = model(x)
        loss = torch.nn.functional.mse_loss(pred, y) + kl_weight * model.kl_loss() / max(1, len(x))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def bnn_predict(model: BayesianRegressionHead, loader: DataLoader, device: torch.device, samples: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Sample a trained Bayesian head and return mean, variance, targets, and KL."""
    x, y = collect_structured_features(loader)
    x = x.to(device)
    draws = []
    model.train()
    for _ in range(samples):
        draws.append(model(x).detach().cpu().numpy())
    stack = np.stack(draws, axis=0)
    return stack.mean(axis=0), stack.var(axis=0), y.numpy(), float(model.kl_loss().detach().cpu())
