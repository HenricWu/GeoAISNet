"""Loss functions for GeoAISNet correction training."""

from __future__ import annotations

import torch
from torch import nn


def regression_mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error for dx/dy offsets."""
    return nn.functional.mse_loss(pred[..., :2], target)


def direction_cosine_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cosine direction loss between predicted and target offset vectors."""
    pred_vec = pred[..., :2]
    target_vec = target[..., :2]
    cos = nn.functional.cosine_similarity(pred_vec, target_vec, dim=-1, eps=1e-6)
    return torch.mean(1.0 - cos)


def gaussian_nll_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Gaussian negative log likelihood when pred contains dx, dy, log_var_x, log_var_y."""
    mean = pred[..., :2]
    log_var = torch.clamp(pred[..., 2:4], -8.0, 6.0)
    return torch.mean(0.5 * (log_var + (target - mean).pow(2) / torch.exp(log_var)))


def l2_regularization(model: nn.Module) -> torch.Tensor:
    """Return sum of squared trainable parameters."""
    reg = torch.zeros((), device=next(model.parameters()).device)
    for param in model.parameters():
        if param.requires_grad:
            reg = reg + torch.sum(param.pow(2))
    return reg


def total_geoais_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    model: nn.Module,
    lambda_dir: float = 0.05,
    lambda_l2: float = 1e-5,
    use_gaussian: bool = False,
) -> torch.Tensor:
    """Combined MSE or NLL, direction loss, and L2 regularization."""
    base = gaussian_nll_loss(pred, target) if use_gaussian and pred.shape[-1] >= 4 else regression_mse_loss(pred, target)
    return base + lambda_dir * direction_cosine_loss(pred, target) + lambda_l2 * l2_regularization(model)
