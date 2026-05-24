"""Bayesian linear layers for lightweight uncertainty experiments."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class BayesLinear(nn.Module):
    """Linear layer with diagonal Gaussian weight posterior."""

    def __init__(self, in_features: int, out_features: int, prior_var: float = 1.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.prior_var = prior_var
        bound = 1.0 / math.sqrt(in_features)
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features).uniform_(-bound, bound))
        self.weight_logvar = nn.Parameter(torch.full((out_features, in_features), -6.0))
        self.bias_mu = nn.Parameter(torch.zeros(out_features))
        self.bias_logvar = nn.Parameter(torch.full((out_features,), -6.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Sample weights by reparameterization and apply a linear transform."""
        weight = self.weight_mu + torch.randn_like(self.weight_mu) * torch.exp(0.5 * self.weight_logvar)
        bias = self.bias_mu + torch.randn_like(self.bias_mu) * torch.exp(0.5 * self.bias_logvar)
        return F.linear(x, weight, bias)

    def kl_loss(self) -> torch.Tensor:
        """KL divergence to a zero-mean Gaussian prior."""
        weight_var = torch.exp(self.weight_logvar)
        bias_var = torch.exp(self.bias_logvar)
        kl_w = 0.5 * torch.sum((weight_var + self.weight_mu.pow(2)) / self.prior_var - 1.0 - self.weight_logvar + math.log(self.prior_var))
        kl_b = 0.5 * torch.sum((bias_var + self.bias_mu.pow(2)) / self.prior_var - 1.0 - self.bias_logvar + math.log(self.prior_var))
        return kl_w + kl_b


class BayesianRegressionHead(nn.Module):
    """Small Bayesian regression head for dx/dy correction."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, output_dim: int = 2):
        super().__init__()
        self.fc1 = BayesLinear(input_dim, hidden_dim)
        self.fc2 = BayesLinear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return sampled regression output."""
        return self.fc2(torch.relu(self.fc1(x)))

    def kl_loss(self) -> torch.Tensor:
        """Return total KL loss."""
        return self.fc1.kl_loss() + self.fc2.kl_loss()
