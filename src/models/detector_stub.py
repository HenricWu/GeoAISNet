"""Lightweight rotated-box feature module that mirrors YOLOv8-OBB ideas for the demo."""

from __future__ import annotations

import torch
from torch import nn

from src.models.cbam import CBAM
from src.models.depthwise import DepthwiseSeparableConv


class RotatedBoxFeatureEncoder(nn.Module):
    """Encode rotated box geometry into a compact feature vector."""

    def __init__(self, input_dim: int = 9, hidden_dim: int = 32, output_dim: int = 32, use_cbam: bool = False, use_depthwise: bool = False):
        super().__init__()
        self.use_depthwise = use_depthwise
        self.use_cbam = use_cbam
        self.mlp = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(inplace=True), nn.Linear(hidden_dim, output_dim), nn.ReLU(inplace=True))
        self.conv = DepthwiseSeparableConv(1, 4, 3, 1, 1) if use_depthwise else nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(inplace=True))
        self.cbam = CBAM(4) if use_cbam else nn.Identity()
        self.proj = nn.Linear(output_dim + 4 * 3 * 3, output_dim)

    def forward(self, det_features: torch.Tensor) -> torch.Tensor:
        """Encode normalized detection geometry."""
        dense = self.mlp(det_features)
        patch = det_features[:, :9].reshape(det_features.shape[0], 1, 3, 3)
        spatial = self.cbam(self.conv(patch)).flatten(1)
        return torch.relu(self.proj(torch.cat([dense, spatial], dim=1)))


class DirectionAwareHead(nn.Module):
    """Predict a direction-aware match logit from encoded detection features."""

    def __init__(self, feature_dim: int = 32, use_direction: bool = True):
        super().__init__()
        self.use_direction = use_direction
        self.head = nn.Sequential(nn.Linear(feature_dim + (2 if use_direction else 0), 32), nn.ReLU(inplace=True), nn.Linear(32, 1))

    def forward(self, encoded: torch.Tensor, det_features: torch.Tensor) -> torch.Tensor:
        """Return match logits, optionally conditioned on orientation sine/cosine."""
        if self.use_direction:
            encoded = torch.cat([encoded, det_features[:, 4:6]], dim=1)
        return self.head(encoded).squeeze(-1)


class LightweightDetectionFeatureModule(nn.Module):
    """Combined encoder and direction-aware head for ablation experiments."""

    def __init__(self, use_direction: bool = True, use_depthwise: bool = True, use_cbam: bool = True, input_dim: int = 9, output_dim: int = 32):
        super().__init__()
        self.encoder = RotatedBoxFeatureEncoder(input_dim, 32, output_dim, use_cbam=use_cbam, use_depthwise=use_depthwise)
        self.head = DirectionAwareHead(output_dim, use_direction=use_direction)

    def forward(self, det_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return encoded features and match logits."""
        encoded = self.encoder(det_features)
        return encoded, self.head(encoded, det_features)
