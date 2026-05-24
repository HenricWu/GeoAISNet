"""GeoAISNet multimodal neural network for AIS-guided geolocation correction."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from src.models.cbam import CBAM
from src.models.depthwise import DepthwiseSeparableConv


def _conv_block(in_ch: int, out_ch: int, use_depthwise: bool) -> nn.Module:
    """Build one lightweight convolutional block."""
    if use_depthwise:
        return DepthwiseSeparableConv(in_ch, out_ch)
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))


class ImageBranch(nn.Module):
    """CNN branch for remote-sensing image patches."""

    def __init__(self, in_channels: int = 3, feature_dim: int = 32, use_cbam: bool = True, use_depthwise: bool = True):
        super().__init__()
        self.net = nn.Sequential(
            _conv_block(in_channels, 16, use_depthwise),
            nn.MaxPool2d(2),
            _conv_block(16, 32, use_depthwise),
            nn.MaxPool2d(2),
            _conv_block(32, feature_dim, use_depthwise),
            CBAM(feature_dim) if use_cbam else nn.Identity(),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Encode image patches into feature vectors."""
        return self.net(image).flatten(1)


class AISBranch(nn.Module):
    """MLP branch for AIS, geometry, and fuzzy matching features."""

    def __init__(self, ais_dim: int = 8, det_dim: int = 9, hidden_dim: int = 64, output_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ais_dim + det_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, ais_features: torch.Tensor, det_features: torch.Tensor) -> torch.Tensor:
        """Encode structured AIS and detection features."""
        return self.net(torch.cat([ais_features, det_features], dim=1))


class FusionHead(nn.Module):
    """Fuse image and AIS branches and regress correction offsets."""

    def __init__(
        self,
        image_dim: int = 32,
        ais_dim: int = 32,
        hidden_dim: int = 64,
        fusion: str = "concat",
        fc_depth: int = 3,
        use_layernorm: bool = True,
        dropout: float = 0.15,
        output_dim: int = 2,
    ):
        super().__init__()
        self.fusion = fusion
        in_dim = image_dim + ais_dim if fusion == "concat" else max(image_dim, ais_dim)
        self.image_proj = nn.Linear(image_dim, in_dim) if fusion == "add" and image_dim != in_dim else nn.Identity()
        self.ais_proj = nn.Linear(ais_dim, in_dim) if fusion == "add" and ais_dim != in_dim else nn.Identity()
        layers: list[nn.Module] = [nn.LayerNorm(in_dim) if use_layernorm else nn.Identity()]
        width = hidden_dim
        for idx in range(max(1, fc_depth - 1)):
            layers.extend([nn.Linear(in_dim if idx == 0 else width, width), nn.ReLU(inplace=True), nn.Dropout(dropout)])
        layers.append(nn.Linear(width, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, image_feat: torch.Tensor, ais_feat: torch.Tensor) -> torch.Tensor:
        """Regress correction from fused features."""
        if self.fusion == "concat":
            fused = torch.cat([image_feat, ais_feat], dim=1)
        else:
            fused = self.image_proj(image_feat) + self.ais_proj(ais_feat)
        return self.net(fused)


class GeoAISNet(nn.Module):
    """Image CNN + AIS MLP + fusion regression network."""

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__()
        cfg = config or {}
        image_feature_dim = int(cfg.get("image_feature_dim", 32))
        hidden_dim = int(cfg.get("hidden_dim", 64))
        self.output_log_var = bool(cfg.get("output_log_var", False))
        self.image_branch = ImageBranch(
            int(cfg.get("image_channels", 3)),
            image_feature_dim,
            bool(cfg.get("use_cbam", True)),
            bool(cfg.get("use_depthwise", True)),
        )
        self.ais_branch = AISBranch(int(cfg.get("ais_feature_dim", 8)), int(cfg.get("det_feature_dim", 9)), hidden_dim, image_feature_dim)
        self.head = FusionHead(
            image_feature_dim,
            image_feature_dim,
            hidden_dim,
            str(cfg.get("fusion", "concat")),
            int(cfg.get("fc_depth", 3)),
            bool(cfg.get("use_layernorm", True)),
            float(cfg.get("dropout", 0.15)),
            4 if self.output_log_var else 2,
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward computation for a batch dict with image, AIS, and detection features."""
        image_feat = self.image_branch(batch["image"])
        ais_feat = self.ais_branch(batch["ais_features"], batch["det_features"])
        return self.head(image_feat, ais_feat)


def model_summary(model: nn.Module) -> str:
    """Return a compact parameter-count summary string."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"parameters={total}, trainable={trainable}"
