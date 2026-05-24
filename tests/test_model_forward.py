"""Tests for GeoAISNet forward shape."""

from __future__ import annotations

import torch

from src.models.geoaisnet import GeoAISNet


def test_geoaisnet_forward_shape() -> None:
    """Random batch should produce [B, 2] correction output."""
    model = GeoAISNet({"ais_feature_dim": 8, "det_feature_dim": 9, "image_feature_dim": 16, "hidden_dim": 32})
    batch = {
        "image": torch.randn(4, 3, 64, 64),
        "ais_features": torch.randn(4, 8),
        "det_features": torch.randn(4, 9),
    }
    out = model(batch)
    assert tuple(out.shape) == (4, 2)
