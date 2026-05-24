"""Tests for configuration validation."""

from __future__ import annotations

from src.utils.config import load_config
from src.validation.config_validator import validate_config_dict


def test_validate_quick_config_has_no_failures() -> None:
    """Quick config satisfies required fields."""
    cfg = load_config("configs/quick.yaml", quick=True)
    checks = validate_config_dict(cfg)
    assert "FAIL" not in set(checks["status"])
