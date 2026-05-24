"""Tests for run_all quick configuration helpers."""

from __future__ import annotations

from src.utils.config import load_config
from run_all import build_pipeline_commands


def test_quick_config_loads() -> None:
    """Quick config contains expected lightweight settings."""
    cfg = load_config("configs/quick.yaml", quick=True)
    assert cfg["num_samples"] == 120
    assert cfg["epochs"] == 3
    assert cfg["device"] == "auto"


def test_run_all_builds_pipeline_commands() -> None:
    """run_all exposes the expected pipeline stages."""
    cmds = build_pipeline_commands(quick=True)
    joined = " ".join(" ".join(cmd) for cmd in cmds)
    assert "00_generate_demo_data.py" in joined
    assert "07_quick_test.py" in joined
