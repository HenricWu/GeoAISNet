"""Tests for hyperparameter sweep grid."""

from __future__ import annotations

from src.experiments.hyperparameter_sweep import sweep_grid


def test_sweep_grid_quick_is_bounded() -> None:
    """Quick sweep has a capped number of configurations."""
    grid = sweep_grid(quick=True)
    assert 1 <= len(grid) <= 6
    assert {"learning_rate", "dropout", "fusion", "use_cbam", "use_depthwise", "fc_depth"}.issubset(grid[0])
