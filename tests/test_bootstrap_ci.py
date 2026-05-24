"""Tests for bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np

from src.evaluation.bootstrap_ci import bootstrap_metric_ci, bootstrap_regression_ci


def test_bootstrap_metric_ci_bounds() -> None:
    """Bootstrap interval contains a finite estimate."""
    result = bootstrap_metric_ci(np.array([1.0, 2.0, 3.0]), lambda x: float(np.mean(x)), "mean", n_bootstrap=20, seed=1)
    assert result.lower <= result.estimate <= result.upper


def test_bootstrap_regression_ci_rows() -> None:
    """Regression CI produces RMSE and MAE rows."""
    y = np.array([[0.0, 0.0], [1.0, 1.0]])
    out = bootstrap_regression_ci(y, y + 0.5, n_bootstrap=20, seed=2)
    assert set(out["metric"]) == {"RMSE_m", "MAE_m"}
