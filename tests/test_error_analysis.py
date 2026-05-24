"""Tests for error decomposition and residual diagnostics."""

from __future__ import annotations

import pandas as pd

from src.analysis.error_decomposition import decompose_errors
from src.analysis.residual_diagnostics import residual_statistics


def _pred_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "corrected_x": [10.0, 20.0],
            "corrected_y": [10.0, 20.0],
            "raw_image_x": [8.0, 18.0],
            "raw_image_y": [9.0, 17.0],
            "true_dx": [2.0, 2.0],
            "true_dy": [1.0, 3.0],
            "pred_dx": [1.5, 2.5],
            "pred_dy": [1.2, 2.4],
            "environment": ["calm_sea", "night"],
            "speed": [4.0, 12.0],
            "heading": [20.0, 190.0],
        }
    )


def test_error_decomposition_outputs_groups() -> None:
    """Error decomposition includes overall and environment rows."""
    out = decompose_errors(_pred_df())
    assert "overall" in set(out["group"])
    assert (out["correction_residual"] >= 0).all()


def test_residual_statistics_has_moments() -> None:
    """Residual diagnostics computes variance and tail fields."""
    stats = residual_statistics(_pred_df())
    assert {"mean", "variance", "skewness", "kurtosis"}.issubset(stats.columns)
