"""Tests for stratified cross-validation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.experiments.cross_validation import make_stratified_folds


def test_make_stratified_folds_respects_size() -> None:
    """Fold builder returns non-empty train and test indices."""
    df = pd.DataFrame({"environment": ["a", "a", "a", "b", "b", "b"], "x": np.arange(6)})
    folds = make_stratified_folds(df, k=3, seed=1)
    assert len(folds) == 3
    assert all(len(train) > 0 and len(test) > 0 for train, test in folds)
