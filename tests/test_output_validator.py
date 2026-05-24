"""Tests for output validator behavior."""

from __future__ import annotations

from src.validation.output_validator import validate_output_dirs


def test_validate_output_dirs_reports_rows() -> None:
    """Output directory validator returns expected checks."""
    rows = validate_output_dirs(".")
    assert len(rows) == 4
    assert {"check", "status", "detail"}.issubset(rows.columns)
