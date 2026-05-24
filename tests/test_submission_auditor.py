"""Tests for submission auditor internals."""

from __future__ import annotations

from src.validation.submission_auditor import audit_submission


def test_submission_auditor_returns_checks() -> None:
    """Auditor returns a dataframe with status values."""
    audit = audit_submission(".")
    assert {"check", "status", "detail"}.issubset(audit.columns)
    assert len(audit) >= 5
