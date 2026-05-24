"""Tests for Cauchy fuzzy matching."""

from __future__ import annotations

from src.matching.fuzzy_match import angle_diff_deg, compute_match_score


def test_near_match_scores_higher_than_far_match() -> None:
    """Near position, heading, and speed should score higher."""
    det = {"cx": 10.0, "cy": 10.0, "theta": 30.0, "speed": 9.0}
    near = {"ais_x": 11.0, "ais_y": 10.5, "heading": 32.0, "speed": 9.5}
    far = {"ais_x": 80.0, "ais_y": 90.0, "heading": 150.0, "speed": 20.0}
    assert compute_match_score(det, near) > compute_match_score(det, far)


def test_angle_diff_wraparound() -> None:
    """Angle difference should handle 0/360 wraparound."""
    assert angle_diff_deg(359.0, 1.0) == 2.0
    assert angle_diff_deg(10.0, 350.0) == 20.0
