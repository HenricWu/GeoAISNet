"""Tests for experiment registry and runner tracing."""

from __future__ import annotations

from pathlib import Path

from src.experiments.experiment_registry import ExperimentSpec, default_registry
from src.experiments.experiment_runner import ExperimentRunner


def test_experiment_spec_roundtrip(tmp_path: Path) -> None:
    """ExperimentSpec JSON serialization preserves key fields."""
    spec = ExperimentSpec("unit", "unit test", seed=7, tags=["x"])
    path = tmp_path / "spec.json"
    spec.save_json(path)
    loaded = ExperimentSpec.load_json(path)
    assert loaded.name == "unit"
    assert loaded.seed == 7
    assert "quick_demo" in default_registry()


def test_experiment_runner_dry_run(tmp_path: Path) -> None:
    """Dry-run records a trace row without launching scripts."""
    runner = ExperimentRunner(project_root=Path.cwd(), trace_path=tmp_path / "trace.jsonl")
    traces = runner.run(ExperimentSpec("dry", "dry"), dry_run=True, stages=["scripts/00_generate_demo_data.py"], quick=True)
    assert traces[0].status == "dry_run"
    assert (tmp_path / "trace.jsonl").exists()
