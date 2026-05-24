"""Lightweight experiment management framework for GeoAISNet."""

from src.experiments.experiment_registry import ExperimentSpec, default_registry

__all__ = ["ExperimentSpec", "default_registry"]
