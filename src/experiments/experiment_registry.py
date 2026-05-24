"""Experiment registry and serializable experiment specifications."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.io import read_json, write_json


def utc_now_iso() -> str:
    """Return current UTC time in ISO format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class ExperimentSpec:
    """Serializable description of one reproducible experiment."""

    name: str
    description: str
    config_path: str = "configs/quick.yaml"
    seed: int = 2026
    tags: list[str] = field(default_factory=list)
    output_dir: str = "outputs"
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        """Convert the spec to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentSpec":
        """Create a spec from a dictionary."""
        return cls(
            name=str(data["name"]),
            description=str(data.get("description", "")),
            config_path=str(data.get("config_path", "configs/quick.yaml")),
            seed=int(data.get("seed", 2026)),
            tags=list(data.get("tags", [])),
            output_dir=str(data.get("output_dir", "outputs")),
            created_at=str(data.get("created_at", utc_now_iso())),
        )

    def save_json(self, path: str | Path) -> None:
        """Write the experiment spec to JSON."""
        write_json(path, self.to_dict())

    @classmethod
    def load_json(cls, path: str | Path) -> "ExperimentSpec":
        """Read the experiment spec from JSON."""
        return cls.from_dict(read_json(path))


def default_registry() -> dict[str, ExperimentSpec]:
    """Return the built-in experiment registry."""
    entries = [
        ExperimentSpec("quick_demo", "Synthetic quick run for smoke testing", tags=["quick", "demo"]),
        ExperimentSpec("default_training", "Default GeoAISNet training run", "configs/default.yaml", tags=["training"]),
        ExperimentSpec("baseline_comparison", "Classical and neural baseline comparison", tags=["baseline"]),
        ExperimentSpec("detector_ablation", "Lightweight rotated-box detector feature ablation", tags=["ablation", "detector"]),
        ExperimentSpec("geoaisnet_ablation", "Fusion, depth, and normalization ablation", tags=["ablation", "model"]),
        ExperimentSpec("uncertainty_estimation", "MC Dropout, BNN head, and input perturbation uncertainty", tags=["uncertainty"]),
        ExperimentSpec("multi_seed_stability", "Multi-seed stability run", tags=["stability"]),
        ExperimentSpec("cross_validation", "Environment-stratified cross-validation", tags=["validation"]),
        ExperimentSpec("hyperparameter_sweep", "Small grid search over core GeoAISNet hyperparameters", tags=["sweep"]),
    ]
    return {spec.name: spec for spec in entries}


def get_experiment(name: str) -> ExperimentSpec:
    """Return a named built-in experiment."""
    registry = default_registry()
    if name not in registry:
        raise KeyError(f"Unknown experiment: {name}")
    return registry[name]


def save_registry(path: str | Path) -> None:
    """Write the full default registry to JSON."""
    write_json(path, {name: spec.to_dict() for name, spec in default_registry().items()})


def load_registry(path: str | Path) -> dict[str, ExperimentSpec]:
    """Load an experiment registry JSON file."""
    data = read_json(path)
    return {name: ExperimentSpec.from_dict(spec) for name, spec in data.items()}
