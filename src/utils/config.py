"""Configuration loading and runtime path helpers."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries and return a new dictionary."""
    merged = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path | None = None, quick: bool = False) -> dict[str, Any]:
    """Load a YAML config and add canonical project paths."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / ("quick.yaml" if quick else "default.yaml")
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["project_root"] = str(PROJECT_ROOT)
    cfg["config_path"] = str(path)
    cfg["quick"] = bool(quick or path.name == "quick.yaml")
    cfg.setdefault("paths", {})
    cfg["paths"].update(
        {
            "data_demo": str(PROJECT_ROOT / "data" / "demo"),
            "data_processed": str(PROJECT_ROOT / "data" / "processed"),
            "outputs": str(PROJECT_ROOT / "outputs"),
            "tables": str(PROJECT_ROOT / "outputs" / "tables"),
            "figures": str(PROJECT_ROOT / "outputs" / "figures"),
            "logs": str(PROJECT_ROOT / "outputs" / "logs"),
            "checkpoints": str(PROJECT_ROOT / "outputs" / "checkpoints"),
        }
    )
    return cfg


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add standard CLI arguments used by all scripts."""
    parser.add_argument("--config", default=None, help="Path to YAML config.")
    parser.add_argument("--quick", action="store_true", help="Use configs/quick.yaml unless --config is provided.")
    parser.add_argument("--device", default=None, help="cpu, cuda, or auto.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs.")
    return parser


def load_config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Load config using parsed CLI args and apply runtime overrides."""
    cfg = load_config(args.config, quick=args.quick)
    if args.device is not None:
        cfg["device"] = args.device
    if args.epochs is not None:
        cfg["epochs"] = int(args.epochs)
    return cfg


def ensure_output_dirs(cfg: dict[str, Any]) -> None:
    """Create all expected output directories."""
    for key in ["data_demo", "data_processed", "outputs", "tables", "figures", "logs", "checkpoints"]:
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
