"""Configuration validation for GeoAISNet YAML files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import load_config


REQUIRED_TOP_LEVEL = {
    "seed": int,
    "num_samples": int,
    "image_size": int,
    "epochs": int,
    "batch_size": int,
    "learning_rate": float,
    "weight_decay": float,
    "device": str,
    "model": dict,
    "loss": dict,
}

REQUIRED_MODEL_FIELDS = {
    "image_channels",
    "image_feature_dim",
    "ais_feature_dim",
    "det_feature_dim",
    "hidden_dim",
    "fusion",
    "fc_depth",
    "use_layernorm",
    "use_cbam",
    "use_depthwise",
    "dropout",
    "output_log_var",
}


def validate_config_dict(cfg: dict[str, Any]) -> pd.DataFrame:
    """Validate config values and return a row-per-check dataframe."""
    rows: list[dict[str, object]] = []
    for key, expected in REQUIRED_TOP_LEVEL.items():
        present = key in cfg
        valid_type = present and isinstance(cfg[key], expected)
        if expected is float and present and isinstance(cfg[key], (int, float)):
            valid_type = True
        rows.append({"check": f"top_level.{key}", "status": "PASS" if present and valid_type else "FAIL", "detail": "required field"})
    model = cfg.get("model", {})
    for key in REQUIRED_MODEL_FIELDS:
        rows.append({"check": f"model.{key}", "status": "PASS" if key in model else "FAIL", "detail": "required model field"})
    numeric_checks = [
        ("num_samples_positive", int(cfg.get("num_samples", 0)) > 0),
        ("image_size_positive", int(cfg.get("image_size", 0)) > 0),
        ("epochs_nonnegative", int(cfg.get("epochs", 0)) >= 0),
        ("batch_size_positive", int(cfg.get("batch_size", 0)) > 0),
        ("learning_rate_positive", float(cfg.get("learning_rate", 0.0)) > 0.0),
        ("dropout_range", 0.0 <= float(model.get("dropout", 0.0)) < 1.0),
        ("fusion_known", str(model.get("fusion", "")) in {"concat", "add"}),
        ("device_known", str(cfg.get("device", "")) in {"auto", "cpu", "cuda"}),
    ]
    for check, ok in numeric_checks:
        rows.append({"check": check, "status": "PASS" if ok else "FAIL", "detail": "value range"})
    return pd.DataFrame(rows)


def validate_config(config_path: str | Path, quick: bool = False) -> pd.DataFrame:
    """Load and validate one config file."""
    cfg = load_config(config_path, quick=quick)
    out = validate_config_dict(cfg)
    out.insert(0, "config_path", str(Path(config_path)))
    return out


def validate_config_files(config_paths: list[str | Path]) -> pd.DataFrame:
    """Validate multiple config files."""
    frames = [validate_config(path) for path in config_paths]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
