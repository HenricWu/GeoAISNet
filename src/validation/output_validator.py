"""Validation for generated tables, figures, logs, and checkpoints."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


CORE_TABLES = [
    "geoaisnet_test_metrics.csv",
    "table_5_3_method_comparison.csv",
    "table_5_2_environment_metrics.csv",
]
CORE_FIGURES = ["training_curve.png", "method_comparison_bar.png", "environment_rmse_bar.png"]


def _status_row(check: str, ok: bool, detail: str) -> dict[str, object]:
    return {"check": check, "status": "PASS" if ok else "FAIL", "detail": detail}


def validate_output_dirs(project_root: str | Path) -> pd.DataFrame:
    """Check core output directories."""
    root = Path(project_root)
    rows = []
    for rel in ["outputs/tables", "outputs/figures", "outputs/logs", "outputs/checkpoints"]:
        path = root / rel
        rows.append(_status_row(rel, path.exists() and path.is_dir(), str(path)))
    return pd.DataFrame(rows)


def validate_core_tables(project_root: str | Path) -> pd.DataFrame:
    """Check core CSV tables are present and non-empty."""
    root = Path(project_root)
    rows = []
    for name in CORE_TABLES:
        path = root / "outputs" / "tables" / name
        ok = path.exists() and path.stat().st_size > 0
        if ok:
            try:
                ok = not pd.read_csv(path).empty
            except Exception:
                ok = False
        rows.append(_status_row(f"table.{name}", ok, str(path)))
    return pd.DataFrame(rows)


def validate_core_figures(project_root: str | Path, min_bytes: int = 1024) -> pd.DataFrame:
    """Check core figure files exist and are not tiny placeholders."""
    root = Path(project_root)
    rows = []
    for name in CORE_FIGURES:
        path = root / "outputs" / "figures" / name
        ok = path.exists() and path.stat().st_size >= min_bytes
        rows.append(_status_row(f"figure.{name}", ok, f"{path} bytes={path.stat().st_size if path.exists() else 0}"))
    return pd.DataFrame(rows)


def validate_outputs(project_root: str | Path) -> pd.DataFrame:
    """Run all output validation checks."""
    frames = [validate_output_dirs(project_root), validate_core_tables(project_root), validate_core_figures(project_root)]
    return pd.concat(frames, ignore_index=True)
