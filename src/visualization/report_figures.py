"""Unified report figure generation entry points."""

from __future__ import annotations

from pathlib import Path

from src.visualization.error_maps import plot_error_vector_field_from_csv
from src.visualization.matching_plots import plot_matching_heatmap_from_csv
from src.visualization.model_diagnostics import plot_prediction_vs_target_from_csv
from src.visualization.trajectory_plots import plot_from_demo_files


def generate_extended_report_figures(project_root: str | Path) -> list[Path]:
    """Generate all extended report figures that can be built from current artifacts."""
    root = Path(project_root)
    figures = root / "outputs" / "figures"
    generated: list[Path] = []
    ais_path = root / "data" / "demo" / "ais.csv"
    if ais_path.exists():
        out = figures / "ais_cleaning_trajectory.png"
        plot_from_demo_files(ais_path, out)
        generated.append(out)
    matched_path = root / "data" / "processed" / "matched_pairs.csv"
    if matched_path.exists():
        out = figures / "fuzzy_matching_heatmap.png"
        plot_matching_heatmap_from_csv(matched_path, out)
        generated.append(out)
    pred_path = root / "outputs" / "geoaisnet_predictions.csv"
    if pred_path.exists():
        out = figures / "error_vector_field.png"
        plot_error_vector_field_from_csv(pred_path, out)
        generated.append(out)
        out = figures / "prediction_vs_target.png"
        plot_prediction_vs_target_from_csv(pred_path, out)
        generated.append(out)
    return generated
