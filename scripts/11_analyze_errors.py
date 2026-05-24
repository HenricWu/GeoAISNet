"""Run extended error analysis, diagnostics, visualization, and report aggregation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.calibration_analysis import run_calibration_analysis
from src.analysis.error_decomposition import run_error_decomposition
from src.analysis.failure_case_mining import run_failure_case_mining
from src.analysis.feature_sensitivity import feature_sensitivity
from src.analysis.residual_diagnostics import run_residual_diagnostics
from src.analysis.report_bundle import write_analysis_narrative
from src.analysis.robustness_report import run_robustness_report
from src.evaluation.bootstrap_ci import bootstrap_from_prediction_csv
from src.evaluation.method_cards import generate_method_cards
from src.evaluation.ranking import build_model_ranking
from src.evaluation.report_tables import export_report_latex_tables
from src.evaluation.statistical_tests import statistical_tests_from_outputs
from src.experiments.result_aggregator import write_extended_report
from src.utils.config import PROJECT_ROOT, add_common_args, ensure_output_dirs, load_config_from_args
from src.visualization.report_figures import generate_extended_report_figures


def run_all_analysis(cfg: dict) -> None:
    """Run every extended analysis module and write outputs."""
    ensure_output_dirs(cfg)
    root = Path(cfg["project_root"])
    tables = Path(cfg["paths"]["tables"])
    figures = Path(cfg["paths"]["figures"])
    pred_csv = root / "outputs" / "geoaisnet_predictions.csv"
    samples_csv = root / "data" / "processed" / "samples.csv"
    if not pred_csv.exists():
        raise FileNotFoundError(f"Prediction CSV missing: {pred_csv}")
    run_error_decomposition(pred_csv, tables / "error_decomposition.csv")
    run_residual_diagnostics(pred_csv, tables / "residual_diagnostics.csv", figures)
    run_calibration_analysis(pred_csv, tables / "uncertainty_calibration_extended.csv", figures / "uncertainty_reliability_diagram.png")
    run_robustness_report(pred_csv, tables / "robustness_sliced_metrics.csv", figures / "robustness_slices.png")
    feature_sensitivity(cfg, root / "outputs" / "checkpoints" / "best_geoaisnet.pt", samples_csv, tables / "feature_sensitivity.csv", figures / "feature_sensitivity.png")
    run_failure_case_mining(pred_csv, tables / "failure_cases_topk.csv", figures / "failure_cases_grid.png", PROJECT_ROOT, top_k=12)
    bootstrap_from_prediction_csv(pred_csv, tables / "bootstrap_ci.csv", n_bootstrap=100 if cfg.get("quick") else 1000, seed=int(cfg["seed"]))
    statistical_tests_from_outputs(root / "outputs")
    build_model_ranking(tables)
    generate_extended_report_figures(root)
    generate_method_cards(tables, root / "outputs")
    export_report_latex_tables(tables, root / "outputs" / "report_latex_tables")
    write_analysis_narrative(root)
    write_extended_report(root)


def main() -> None:
    """CLI entry point."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = load_config_from_args(args)
    run_all_analysis(cfg)
    print("Extended error analysis completed.")


if __name__ == "__main__":
    main()
