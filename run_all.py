"""One-command GeoAISNet course report experiment pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from src.utils.config import PROJECT_ROOT, add_common_args, ensure_output_dirs, load_config_from_args


PIPELINE = [
    "scripts/00_generate_demo_data.py",
    "scripts/01_preprocess_data.py",
    "scripts/02_train_geoaisnet.py",
    "scripts/03_run_baselines.py",
    "scripts/04_run_ablation.py",
    "scripts/05_run_uncertainty.py",
    "scripts/06_make_report_assets.py",
    "scripts/07_quick_test.py",
]

EXTENDED_PIPELINE = [
    "scripts/08_run_multiseed.py",
    "scripts/09_run_cross_validation.py",
    "scripts/10_run_hyperparameter_sweep.py",
    "scripts/11_analyze_errors.py",
    "scripts/12_validate_submission.py",
    "scripts/14_generate_code_inventory.py",
]


def build_pipeline_commands(config: str | None = None, quick: bool = False, device: str | None = None, epochs: int | None = None) -> list[list[str]]:
    """Build subprocess commands for each pipeline stage."""
    args: list[str] = []
    if config:
        args.extend(["--config", config])
    if quick:
        args.append("--quick")
    if device:
        args.extend(["--device", device])
    if epochs is not None:
        args.extend(["--epochs", str(epochs)])
    return [[sys.executable, script, *args] for script in PIPELINE]


def build_extended_commands(config: str | None = None, quick: bool = False, device: str | None = None, epochs: int | None = None) -> list[list[str]]:
    """Build commands for optional extended engineering outputs."""
    args: list[str] = []
    if config:
        args.extend(["--config", config])
    if quick:
        args.append("--quick")
    if device:
        args.extend(["--device", device])
    if epochs is not None:
        args.extend(["--epochs", str(epochs)])
    return [[sys.executable, script, *args] for script in EXTENDED_PIPELINE]


def run_pipeline(args: argparse.Namespace) -> None:
    """Run all pipeline stages sequentially."""
    cfg = load_config_from_args(args)
    ensure_output_dirs(cfg)
    for cmd in build_pipeline_commands(args.config, args.quick, args.device, args.epochs):
        print(f"\n[GeoAISNet] Running: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    if getattr(args, "extended", False):
        for cmd in build_extended_commands(args.config, args.quick, args.device, args.epochs):
            print(f"\n[GeoAISNet:extended] Running: {' '.join(cmd)}")
            subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    tables = Path(cfg["paths"]["tables"])
    figures = Path(cfg["paths"]["figures"])
    report = Path(cfg["paths"]["outputs"]) / "course_report_results.md"
    print("\nGeoAISNet quick pipeline completed.")
    print(f"Project path: {PROJECT_ROOT}")
    print(f"Main tables: {tables}")
    print(f"Main figures: {figures}")
    print(f"Report summary: {report}")
    print("Copyable commands:")
    print("  python run_all.py --quick")
    print("  python run_all.py --quick --extended")
    print("  python run_all.py --config configs/default.yaml")
    print("  pytest tests")


def main() -> None:
    """CLI entry point."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--extended", action="store_true", help="Run optional multiseed, CV, sweep, analysis, audit, and code inventory stages.")
    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
