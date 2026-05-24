"""Unified argparse CLI for GeoAISNet workflows."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from src.utils.config import PROJECT_ROOT


COMMAND_TO_SCRIPT = {
    "generate-data": "scripts/00_generate_demo_data.py",
    "preprocess": "scripts/01_preprocess_data.py",
    "train": "scripts/02_train_geoaisnet.py",
    "evaluate": "scripts/06_make_report_assets.py",
    "baselines": "scripts/03_run_baselines.py",
    "ablation": "scripts/04_run_ablation.py",
    "uncertainty": "scripts/05_run_uncertainty.py",
    "analyze-errors": "scripts/11_analyze_errors.py",
    "audit": "scripts/12_validate_submission.py",
}


def _run_script(script: str, config: str | None, quick: bool, extra: list[str] | None = None) -> int:
    """Run a project script with standard config arguments."""
    cmd = [sys.executable, script]
    if config:
        cmd.extend(["--config", config])
    if quick:
        cmd.append("--quick")
    if extra:
        cmd.extend(extra)
    completed = subprocess.run(cmd, cwd=PROJECT_ROOT, check=False)
    return int(completed.returncode)


def run_all(quick: bool = False, extended: bool = False, config: str | None = None) -> int:
    """Run the top-level pipeline through run_all.py."""
    cmd = [sys.executable, "run_all.py"]
    if config:
        cmd.extend(["--config", config])
    if quick:
        cmd.append("--quick")
    if extended:
        cmd.append("--extended")
    completed = subprocess.run(cmd, cwd=PROJECT_ROOT, check=False)
    return int(completed.returncode)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="GeoAISNet unified command line interface")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in COMMAND_TO_SCRIPT:
        cmd = sub.add_parser(command)
        cmd.add_argument("--config", default="configs/quick.yaml")
        cmd.add_argument("--quick", action="store_true")
    all_cmd = sub.add_parser("all")
    all_cmd.add_argument("--config", default=None)
    all_cmd.add_argument("--quick", action="store_true")
    all_cmd.add_argument("--extended", action="store_true")
    manifest = sub.add_parser("realdata-manifest")
    manifest.add_argument("--config", default="configs/quick.yaml")
    manifest.add_argument("--raw-dir", default="data/raw")
    manifest.add_argument("--out-dir", default="data/processed")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "all":
        return run_all(quick=bool(args.quick), extended=bool(args.extended), config=args.config)
    if args.command == "realdata-manifest":
        return _run_script("scripts/13_build_realdata_manifest.py", args.config, False, ["--raw-dir", args.raw_dir, "--out-dir", args.out_dir])
    return _run_script(COMMAND_TO_SCRIPT[args.command], args.config, bool(args.quick))


if __name__ == "__main__":
    raise SystemExit(main())
