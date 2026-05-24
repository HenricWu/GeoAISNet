"""Script-level experiment runner with trace logging."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from src.experiments.experiment_registry import ExperimentSpec
from src.utils.config import PROJECT_ROOT


CORE_STAGES = [
    "scripts/00_generate_demo_data.py",
    "scripts/01_preprocess_data.py",
    "scripts/02_train_geoaisnet.py",
    "scripts/03_run_baselines.py",
    "scripts/04_run_ablation.py",
    "scripts/05_run_uncertainty.py",
    "scripts/06_make_report_assets.py",
]


@dataclass
class StageTrace:
    """Trace entry for one experiment stage."""

    stage: str
    command: list[str]
    started_at: str
    ended_at: str = ""
    elapsed_s: float = 0.0
    status: str = "pending"
    outputs: list[str] = field(default_factory=list)
    returncode: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable trace row."""
        return {
            "stage": self.stage,
            "command": self.command,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "elapsed_s": self.elapsed_s,
            "status": self.status,
            "outputs": self.outputs,
            "returncode": self.returncode,
        }


class ExperimentRunner:
    """Run GeoAISNet scripts sequentially and record JSONL traces."""

    def __init__(self, project_root: str | Path = PROJECT_ROOT, trace_path: str | Path | None = None):
        self.project_root = Path(project_root)
        self.trace_path = Path(trace_path) if trace_path is not None else self.project_root / "outputs" / "logs" / "experiment_trace.jsonl"
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)

    def build_commands(self, spec: ExperimentSpec, stages: list[str] | None = None, quick: bool = False, epochs: int | None = None) -> list[list[str]]:
        """Build commands for selected script stages."""
        selected = stages or CORE_STAGES
        args: list[str] = ["--config", spec.config_path]
        if quick:
            args.append("--quick")
        if epochs is not None:
            args.extend(["--epochs", str(epochs)])
        return [[sys.executable, stage, *args] for stage in selected]

    def _snapshot_outputs(self) -> list[str]:
        """Return a compact list of output files available after a stage."""
        root = self.project_root / "outputs"
        if not root.exists():
            return []
        files = []
        for path in root.rglob("*"):
            if path.is_file() and path.suffix in {".csv", ".md", ".png", ".jsonl", ".pt"}:
                files.append(str(path.relative_to(self.project_root)))
        return sorted(files)[-20:]

    def _write_trace(self, trace: StageTrace) -> None:
        with self.trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")

    def run(self, spec: ExperimentSpec, dry_run: bool = False, stages: list[str] | None = None, quick: bool = False, epochs: int | None = None) -> list[StageTrace]:
        """Run the experiment or record commands in dry-run mode."""
        traces: list[StageTrace] = []
        for command in self.build_commands(spec, stages=stages, quick=quick, epochs=epochs):
            stage = command[1]
            trace = StageTrace(stage=stage, command=command, started_at=datetime.now().isoformat(timespec="seconds"))
            start = time.perf_counter()
            if dry_run:
                trace.status = "dry_run"
                trace.returncode = 0
            else:
                completed = subprocess.run(command, cwd=self.project_root, check=False)
                trace.returncode = int(completed.returncode)
                trace.status = "success" if completed.returncode == 0 else "failed"
            trace.elapsed_s = float(time.perf_counter() - start)
            trace.ended_at = datetime.now().isoformat(timespec="seconds")
            trace.outputs = self._snapshot_outputs()
            self._write_trace(trace)
            traces.append(trace)
            if trace.status == "failed":
                raise RuntimeError(f"Stage failed: {stage}")
        return traces
