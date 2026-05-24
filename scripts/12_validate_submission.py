"""Run GeoAISNet course submission validation and audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import PROJECT_ROOT, add_common_args
from src.validation.artifact_manifest import write_artifact_manifest
from src.validation.readme_auditor import write_readme_audit
from src.validation.submission_auditor import run_submission_audit


def main() -> None:
    """CLI entry point."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    config = args.config or "configs/quick.yaml"
    audit = run_submission_audit(PROJECT_ROOT, [config])
    write_artifact_manifest(PROJECT_ROOT)
    write_readme_audit(PROJECT_ROOT / "README.md", PROJECT_ROOT / "outputs" / "tables" / "readme_audit.csv")
    print(audit)


if __name__ == "__main__":
    main()
