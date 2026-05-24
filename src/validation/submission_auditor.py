"""Course submission auditing for GeoAISNet deliverables."""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

from src.validation.config_validator import validate_config_files
from src.validation.data_validator import validate_all_data
from src.validation.output_validator import validate_outputs
from src.utils.io import save_csv


def _audit_row(check: str, status: str, detail: str) -> dict[str, object]:
    return {"check": check, "status": status, "detail": detail}


def _contains_text(path: Path, needle: str) -> bool:
    return path.exists() and needle.lower() in path.read_text(encoding="utf-8").lower()


def _source_placeholder_findings(project_root: Path) -> list[str]:
    findings: list[str] = []
    for path in sorted([*project_root.joinpath("src").rglob("*.py"), *project_root.joinpath("scripts").rglob("*.py"), *project_root.joinpath("tests").rglob("*.py")]):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        blocked_tokens = ("TO" + "DO", "Not" + "Implemented" + "Error")
        if any(token in text for token in blocked_tokens):
            findings.append(str(path.relative_to(project_root)))
            continue
        tree = ast.parse(text)
        if any(isinstance(node, ast.Pass) for node in ast.walk(tree)):
            findings.append(str(path.relative_to(project_root)))
    return findings


def audit_submission(project_root: str | Path, config_paths: list[str | Path] | None = None) -> pd.DataFrame:
    """Run submission-readiness checks and return an audit dataframe."""
    root = Path(project_root)
    readme = root / "README.md"
    rows = [
        _audit_row("README exists", "PASS" if readme.exists() else "FAIL", "README.md"),
        _audit_row("README environment", "PASS" if _contains_text(readme, "pip install -r requirements.txt") else "WARN", "environment command"),
        _audit_row("requirements.txt exists", "PASS" if (root / "requirements.txt").exists() else "FAIL", "dependency list"),
        _audit_row("tests directory", "PASS" if any((root / "tests").glob("test_*.py")) else "FAIL", "pytest samples"),
        _audit_row("quick command documented", "PASS" if _contains_text(readme, "python run_all.py --quick") else "WARN", "quick command"),
        _audit_row("results table directory", "PASS" if any((root / "outputs" / "tables").glob("*.csv")) else "WARN", "CSV outputs"),
        _audit_row("figure directory", "PASS" if any((root / "outputs" / "figures").glob("*.png")) else "WARN", "PNG outputs"),
        _audit_row("course report summary", "PASS" if (root / "outputs" / "course_report_results.md").exists() else "WARN", "summary markdown"),
        _audit_row("synthetic demo statement", "PASS" if _contains_text(readme, "synthetic") else "WARN", "demo limitation"),
        _audit_row("real data replacement statement", "PASS" if _contains_text(readme, "真实数据") else "WARN", "real-data instructions"),
    ]
    placeholders = _source_placeholder_findings(root)
    rows.append(_audit_row("placeholder source scan", "PASS" if not placeholders else "FAIL", ",".join(placeholders) if placeholders else "no executable placeholders"))
    config_paths = config_paths or ["configs/quick.yaml", "configs/default.yaml", "configs/ablation.yaml"]
    config_df = validate_config_files([root / path for path in config_paths if (root / path).exists()])
    if not config_df.empty:
        rows.append(_audit_row("config validation", "PASS" if (config_df["status"] != "FAIL").all() else "FAIL", f"{len(config_df)} checks"))
    data_df = validate_all_data(root)
    rows.append(_audit_row("data validation", "PASS" if (data_df["status"] != "FAIL").all() else "WARN", f"{len(data_df)} checks"))
    out_df = validate_outputs(root)
    rows.append(_audit_row("output validation", "PASS" if (out_df["status"] != "FAIL").all() else "WARN", f"{len(out_df)} checks"))
    return pd.DataFrame(rows)


def write_audit_report(audit_df: pd.DataFrame, output_md: str | Path) -> Path:
    """Write a Markdown audit report."""
    counts = audit_df["status"].value_counts().to_dict() if not audit_df.empty else {}
    overall = "PASS" if counts.get("FAIL", 0) == 0 else "FAIL"
    if overall == "PASS" and counts.get("WARN", 0) > 0:
        overall = "WARN"
    lines = [
        "# GeoAISNet Submission Audit",
        "",
        f"Overall status: **{overall}**",
        "",
        f"- PASS: {counts.get('PASS', 0)}",
        f"- WARN: {counts.get('WARN', 0)}",
        f"- FAIL: {counts.get('FAIL', 0)}",
        "",
        "| check | status | detail |",
        "| --- | --- | --- |",
    ]
    for _, row in audit_df.iterrows():
        lines.append(f"| {row['check']} | {row['status']} | {str(row['detail']).replace('|', '/')} |")
    path = Path(output_md)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_submission_audit(project_root: str | Path, config_paths: list[str | Path] | None = None) -> pd.DataFrame:
    """Run audit and write CSV plus Markdown outputs."""
    root = Path(project_root)
    audit = audit_submission(root, config_paths)
    save_csv(audit, root / "outputs" / "tables" / "submission_audit.csv")
    write_audit_report(audit, root / "outputs" / "submission_audit_report.md")
    return audit
