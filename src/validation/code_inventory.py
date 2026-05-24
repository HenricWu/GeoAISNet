"""Code inventory generation for project submission packaging."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.utils.io import save_csv


SCAN_DIRS = ("src", "scripts", "tests")


def _has_module_docstring(tree: ast.AST) -> bool:
    return bool(ast.get_docstring(tree))


def _purpose_from_path(path: Path) -> str:
    parts = path.parts
    text = path.stem.replace("_", " ")
    if "experiments" in parts:
        return f"Experiment management: {text}"
    if "analysis" in parts:
        return f"Error analysis: {text}"
    if "realdata" in parts:
        return f"Real data adapter: {text}"
    if "evaluation" in parts:
        return f"Evaluation utility: {text}"
    if "visualization" in parts:
        return f"Report visualization: {text}"
    if "validation" in parts:
        return f"Validation and audit: {text}"
    if "scripts" in parts:
        return f"Command script: {text}"
    if "tests" in parts:
        return f"Automated test: {text}"
    return f"Core module: {text}"


def _docstring_line_numbers(tree: ast.AST) -> set[int]:
    lines: set[int] = set()
    nodes: Iterable[ast.AST] = ast.walk(tree)
    for node in nodes:
        body = getattr(node, "body", None)
        if not body or not isinstance(body, list):
            continue
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) and isinstance(first.value.value, str):
            start = getattr(first, "lineno", 0)
            end = getattr(first, "end_lineno", start)
            lines.update(range(start, end + 1))
    return lines


def analyze_python_file(path: str | Path, project_root: str | Path) -> dict[str, object]:
    """Analyze one Python file for code inventory metrics."""
    root = Path(project_root)
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    tree = ast.parse(text)
    doc_lines = _docstring_line_numbers(tree)
    code_lines = 0
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or idx in doc_lines:
            continue
        code_lines += 1
    functions = sum(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in ast.walk(tree))
    classes = sum(isinstance(node, ast.ClassDef) for node in ast.walk(tree))
    rel = file_path.relative_to(root)
    return {
        "path": str(rel),
        "num_lines": len(lines),
        "num_code_lines": int(code_lines),
        "num_functions": int(functions),
        "num_classes": int(classes),
        "has_docstring": _has_module_docstring(tree),
        "purpose": _purpose_from_path(rel),
        "is_enhancement": any(part in rel.parts for part in ["experiments", "analysis", "realdata", "evaluation", "visualization", "validation", "cli"])
        or rel.parts[0] in {"scripts", "tests"},
    }


def collect_python_files(project_root: str | Path, scan_dirs: Iterable[str] = SCAN_DIRS) -> list[Path]:
    """Collect Python files under configured directories."""
    root = Path(project_root)
    files: list[Path] = []
    for rel in scan_dirs:
        directory = root / rel
        if directory.exists():
            files.extend(sorted(path for path in directory.rglob("*.py") if "__pycache__" not in path.parts))
    return files


def build_code_inventory(project_root: str | Path, output_csv: str | Path | None = None, output_md: str | Path | None = None) -> pd.DataFrame:
    """Build code inventory CSV and Markdown summary."""
    root = Path(project_root)
    rows = [analyze_python_file(path, root) for path in collect_python_files(root)]
    inventory = pd.DataFrame(rows).sort_values("path").reset_index(drop=True)
    if output_csv is None:
        output_csv = root / "outputs" / "tables" / "code_inventory.csv"
    if output_md is None:
        output_md = root / "outputs" / "code_inventory.md"
    save_csv(inventory, output_csv)
    summary = {
        "files": int(len(inventory)),
        "code_lines": int(inventory["num_code_lines"].sum()) if not inventory.empty else 0,
        "functions": int(inventory["num_functions"].sum()) if not inventory.empty else 0,
        "classes": int(inventory["num_classes"].sum()) if not inventory.empty else 0,
        "enhancement_code_lines": int(inventory.loc[inventory["is_enhancement"], "num_code_lines"].sum()) if not inventory.empty else 0,
    }
    md_lines = [
        "# Code Inventory",
        "",
        f"- Python files: {summary['files']}",
        f"- Effective code lines: {summary['code_lines']}",
        f"- Enhancement code lines: {summary['enhancement_code_lines']}",
        f"- Functions: {summary['functions']}",
        f"- Classes: {summary['classes']}",
        "",
        "| path | code lines | functions | classes | purpose |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for _, row in inventory.iterrows():
        md_lines.append(f"| {row['path']} | {row['num_code_lines']} | {row['num_functions']} | {row['num_classes']} | {row['purpose']} |")
    md_path = Path(output_md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return inventory
