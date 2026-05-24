"""Tests for code inventory generation."""

from __future__ import annotations

from pathlib import Path

from src.validation.code_inventory import analyze_python_file, build_code_inventory


def test_analyze_python_file_counts_current_file() -> None:
    """Inventory analyzer counts functions in this test file."""
    info = analyze_python_file(Path(__file__), Path.cwd())
    assert info["num_functions"] >= 1
    assert info["num_code_lines"] > 0


def test_build_code_inventory_writes_outputs(tmp_path: Path) -> None:
    """Inventory builder writes CSV and Markdown outputs."""
    csv_path = tmp_path / "inventory.csv"
    md_path = tmp_path / "inventory.md"
    df = build_code_inventory(Path.cwd(), csv_path, md_path)
    assert csv_path.exists()
    assert md_path.exists()
    assert not df.empty
