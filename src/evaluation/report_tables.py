"""Convert CSV result tables into LaTeX snippets for course reports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


DEFAULT_TABLES = {
    "table_baselines_extended.csv": "baselines_extended.tex",
    "multiseed_metrics.csv": "multiseed_metrics.tex",
    "cross_validation_metrics.csv": "cross_validation_metrics.tex",
    "hyperparameter_sweep.csv": "hyperparameter_sweep.tex",
    "error_decomposition.csv": "error_decomposition.tex",
    "robustness_sliced_metrics.csv": "robustness_sliced_metrics.tex",
    "model_ranking.csv": "model_ranking.tex",
}


def dataframe_to_latex(df: pd.DataFrame, caption: str, label: str, max_rows: int = 30) -> str:
    """Render a dataframe as a compact LaTeX table string."""
    shown = df.head(max_rows).copy()
    for col in shown.select_dtypes(include=["float", "float32", "float64"]).columns:
        shown[col] = shown[col].map(lambda value: f"{float(value):.4f}")
    header = " & ".join(str(col).replace("_", "\\_") for col in shown.columns)
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{tab:{label}}}",
        "\\begin{tabular}{" + "l" * len(shown.columns) + "}",
        "\\hline",
        header + " \\\\",
        "\\hline",
    ]
    for _, row in shown.iterrows():
        values = [str(row[col]).replace("_", "\\_") for col in shown.columns]
        lines.append(" & ".join(values) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


def csv_to_latex(csv_path: str | Path, tex_path: str | Path, caption: str | None = None) -> Path:
    """Convert one CSV table to a LaTeX file."""
    src = Path(csv_path)
    dst = Path(tex_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(src)
    title = caption or src.stem.replace("_", " ").title()
    label = src.stem
    dst.write_text(dataframe_to_latex(df, title, label), encoding="utf-8")
    return dst


def export_report_latex_tables(tables_dir: str | Path, output_dir: str | Path, mapping: dict[str, str] | None = None) -> list[Path]:
    """Export all known result CSVs to LaTeX snippets."""
    tables = Path(tables_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exports: list[Path] = []
    for csv_name, tex_name in (mapping or DEFAULT_TABLES).items():
        csv_path = tables / csv_name
        if csv_path.exists():
            exports.append(csv_to_latex(csv_path, out_dir / tex_name))
    return exports
