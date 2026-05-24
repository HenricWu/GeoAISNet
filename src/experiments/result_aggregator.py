"""Aggregate generated result tables and extended report summaries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.io import save_csv


def summarize_csv(path: Path) -> dict[str, object]:
    """Summarize one CSV result table."""
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return {"table": path.name, "rows": 0, "columns": 0, "numeric_columns": 0, "status": f"read_error:{exc}"}
    numeric_cols = df.select_dtypes(include=["number"]).columns
    summary: dict[str, object] = {
        "table": path.name,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "numeric_columns": int(len(numeric_cols)),
        "status": "ok" if not df.empty else "empty",
    }
    for col in numeric_cols[:6]:
        summary[f"{col}_mean"] = float(df[col].mean())
    return summary


def aggregate_result_tables(tables_dir: str | Path, output_path: str | Path | None = None) -> pd.DataFrame:
    """Read all result CSV files and build a summary index."""
    tables = Path(tables_dir)
    rows = [summarize_csv(path) for path in sorted(tables.glob("*.csv"))]
    out = pd.DataFrame(rows)
    dest = Path(output_path) if output_path is not None else tables / "all_results_summary.csv"
    save_csv(out, dest)
    return out


def _table_section(title: str, path: Path, max_rows: int = 12) -> list[str]:
    """Render a compact Markdown table section."""
    if not path.exists():
        return [f"## {title}", "", "未生成该表格。", ""]
    df = pd.read_csv(path)
    if df.empty:
        return [f"## {title}", "", "表格为空。", ""]
    shown = df.head(max_rows).copy()
    for col in shown.select_dtypes(include=["float", "float32", "float64"]).columns:
        shown[col] = shown[col].map(lambda value: f"{float(value):.4f}")
    lines = [f"## {title}", "", "| " + " | ".join(shown.columns) + " |", "| " + " | ".join(["---"] * len(shown.columns)) + " |"]
    for _, row in shown.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in shown.columns) + " |")
    lines.append("")
    return lines


def write_extended_report(project_root: str | Path) -> Path:
    """Write an extended course-report results Markdown file."""
    root = Path(project_root)
    tables = root / "outputs" / "tables"
    summary = aggregate_result_tables(tables)
    lines = [
        "# GeoAISNet Extended Experiment Summary",
        "",
        "本文件由扩展实验脚本自动汇总生成，覆盖 baseline、稳定性、交叉验证、误差分析、真实数据接入审计和提交检查等结果。",
        "",
        "当前工程仍定位为课程报告配套的可复现实验工程；synthetic demo 结果不能表述为真实海试结论。",
        "",
        f"- 汇总表数量：{len(summary)}",
        f"- 非空结果表：{int((summary['status'] == 'ok').sum()) if not summary.empty else 0}",
        "",
    ]
    sections = [
        ("扩展 Baseline 对比", tables / "table_baselines_extended.csv"),
        ("多随机种子稳定性", tables / "multiseed_metrics.csv"),
        ("分层交叉验证", tables / "cross_validation_metrics.csv"),
        ("超参数搜索", tables / "hyperparameter_sweep.csv"),
        ("误差分解", tables / "error_decomposition.csv"),
        ("鲁棒性切片", tables / "robustness_sliced_metrics.csv"),
        ("模型综合排名", tables / "model_ranking.csv"),
        ("结果文件索引", tables / "all_results_summary.csv"),
    ]
    for title, path in sections:
        lines.extend(_table_section(title, path))
    lines.extend(
        [
            "## 结论提示",
            "",
            "- 扩展 baseline 用统一结构化特征真实计算，不使用固定报告数字。",
            "- 多种子、交叉验证和超参数搜索用于观察稳定性，不替代真实外部数据验证。",
            "- 真实数据字段不足时只生成候选配准对，不生成伪监督标签。",
            "",
        ]
    )
    out = root / "outputs" / "course_report_results_extended.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
