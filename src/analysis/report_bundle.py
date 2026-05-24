"""Build human-readable analysis bundles from generated tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.io import save_csv


ANALYSIS_TABLES = [
    "error_decomposition.csv",
    "residual_diagnostics.csv",
    "uncertainty_calibration_extended.csv",
    "robustness_sliced_metrics.csv",
    "feature_sensitivity.csv",
    "failure_cases_topk.csv",
]


def describe_table(path: Path) -> dict[str, object]:
    """Describe one analysis table for the bundle index."""
    if not path.exists():
        return {"table": path.name, "exists": False, "rows": 0, "columns": 0, "key_metric": "", "key_value": ""}
    df = pd.read_csv(path)
    key_metric = ""
    key_value: object = ""
    for candidate in ["RMSE_m", "correction_residual", "mean_prediction_change", "error", "mean_error"]:
        if candidate in df.columns and not df.empty:
            key_metric = candidate
            key_value = float(pd.to_numeric(df[candidate], errors="coerce").dropna().mean())
            break
    return {
        "table": path.name,
        "exists": True,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "key_metric": key_metric,
        "key_value": key_value,
    }


def build_analysis_index(tables_dir: str | Path, output_path: str | Path) -> pd.DataFrame:
    """Create a CSV index for extended analysis tables."""
    tables = Path(tables_dir)
    index = pd.DataFrame([describe_table(tables / name) for name in ANALYSIS_TABLES])
    save_csv(index, output_path)
    return index


def _best_feature_sensitivity(tables_dir: Path) -> str:
    path = tables_dir / "feature_sensitivity.csv"
    if not path.exists():
        return "未生成灵敏度表。"
    df = pd.read_csv(path)
    if df.empty:
        return "灵敏度表为空。"
    top = df.sort_values("mean_prediction_change", ascending=False).iloc[0]
    return f"最敏感输入为 `{top['feature']}`，平均预测变化约 {float(top['mean_prediction_change']):.4f} m。"


def _failure_summary(tables_dir: Path) -> str:
    path = tables_dir / "failure_cases_topk.csv"
    if not path.exists():
        return "未生成失败样本表。"
    df = pd.read_csv(path)
    if df.empty:
        return "失败样本表为空。"
    env = df["environment"].value_counts().idxmax() if "environment" in df.columns else "unknown"
    max_error = float(df["error"].max()) if "error" in df.columns else 0.0
    return f"top-k 失败样本中最常见环境为 `{env}`，最大残差约 {max_error:.4f} m。"


def _robustness_summary(tables_dir: Path) -> str:
    path = tables_dir / "robustness_sliced_metrics.csv"
    if not path.exists():
        return "未生成鲁棒性切片表。"
    df = pd.read_csv(path)
    env = df[df["slice"] == "environment"] if "slice" in df.columns else pd.DataFrame()
    if env.empty:
        return "鲁棒性切片缺少 environment 行。"
    worst = env.sort_values("RMSE_m", ascending=False).iloc[0]
    best = env.sort_values("RMSE_m", ascending=True).iloc[0]
    return f"环境切片中 `{worst['value']}` RMSE 最高，`{best['value']}` RMSE 最低。"


def write_analysis_narrative(project_root: str | Path, output_path: str | Path | None = None) -> Path:
    """Write a compact Markdown narrative for the extended analysis outputs."""
    root = Path(project_root)
    tables = root / "outputs" / "tables"
    index = build_analysis_index(tables, tables / "analysis_bundle_index.csv")
    output = Path(output_path) if output_path is not None else root / "outputs" / "analysis_bundle.md"
    lines = [
        "# Extended Analysis Bundle",
        "",
        "本文件汇总扩展误差分析输出，帮助课程报告撰写时快速定位关键表格和图像。",
        "",
        f"- 分析表数量：{len(index)}",
        f"- 已生成表数量：{int(index['exists'].sum())}",
        "",
        "## 自动摘要",
        "",
        f"- {_robustness_summary(tables)}",
        f"- {_best_feature_sensitivity(tables)}",
        f"- {_failure_summary(tables)}",
        "",
        "## 表格索引",
        "",
        "| table | rows | columns | key metric | key value |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    for _, row in index.iterrows():
        value = row["key_value"]
        if isinstance(value, float):
            value_text = f"{value:.4f}"
        else:
            value_text = str(value)
        lines.append(f"| {row['table']} | {row['rows']} | {row['columns']} | {row['key_metric']} | {value_text} |")
    lines.extend(
        [
            "",
            "## 使用建议",
            "",
            "- 报告正文优先引用环境鲁棒性、扩展 baseline、误差分解和失败案例。",
            "- 如果使用真实数据，应补充真实数据 readiness 报告，而不是直接套用 synthetic 结论。",
            "",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    return output
