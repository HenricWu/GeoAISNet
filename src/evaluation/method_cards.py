"""Generate compact method cards from comparison tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.io import save_csv


def _method_strength(row: pd.Series, best_rmse: float) -> str:
    """Create a short strength label from a result row."""
    rmse = float(row.get("RMSE_m", 0.0))
    time_s = float(row.get("InferenceTime_s", 0.0))
    if rmse <= best_rmse * 1.05:
        accuracy = "high"
    elif rmse <= best_rmse * 1.35:
        accuracy = "medium"
    else:
        accuracy = "low"
    speed = "fast" if time_s < 0.01 else "moderate" if time_s < 0.08 else "slow"
    return f"{accuracy}_accuracy_{speed}"


def build_method_cards(table: pd.DataFrame) -> pd.DataFrame:
    """Build one method-card row per method."""
    if table.empty:
        return pd.DataFrame()
    best_rmse = float(pd.to_numeric(table["RMSE_m"], errors="coerce").min()) if "RMSE_m" in table.columns else 0.0
    rows: list[dict[str, object]] = []
    for _, row in table.iterrows():
        method = str(row.get("method", row.get("config", "unknown")))
        rmse = float(row.get("RMSE_m", 0.0))
        mae = float(row.get("MAE_m", 0.0))
        time_s = float(row.get("InferenceTime_s", 0.0))
        rows.append(
            {
                "method": method,
                "rmse_m": rmse,
                "mae_m": mae,
                "inference_time_s": time_s,
                "relative_rmse_to_best": rmse / best_rmse if best_rmse > 1e-12 else 0.0,
                "profile": _method_strength(row, best_rmse if best_rmse > 0 else rmse),
                "report_note": f"{method} produced RMSE={rmse:.3f}m and MAE={mae:.3f}m on the current split.",
            }
        )
    return pd.DataFrame(rows)


def write_method_cards_markdown(cards: pd.DataFrame, path: str | Path) -> Path:
    """Write method cards as Markdown."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Method Cards", "", "这些卡片从当前实验表自动生成，用于课程报告撰写时快速描述方法表现。", ""]
    if cards.empty:
        lines.append("未找到可用方法表。")
    for _, row in cards.iterrows():
        lines.extend(
            [
                f"## {row['method']}",
                "",
                f"- RMSE: {float(row['rmse_m']):.4f} m",
                f"- MAE: {float(row['mae_m']):.4f} m",
                f"- Inference time: {float(row['inference_time_s']):.6f} s",
                f"- Profile: `{row['profile']}`",
                f"- Note: {row['report_note']}",
                "",
            ]
        )
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


def generate_method_cards(tables_dir: str | Path, output_dir: str | Path) -> pd.DataFrame:
    """Read extended baseline table and write method-card outputs."""
    tables = Path(tables_dir)
    source = tables / "table_baselines_extended.csv"
    if source.exists():
        table = pd.read_csv(source)
    else:
        fallback = tables / "table_5_3_method_comparison.csv"
        table = pd.read_csv(fallback) if fallback.exists() else pd.DataFrame()
    cards = build_method_cards(table)
    save_csv(cards, tables / "method_cards.csv")
    write_method_cards_markdown(cards, Path(output_dir) / "method_cards.md")
    return cards
