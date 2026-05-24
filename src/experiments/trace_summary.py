"""Summarize experiment trace JSONL files."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.utils.io import save_csv


def read_trace_jsonl(path: str | Path) -> pd.DataFrame:
    """Read an experiment trace JSONL file."""
    trace_path = Path(path)
    if not trace_path.exists():
        return pd.DataFrame()
    rows = []
    with trace_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def summarize_trace(trace_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize stage status and elapsed time from trace rows."""
    if trace_df.empty:
        return pd.DataFrame(columns=["status", "num_stages", "total_elapsed_s", "mean_elapsed_s"])
    grouped = trace_df.groupby("status").agg(num_stages=("stage", "count"), total_elapsed_s=("elapsed_s", "sum"), mean_elapsed_s=("elapsed_s", "mean")).reset_index()
    return grouped.sort_values("status")


def write_trace_summary(trace_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    """Read a trace file and write a summary CSV."""
    trace = read_trace_jsonl(trace_path)
    summary = summarize_trace(trace)
    save_csv(summary, output_path)
    return summary


def stage_output_index(trace_df: pd.DataFrame) -> pd.DataFrame:
    """Expand trace output lists into a stage-to-artifact index."""
    rows: list[dict[str, object]] = []
    if trace_df.empty or "outputs" not in trace_df.columns:
        return pd.DataFrame(rows)
    for _, row in trace_df.iterrows():
        outputs = row.get("outputs", [])
        if not isinstance(outputs, list):
            outputs = []
        for output in outputs:
            rows.append({"stage": row.get("stage", ""), "status": row.get("status", ""), "output": output})
    return pd.DataFrame(rows)
