"""Generate manifests for output artifacts and their file sizes."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from src.utils.io import save_csv


ARTIFACT_SUFFIXES = {".csv", ".png", ".md", ".pt", ".jsonl", ".tex"}


def file_sha256(path: Path, block_size: int = 1 << 16) -> str:
    """Compute a SHA256 digest for one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_record(path: Path, root: Path, checksum: bool = False) -> dict[str, object]:
    """Return metadata for one output artifact."""
    stat = path.stat()
    rel = path.relative_to(root)
    record: dict[str, object] = {
        "path": str(rel),
        "suffix": path.suffix,
        "bytes": int(stat.st_size),
        "kilobytes": float(stat.st_size / 1024.0),
        "category": rel.parts[1] if len(rel.parts) > 1 else "outputs",
        "is_nonempty": stat.st_size > 0,
    }
    if checksum and stat.st_size < 5_000_000:
        record["sha256"] = file_sha256(path)
    return record


def collect_artifacts(project_root: str | Path, checksum: bool = False) -> pd.DataFrame:
    """Collect output artifact metadata."""
    root = Path(project_root)
    out_dir = root / "outputs"
    rows = []
    if out_dir.exists():
        for path in sorted(out_dir.rglob("*")):
            if path.is_file() and path.suffix in ARTIFACT_SUFFIXES:
                rows.append(artifact_record(path, root, checksum=checksum))
    return pd.DataFrame(rows)


def write_artifact_manifest(project_root: str | Path, output_path: str | Path | None = None, checksum: bool = False) -> pd.DataFrame:
    """Write artifact manifest CSV and return it."""
    root = Path(project_root)
    manifest = collect_artifacts(root, checksum=checksum)
    dest = Path(output_path) if output_path is not None else root / "outputs" / "tables" / "artifact_manifest.csv"
    save_csv(manifest, dest)
    return manifest


def artifact_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    """Summarize artifact counts and sizes by category."""
    if manifest.empty:
        return pd.DataFrame(columns=["category", "num_files", "total_kilobytes"])
    grouped = manifest.groupby("category").agg(num_files=("path", "count"), total_kilobytes=("kilobytes", "sum")).reset_index()
    return grouped.sort_values("category")
