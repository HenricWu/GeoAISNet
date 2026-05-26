"""Build image manifests for real remote-sensing patches."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

from src.utils.io import save_csv


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def scan_image_files(image_dir: str | Path) -> list[Path]:
    """Return sorted image files below a directory."""
    root = Path(image_dir)
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file())


def image_record(path: Path, root: Path) -> dict[str, object]:
    """Read image metadata for one file."""
    with Image.open(path) as img:
        width, height = img.size
        mode = img.mode
    image_id = path.stem
    return {
        "image_id": image_id,
        "file_name": path.name,
        "image_path": path.relative_to(root.parent if root.name == "images" else root).as_posix(),
        "width": int(width),
        "height": int(height),
        "mode": mode,
        "suffix": path.suffix.lower(),
    }


def build_image_manifest(image_dir: str | Path, output_path: str | Path | None = None) -> pd.DataFrame:
    """Scan image patches and optionally write a manifest CSV."""
    root = Path(image_dir)
    rows = [image_record(path, root) for path in scan_image_files(root)]
    manifest = pd.DataFrame(rows)
    if output_path is not None:
        save_csv(manifest, output_path)
    return manifest


def build_manifest_from_raw_dir(raw_dir: str | Path, out_dir: str | Path) -> pd.DataFrame:
    """Build data/processed/image_manifest.csv from a raw data directory."""
    raw = Path(raw_dir)
    candidates = [raw / "images", raw / "rs_image_patches" / "images", raw]
    image_root = next((path for path in candidates if path.exists()), raw / "images")
    out_path = Path(out_dir) / "image_manifest.csv"
    return build_image_manifest(image_root, out_path)
