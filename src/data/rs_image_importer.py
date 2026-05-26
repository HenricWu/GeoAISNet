"""Import labeled remote-sensing OBB data and partial AIS calibration rows.

The user-provided calibration table contains MMSI, lon/lat, and four image
calibration fields a/b/c/d, but no source image id or timestamp. This module
therefore creates a reproducible candidate-alignment dataset: real labeled
remote-sensing patches are cropped from YOLO-OBB labels, while calibration rows
are preserved exactly and paired in a deterministic order for visual inspection
or later manual matching.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.data.geo_projection import lonlat_to_local_xy
from src.utils.io import save_csv


CALIBRATION_ROWS = [
    (413521620, 110.1173965, 20.10544728, 29, 159, 3, 23),
    (413525630, 110.1258851, 20.09644550, 27, 100, 4, 17),
    (413234380, 110.1286400, 20.07161365, 25, 81, 5, 15),
    (413523210, 110.1296528, 20.06480183, 13, 111, 15, 6),
    (413380830, 110.1457408, 20.17724980, 78, 21, 5, 12),
    (412471850, 110.1882167, 20.06926333, 42, 11, 5, 4),
    (412421070, 110.1955773, 20.06783000, 40, 17, 4, 5),
    (413287860, 110.2262500, 20.05019000, 42, 16, 6, 6),
    (413523240, 110.2657116, 20.15082467, 15, 109, 14, 7),
    (413306490, 110.2706186, 20.10549366, 25, 125, 24, 24),
    (413290790, 110.2708400, 20.09381533, 115, 25, 10, 10),
    (413700040, 110.2728356, 20.07811016, 120, 20, 10, 10),
    (412523520, 110.2852717, 20.08220224, 20, 64, 2, 12),
    (413284830, 110.2829400, 20.07352000, 30, 60, 6, 6),
    (413284850, 110.2780322, 20.06909003, 12, 84, 6, 7),
    (413222290, 110.2895500, 20.07258306, 85, 13, 10, 8),
]


def calibration_dataframe() -> pd.DataFrame:
    """Return the partial AIS calibration table supplied by the user."""
    return pd.DataFrame(CALIBRATION_ROWS, columns=["MMSI", "Lon", "Lat", "a", "b", "c", "d"])


def parse_yolo_obb_line(line: str, width: int, height: int) -> dict[str, float | int]:
    """Parse one YOLO-OBB label line into pixel polygon and rotated-box features."""
    parts = [float(x) for x in line.strip().split()]
    if len(parts) != 9:
        raise ValueError(f"Expected 9 YOLO-OBB values, got {len(parts)}: {line!r}")
    cls = int(parts[0])
    pts = np.array(parts[1:], dtype=np.float32).reshape(4, 2)
    pts[:, 0] *= width
    pts[:, 1] *= height
    center = pts.mean(axis=0)
    edge1 = pts[1] - pts[0]
    edge2 = pts[2] - pts[1]
    box_w = float(np.linalg.norm(edge1))
    box_h = float(np.linalg.norm(edge2))
    theta = float((math.degrees(math.atan2(edge1[1], edge1[0])) + 360.0) % 180.0)
    return {
        "class_id": cls,
        "cx": float(center[0]),
        "cy": float(center[1]),
        "w": box_w,
        "h": box_h,
        "theta": theta,
        "x1": float(pts[0, 0]),
        "y1": float(pts[0, 1]),
        "x2": float(pts[1, 0]),
        "y2": float(pts[1, 1]),
        "x3": float(pts[2, 0]),
        "y3": float(pts[2, 1]),
        "x4": float(pts[3, 0]),
        "y4": float(pts[3, 1]),
    }


def _find_image_for_label(label_path: Path, images_root: Path) -> Path | None:
    """Find an image whose stem matches a YOLO label file."""
    split = label_path.parent.name
    for suffix in [".jpg", ".png", ".jpeg", ".tif", ".tiff", ".bmp"]:
        candidate = images_root / split / f"{label_path.stem}{suffix}"
        if candidate.exists():
            return candidate
    for suffix in [".jpg", ".png", ".jpeg", ".tif", ".tiff", ".bmp"]:
        matches = list(images_root.glob(f"**/{label_path.stem}{suffix}"))
        if matches:
            return matches[0]
    return None


def _crop_patch(image: Image.Image, cx: float, cy: float, box_w: float, box_h: float, output_size: int) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """Crop a square patch around an OBB center and return crop bounds."""
    side = max(box_w, box_h) * 2.4
    side = max(side, 96.0)
    half = side / 2.0
    left = max(0.0, cx - half)
    top = max(0.0, cy - half)
    right = min(float(image.width), cx + half)
    bottom = min(float(image.height), cy + half)
    patch = image.crop((left, top, right, bottom)).resize((output_size, output_size))
    return patch, (left, top, right, bottom)


def import_rs_image_calibration(
    rs_root: str | Path,
    project_root: str | Path,
    max_patches: int = 32,
    image_size: int = 128,
    objects_per_image: int = 1,
) -> dict[str, Path]:
    """Import a small real labeled patch set and partial calibration table."""
    rs_root = Path(rs_root)
    project_root = Path(project_root)
    yolo_root = rs_root / "dataset_yolo_obb"
    labels_root = yolo_root / "labels"
    images_root = yolo_root / "images"
    raw_root = project_root / "data" / "raw"
    patch_root = raw_root / "rs_image_patches" / "images"
    if patch_root.exists():
        shutil.rmtree(patch_root)
    patch_root.mkdir(parents=True, exist_ok=True)

    calibration = calibration_dataframe()
    lon0 = float(calibration["Lon"].mean())
    lat0 = float(calibration["Lat"].mean())
    local_xy = calibration.apply(lambda r: lonlat_to_local_xy(float(r["Lon"]), float(r["Lat"]), lon0, lat0), axis=1)
    calibration["local_x_m"] = [xy[0] for xy in local_xy]
    calibration["local_y_m"] = [xy[1] for xy in local_xy]
    calibration_path = raw_root / "calibration_partial.csv"
    save_csv(calibration, calibration_path, decimals=8)

    rows: list[dict[str, float | int | str]] = []
    label_paths = sorted(labels_root.glob("*/*.txt"))
    sample_id = 0
    for label_path in label_paths:
        if sample_id >= max_patches:
            break
        image_path = _find_image_for_label(label_path, images_root)
        if image_path is None:
            continue
        image = Image.open(image_path).convert("RGB")
        lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for obj_idx, line in enumerate(lines[: max(1, objects_per_image)]):
            if sample_id >= max_patches:
                break
            obb = parse_yolo_obb_line(line, image.width, image.height)
            patch, (left, top, right, bottom) = _crop_patch(image, float(obb["cx"]), float(obb["cy"]), float(obb["w"]), float(obb["h"]), image_size)
            patch_path = patch_root / f"rs_patch_{sample_id:04d}.png"
            patch.save(patch_path)
            scale_x = image_size / max(1e-6, right - left)
            scale_y = image_size / max(1e-6, bottom - top)
            patch_cx = (float(obb["cx"]) - left) * scale_x
            patch_cy = (float(obb["cy"]) - top) * scale_y
            patch_w = float(obb["w"]) * scale_x
            patch_h = float(obb["h"]) * scale_y
            cal = calibration.iloc[sample_id % len(calibration)]
            raw_x = patch_cx
            raw_y = patch_cy
            reference_x = float(np.clip(cal["a"], 0, image_size - 1))
            reference_y = float(np.clip(cal["b"], 0, image_size - 1))
            rows.append(
                {
                    "sample_id": sample_id,
                    "source_image": str(image_path),
                    "source_label": str(label_path),
                    "object_index": obj_idx,
                    "class_id": int(obb["class_id"]),
                    "image_path": patch_path.relative_to(project_root).as_posix(),
                    "MMSI": int(cal["MMSI"]),
                    "Lon": float(cal["Lon"]),
                    "Lat": float(cal["Lat"]),
                    "calib_a": float(cal["a"]),
                    "calib_b": float(cal["b"]),
                    "calib_c": float(cal["c"]),
                    "calib_d": float(cal["d"]),
                    "cx": patch_cx,
                    "cy": patch_cy,
                    "w": patch_w,
                    "h": patch_h,
                    "theta": float(obb["theta"]),
                    "raw_image_x": raw_x,
                    "raw_image_y": raw_y,
                    "candidate_reference_x": reference_x,
                    "candidate_reference_y": reference_y,
                    "candidate_dx": reference_x - raw_x,
                    "candidate_dy": reference_y - raw_y,
                    "split": "test" if sample_id % 5 == 0 else "train",
                    "note": "candidate_pair_no_image_id_timestamp",
                }
            )
            sample_id += 1

    manifest = pd.DataFrame(rows)
    manifest_path = raw_root / "rs_image_calibration_manifest.csv"
    save_csv(manifest, manifest_path)
    preview_path = project_root / "outputs" / "figures" / "rs_image_calibration_preview.png"
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    make_calibration_preview(manifest, preview_path, image_size=image_size)
    return {"calibration": calibration_path, "manifest": manifest_path, "preview": preview_path}


def make_calibration_preview(manifest: pd.DataFrame, output_path: str | Path, image_size: int = 128, max_items: int = 8) -> None:
    """Create a simple preview grid with OBB centers and calibration references."""
    if manifest.empty:
        return
    output_path = Path(output_path)
    rows = []
    for _, row in manifest.head(max_items).iterrows():
        img = cv2.imread(str(output_path.parents[2] / row["image_path"]))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        cv2.circle(img, (int(row["cx"]), int(row["cy"])), 4, (255, 30, 30), -1)
        cv2.circle(img, (int(row["candidate_reference_x"]), int(row["candidate_reference_y"])), 4, (30, 255, 30), -1)
        cv2.line(img, (int(row["cx"]), int(row["cy"])), (int(row["candidate_reference_x"]), int(row["candidate_reference_y"])), (255, 255, 0), 2)
        rows.append(img)
    if not rows:
        return
    while len(rows) < max_items:
        rows.append(np.zeros_like(rows[0]))
    top = np.concatenate(rows[: max_items // 2], axis=1)
    bottom = np.concatenate(rows[max_items // 2 : max_items], axis=1)
    grid = np.concatenate([top, bottom], axis=0)
    cv2.imwrite(str(output_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
