"""Synthetic AIS and remote-sensing dataset generation for GeoAISNet."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.data.geo_projection import local_xy_to_lonlat
from src.utils.io import write_json
from src.utils.seed import seed_everything

ENVIRONMENTS = ("calm_sea", "bad_weather", "night", "dense_traffic")


def _rotated_rect_points(cx: float, cy: float, w: float, h: float, theta_deg: float) -> np.ndarray:
    """Return four vertices of a rotated rectangle."""
    theta = math.radians(theta_deg)
    corners = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], dtype=np.float32)
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float32)
    return corners @ rot.T + np.array([cx, cy], dtype=np.float32)


def _draw_ship(image: np.ndarray, cx: float, cy: float, w: float, h: float, theta: float, color: tuple[int, int, int]) -> None:
    """Draw a simple rotated ship hull and heading mark."""
    pts = _rotated_rect_points(cx, cy, w, h, theta).astype(np.int32)
    cv2.fillConvexPoly(image, pts, color)
    nose = _rotated_rect_points(cx + 0.18 * w * math.cos(math.radians(theta)), cy + 0.18 * w * math.sin(math.radians(theta)), w * 0.35, h * 0.8, theta)
    cv2.polylines(image, [nose.astype(np.int32)], True, (245, 245, 235), 1)


def _render_patch(
    rng: np.random.Generator,
    image_size: int,
    env: str,
    cx: float,
    cy: float,
    w: float,
    h: float,
    theta: float,
) -> np.ndarray:
    """Render one synthetic remote-sensing patch."""
    sea_base = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    sea_base[:, :, 0] = rng.normal(58, 4, (image_size, image_size)).clip(0, 255)
    sea_base[:, :, 1] = rng.normal(93, 6, (image_size, image_size)).clip(0, 255)
    sea_base[:, :, 2] = rng.normal(118, 8, (image_size, image_size)).clip(0, 255)
    for _ in range(6):
        x1 = int(rng.integers(0, image_size))
        y1 = int(rng.integers(0, image_size))
        x2 = int(np.clip(x1 + rng.normal(25, 8), 0, image_size - 1))
        y2 = int(np.clip(y1 + rng.normal(5, 3), 0, image_size - 1))
        cv2.line(sea_base, (x1, y1), (x2, y2), (75, 115, 135), 1)
    _draw_ship(sea_base, cx, cy, w, h, theta, (220, 222, 210))
    if env == "dense_traffic":
        for _ in range(3):
            ox = float(rng.normal(0, 18))
            oy = float(rng.normal(0, 18))
            _draw_ship(
                sea_base,
                float(np.clip(cx + ox, 12, image_size - 12)),
                float(np.clip(cy + oy, 12, image_size - 12)),
                float(max(8, w * rng.uniform(0.55, 0.9))),
                float(max(4, h * rng.uniform(0.55, 0.9))),
                float(theta + rng.normal(0, 20)),
                (190, 195, 188),
            )
    if env == "bad_weather":
        noise = rng.normal(0, 22, sea_base.shape)
        sea_base = np.clip(sea_base.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        sea_base = cv2.GaussianBlur(sea_base, (5, 5), 1.2)
    if env == "night":
        sea_base = np.clip(sea_base.astype(np.float32) * 0.42 + 18, 0, 255).astype(np.uint8)
        cv2.circle(sea_base, (int(cx), int(cy)), 3, (230, 230, 180), -1)
    return sea_base


def generate_synthetic_dataset(
    output_dir: str | Path,
    num_samples: int = 800,
    image_size: int = 128,
    seed: int = 2026,
) -> dict[str, Path]:
    """Generate the complete synthetic demo dataset on disk.

    The generated relation between AIS, image geometry, environment, and target
    correction is nonlinear but learnable. It includes weather degradation,
    temporal offsets, spatial noise, and a small outlier subset.
    """
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    output_dir = Path(output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    ais_rows: list[dict[str, Any]] = []
    det_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    lon0, lat0 = 121.50, 31.20
    start_time = 1_700_000_000
    vessel_ids = [412_000_000 + i for i in range(24)]
    env_counts = {env: 0 for env in ENVIRONMENTS}

    for i in range(num_samples):
        env = str(ENVIRONMENTS[i % len(ENVIRONMENTS)])
        env_counts[env] += 1
        mmsi = int(vessel_ids[i % len(vessel_ids)])
        timestamp = int(start_time + i * 35 + rng.integers(-8, 9))
        speed = float(np.clip(rng.normal(10.0, 2.8), 1.0, 22.0))
        course = float((rng.uniform(0, 360) + 0.04 * i) % 360)
        heading = float((course + rng.normal(0, 7)) % 360)
        corrected_x = float(rng.uniform(22, image_size - 22))
        corrected_y = float(rng.uniform(22, image_size - 22))

        env_bias = {
            "calm_sea": (0.8, -0.5),
            "bad_weather": (2.8, -2.2),
            "night": (-2.0, 2.0),
            "dense_traffic": (3.5, 2.5),
        }[env]
        nonlinear_dx = 4.0 * math.sin(math.radians(course)) + 0.18 * speed + 0.015 * (corrected_x - image_size / 2)
        nonlinear_dy = 3.5 * math.cos(math.radians(course)) - 0.10 * speed + 0.014 * (corrected_y - image_size / 2)
        true_dx = float(nonlinear_dx + env_bias[0] + rng.normal(0, 0.9))
        true_dy = float(nonlinear_dy + env_bias[1] + rng.normal(0, 0.9))
        raw_x = float(np.clip(corrected_x - true_dx, 8, image_size - 8))
        raw_y = float(np.clip(corrected_y - true_dy, 8, image_size - 8))
        w = float(np.clip(rng.normal(22, 5), 12, 36))
        h = float(np.clip(rng.normal(8, 2), 4, 14))
        theta = float((heading + rng.normal(0, 5)) % 180)

        dt = float(rng.normal(0, 12))
        ais_x = float(corrected_x + 0.08 * speed * dt * math.sin(math.radians(course)) / 10 + rng.normal(0, 2.0))
        ais_y = float(corrected_y + 0.08 * speed * dt * math.cos(math.radians(course)) / 10 + rng.normal(0, 2.0))
        if rng.random() < 0.04:
            ais_x += float(rng.normal(35, 10))
            ais_y += float(rng.normal(-35, 10))
            speed += float(rng.normal(18, 5))
        lon, lat = local_xy_to_lonlat(ais_x, ais_y, lon0, lat0)
        image = _render_patch(rng, image_size, env, raw_x, raw_y, w, h, theta)
        image_path = images_dir / f"sample_{i:05d}.png"
        cv2.imwrite(str(image_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

        confidence = float(np.clip(rng.normal(0.88, 0.08), 0.35, 0.99))
        det_rows.append(
            {
                "sample_id": i,
                "image_path": image_path.relative_to(output_dir.parent.parent).as_posix(),
                "timestamp": timestamp,
                "cx": raw_x + rng.normal(0, 0.8),
                "cy": raw_y + rng.normal(0, 0.8),
                "w": w,
                "h": h,
                "theta": theta,
                "raw_image_x": raw_x,
                "raw_image_y": raw_y,
                "confidence": confidence,
                "environment": env,
            }
        )
        ais_rows.append(
            {
                "sample_id": i,
                "mmsi": mmsi,
                "timestamp": timestamp + dt,
                "lon": lon,
                "lat": lat,
                "ais_x": ais_x,
                "ais_y": ais_y,
                "speed": speed,
                "course": course,
                "heading": heading,
                "environment": env,
            }
        )
        label_rows.append(
            {
                "sample_id": i,
                "true_dx": true_dx,
                "true_dy": true_dy,
                "corrected_x": corrected_x,
                "corrected_y": corrected_y,
                "environment": env,
            }
        )

    ais_df = pd.DataFrame(ais_rows)
    det_df = pd.DataFrame(det_rows)
    label_df = pd.DataFrame(label_rows)
    ais_path = output_dir / "ais.csv"
    det_path = output_dir / "detections.csv"
    label_path = output_dir / "labels.csv"
    ais_df.to_csv(ais_path, index=False)
    det_df.to_csv(det_path, index=False)
    label_df.to_csv(label_path, index=False)
    meta = {
        "num_samples": num_samples,
        "image_size": image_size,
        "seed": seed,
        "environments": env_counts,
        "projection": {"lon0": lon0, "lat0": lat0, "type": "equirectangular"},
        "description": "Synthetic AIS-remote sensing geolocation correction dataset.",
    }
    write_json(output_dir / "meta.json", meta)
    return {"ais": ais_path, "detections": det_path, "labels": label_path, "meta": output_dir / "meta.json"}
