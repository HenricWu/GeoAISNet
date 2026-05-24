"""Approximate geospatial projection helpers for the synthetic demo.

The demo uses an equirectangular projection centered near a synthetic harbor.
For real data, these functions can be replaced by pyproj-based UTM or local
map projections without changing the rest of the pipeline.
"""

from __future__ import annotations

import math
from typing import Tuple

EARTH_RADIUS_M = 6_371_000.0


def lonlat_to_local_xy(lon: float, lat: float, lon0: float, lat0: float) -> tuple[float, float]:
    """Convert longitude and latitude to local x/y meters."""
    lat0_rad = math.radians(lat0)
    x = math.radians(lon - lon0) * EARTH_RADIUS_M * math.cos(lat0_rad)
    y = math.radians(lat - lat0) * EARTH_RADIUS_M
    return x, y


def local_xy_to_lonlat(x: float, y: float, lon0: float, lat0: float) -> tuple[float, float]:
    """Convert local x/y meters back to longitude and latitude."""
    lat0_rad = math.radians(lat0)
    lon = lon0 + math.degrees(x / (EARTH_RADIUS_M * math.cos(lat0_rad)))
    lat = lat0 + math.degrees(y / EARTH_RADIUS_M)
    return lon, lat


def pixel_to_world(px: float, py: float, origin_x: float, origin_y: float, resolution: float) -> tuple[float, float]:
    """Convert image pixel coordinates to local world coordinates."""
    return origin_x + px * resolution, origin_y + py * resolution


def world_to_pixel(x: float, y: float, origin_x: float, origin_y: float, resolution: float) -> tuple[float, float]:
    """Convert local world coordinates to image pixel coordinates."""
    return (x - origin_x) / resolution, (y - origin_y) / resolution
