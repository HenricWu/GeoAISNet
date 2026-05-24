"""Image loading and normalization helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_image_array(path: str | Path, image_size: int) -> np.ndarray:
    """Load an RGB image as a float CHW array in [0, 1]."""
    image = Image.open(path).convert("RGB").resize((image_size, image_size))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize an image array with ImageNet-like statistics."""
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    return (image - mean) / std
