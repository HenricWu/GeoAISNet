"""Import partial AIS calibration rows and labeled RS_Image YOLO-OBB patches."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.rs_image_importer import import_rs_image_calibration
from src.utils.config import PROJECT_ROOT


def load_real_config(path: str | Path | None) -> dict:
    """Load real-data import config."""
    config_path = Path(path) if path else PROJECT_ROOT / "configs" / "real_rs_image.yaml"
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/real_rs_image.yaml")
    parser.add_argument("--rs-root", default=None, help="Path to RS_Image root.")
    parser.add_argument("--max-patches", type=int, default=None)
    parser.add_argument("--objects-per-image", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    args = parser.parse_args()
    cfg = load_real_config(args.config)
    rs_root = args.rs_root or cfg.get("rs_root", "data/raw/RS_Image")
    max_patches = int(args.max_patches or cfg.get("max_patches", 32))
    objects_per_image = int(args.objects_per_image or cfg.get("objects_per_image", 1))
    image_size = int(args.image_size or cfg.get("image_size", 128))
    outputs = import_rs_image_calibration(
        rs_root,
        PROJECT_ROOT,
        max_patches=max_patches,
        image_size=image_size,
        objects_per_image=objects_per_image,
    )
    print("Imported RS_Image calibration assets:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
