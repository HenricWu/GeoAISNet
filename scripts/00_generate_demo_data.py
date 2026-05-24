"""Generate synthetic demo data for GeoAISNet."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.synthetic_dataset import generate_synthetic_dataset
from src.utils.config import add_common_args, ensure_output_dirs, load_config_from_args


def main() -> None:
    """CLI entry point."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = load_config_from_args(args)
    ensure_output_dirs(cfg)
    paths = generate_synthetic_dataset(
        cfg["paths"]["data_demo"],
        num_samples=int(cfg["num_samples"]),
        image_size=int(cfg["image_size"]),
        seed=int(cfg["seed"]),
    )
    print(f"Generated synthetic dataset: {paths}")


if __name__ == "__main__":
    main()
