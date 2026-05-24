"""Generate Python code inventory for GeoAISNet."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import PROJECT_ROOT, add_common_args
from src.validation.code_inventory import build_code_inventory


def main() -> None:
    """CLI entry point."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.parse_args()
    inventory = build_code_inventory(PROJECT_ROOT)
    print(inventory.tail())
    print(f"Inventory files: {len(inventory)}")


if __name__ == "__main__":
    main()
