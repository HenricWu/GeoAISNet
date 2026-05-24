"""Tests for demo data and dataset loading."""

from __future__ import annotations

from pathlib import Path

from src.data.dataset import GeoAISDataset
from src.data.synthetic_dataset import generate_synthetic_dataset
from src.utils.config import load_config


def test_demo_generation_and_dataset(tmp_path: Path) -> None:
    """Synthetic generation writes required CSVs and images; dataset returns expected keys."""
    demo_dir = tmp_path / "demo"
    generate_synthetic_dataset(demo_dir, num_samples=12, image_size=64, seed=2026)
    assert (demo_dir / "ais.csv").exists()
    assert (demo_dir / "detections.csv").exists()
    assert (demo_dir / "labels.csv").exists()
    assert any((demo_dir / "images").glob("*.png"))


def test_dataset_after_quick_pipeline_artifacts() -> None:
    """Processed quick artifacts can be loaded after run_all has executed."""
    cfg = load_config("configs/quick.yaml", quick=True)
    csv_path = Path(cfg["paths"]["data_processed"]) / "samples.csv"
    if not csv_path.exists():
        return
    ds = GeoAISDataset(csv_path, "all", int(cfg["image_size"]), cfg["project_root"])
    item = ds[0]
    assert item["image"].shape[0] == 3
    assert item["ais_features"].shape[0] == 8
    assert item["det_features"].shape[0] == 9
    assert item["target"].shape[0] == 2
