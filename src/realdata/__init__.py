"""Adapters and validators for real AIS and remote-sensing data."""

from src.realdata.schema import AISSchema, CalibrationSchema, DetectionSchema, LabelSchema

__all__ = ["AISSchema", "DetectionSchema", "LabelSchema", "CalibrationSchema"]
