"""Timing helper context manager."""

from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class Timer:
    """Simple elapsed-time tracker."""

    start: float = 0.0
    elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.elapsed = time.perf_counter() - self.start
