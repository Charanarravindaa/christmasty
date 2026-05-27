"""Lightweight types shared across modules (no heavy deps)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class DetectionResult:
    ai_probability: float
    score: float
    label: str
    extras: dict | None = None


@runtime_checkable
class Detector(Protocol):
    name: str

    def score(self, text: str) -> DetectionResult: ...
