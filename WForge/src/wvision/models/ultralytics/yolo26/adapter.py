"""Bundled YOLO26 detection recipe and adapter factory."""

from pathlib import Path

from wvision.adapters.base import DetectionAdapter, ModelSpec
from wvision.adapters.ultralytics.backend import MODERN_VERSION
from wvision.adapters.ultralytics.detector import Recipe, UltralyticsDetector

RECIPE = Recipe("yolo26n", "26/yolo26.yaml", MODERN_VERSION)


def create_adapter(spec: ModelSpec, python: str | Path | None) -> DetectionAdapter:
    return UltralyticsDetector(spec, python, RECIPE)
