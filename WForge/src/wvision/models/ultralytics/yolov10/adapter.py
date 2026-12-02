"""Bundled YOLOv10 detection recipe and adapter factory."""

from pathlib import Path

from wvision.adapters.base import DetectionAdapter, ModelSpec
from wvision.adapters.ultralytics.detector import Recipe, UltralyticsDetector

RECIPE = Recipe("yolov10n", "v10/yolov10n.yaml")


def create_adapter(spec: ModelSpec, python: str | Path | None) -> DetectionAdapter:
    return UltralyticsDetector(spec, python, RECIPE)
