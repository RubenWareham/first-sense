"""EfficientDet adapter and fixed worker entry point."""

from pathlib import Path
from typing import Any

from wvision.adapters.base import DetectionAdapter, ModelSpec
from wvision.adapters.openmmlab.recipe_adapter import RecipeDetector, RecipeSettings


class EfficientDet(RecipeDetector):
    def resolve(self, values: dict[str, Any]) -> RecipeSettings:
        config = super().resolve(values)
        if config.imgsz % 128 or config.batch < 2:
            raise ValueError("EfficientDet requires imgsz divisible by 128 and batch >= 2")
        return config


def create_adapter(spec: ModelSpec, python: str | Path | None) -> DetectionAdapter:
    return EfficientDet(spec, python, Path(__file__).with_name("operations.py"))
