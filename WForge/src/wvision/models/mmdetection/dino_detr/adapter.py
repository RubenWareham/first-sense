"""DINO-DETR adapter and fixed worker entry point."""

from pathlib import Path
from typing import Any

from wvision.adapters.base import DetectionAdapter, ModelSpec
from wvision.adapters.openmmlab.recipe_adapter import RecipeDetector, RecipeSettings


class DinoDETR(RecipeDetector):
    def resolve(self, values: dict[str, Any]) -> RecipeSettings:
        config = super().resolve(values)
        if config.imgsz < 256:
            raise ValueError("DINO-DETR imgsz must be at least 256 for its 900 matching queries")
        return config


def create_adapter(spec: ModelSpec, python: str | Path | None) -> DetectionAdapter:
    return DinoDETR(spec, python, Path(__file__).with_name("operations.py"))
