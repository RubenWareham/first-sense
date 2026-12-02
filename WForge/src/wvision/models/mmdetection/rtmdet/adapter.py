"""RTMDet adapter and fixed worker entry point."""

from pathlib import Path

from wvision.adapters.base import DetectionAdapter, ModelSpec
from wvision.adapters.openmmlab.recipe_adapter import RecipeDetector


def create_adapter(spec: ModelSpec, python: str | Path | None) -> DetectionAdapter:
    return RecipeDetector(spec, python, Path(__file__).with_name("operations.py"))
