"""DINOv2 patch-size constraints and DETR worker entry point."""

from pathlib import Path
from typing import Any

from wvision.adapters.base import (
    DetectionAdapter,
    DetectionContext,
    DetectionSettings,
    Initialization,
    ModelSpec,
)
from wvision.adapters.transformers.config import DetrTrainingConfig
from wvision.adapters.transformers.detector import DetrAdapter
from wvision.datasets.detection import Dataset


class DinoV2DETR(DetrAdapter):
    def resolve(self, values: dict[str, Any]) -> DetrTrainingConfig:
        config = super().resolve(
            {"imgsz": 224, "initialization": "random", "freeze_backbone": False, **values}
        )
        if config.imgsz % 14:
            raise ValueError("DINOv2 DETR imgsz must also be divisible by its patch size 14")
        if config.initialization != "random" or config.freeze_backbone or config.devices:
            raise ValueError("DINOv2 DETR requires single-device random initialization")
        return config

    def validate_training(self, settings: DetectionSettings, inputs: Initialization) -> None:
        if any(
            value is not None
            for value in (
                inputs.checkpoint,
                inputs.pretraining_run,
                inputs.backbone_weights,
                inputs.detector_run,
                inputs.resume_run,
            )
        ):
            raise ValueError("DINOv2 DETR supports random initialization without optimizer resume")

    def initialization(
        self, inputs: Initialization, dataset: Dataset, settings: DetectionSettings
    ) -> dict[str, Any]:
        return {"backbone": None}

    def export(self, context: DetectionContext, directory: Path, format: str) -> Path:
        self.spec.require_export(format)
        raise ValueError("DINOv2 DETR export is not supported")


def create_adapter(spec: ModelSpec, python: str | Path | None) -> DetectionAdapter:
    return DinoV2DETR(spec, python, Path(__file__).with_name("operations.py"))
