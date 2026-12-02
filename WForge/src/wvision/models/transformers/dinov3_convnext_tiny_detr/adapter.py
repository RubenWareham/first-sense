"""DINOv3 ConvNeXt Tiny backbone initialization and DETR integration."""

from pathlib import Path
from typing import Any

from wvision.adapters.base import (
    DetectionAdapter,
    DetectionContext,
    DetectionSettings,
    Initialization,
    ModelSpec,
)
from wvision.adapters.transformers.detector import DetrAdapter
from wvision.datasets.detection import Dataset
from wvision.models.transformers.dinov3_convnext_tiny_detr.config import (
    DinoDETRConfig,
    local_backbone,
)


class DinoDETRAdapter(DetrAdapter):
    def __init__(self, spec: ModelSpec, python: str | Path | None) -> None:
        super().__init__(spec, python, Path(__file__).with_name("operations.py"))

    def validate_training(self, settings: DetectionSettings, inputs: Initialization) -> None:
        assert isinstance(settings, DinoDETRConfig)
        if inputs.resume_run:
            return
        if inputs.detector_run is not None:
            raise ValueError("DINOv3/DETR does not support detector_run initialization")
        if inputs.checkpoint is not None or inputs.pretraining_run is not None:
            raise ValueError(
                "DINOv3 initialization uses backbone_weights, not checkpoint/pretraining_run"
            )
        if settings.initialization == "local_backbone" and inputs.backbone_weights is None:
            raise ValueError(
                "Provide backbone_weights for local_backbone initialization; "
                "random initialization must be explicitly configured"
            )
        if settings.initialization == "random" and inputs.backbone_weights is not None:
            raise ValueError("random initialization cannot also receive backbone_weights")
        if inputs.backbone_weights is not None:
            self.spec.require_initialization(
                "dinov3/convnext-tiny", "backbone_weights", settings.learning
            )

    def initialization(
        self, inputs: Initialization, dataset: Dataset, settings: DetectionSettings
    ) -> dict[str, Any]:
        return {
            "backbone": local_backbone(inputs.backbone_weights) if inputs.backbone_weights else None
        }

    def export(self, context: DetectionContext, directory: Path, format: str) -> Path:
        self.spec.require_export(format)
        if context.verification_images:
            raise ValueError(
                "DINOv3 export verifies tensor inputs; verification_images is for MMDetection"
            )
        result = self.invoke(
            directory,
            {
                "operation": "export",
                "device": "cpu",
                "checkpoint": str(context.checkpoint),
                "model_config": str(context.model_config),
                "imgsz": context.imgsz,
            },
        )
        return Path(result["model"])


def create_adapter(spec: ModelSpec, python: str | Path | None) -> DetectionAdapter:
    return DinoDETRAdapter(spec, python)
