"""Settings and request transport for supervised MMDetection recipe workers."""

import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from wvision.adapters.base import (
    DetectionContext,
    DetectionSettings,
    Initialization,
    ModelSpec,
    TrainingWorkflow,
)
from wvision.adapters.openmmlab.detector import MMDetectionAdapter
from wvision.adapters.shared.devices import canonical_device
from wvision.adapters.shared.process import invoke_worker
from wvision.core.config import reject_unknown
from wvision.datasets.detection import Dataset


@dataclass(frozen=True)
class RecipeSettings:
    schema_version: int = 1
    learning: str = "supervised"
    max_iters: int = 1000
    imgsz: int = 640
    batch: int = 2
    seed: int = 0
    device: str = "cpu"
    precision: str = "fp32"
    checkpoint_interval: int = 100
    backend_options: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RecipeDetector(MMDetectionAdapter):
    def __init__(self, spec: ModelSpec, python: str | Path | None, worker: Path) -> None:
        super().__init__(spec, python)
        self.worker = worker

    def resolve(self, values: dict[str, Any]) -> RecipeSettings:
        reject_unknown(
            values, set(RecipeSettings.__dataclass_fields__), f"{self.spec.model_id} settings"
        )
        settings = RecipeSettings(**values)
        if type(settings.schema_version) is not int or settings.schema_version != 1:
            raise ValueError(f"{self.spec.model_id} requires training schema_version=1")
        if settings.learning != "supervised" or settings.precision != "fp32":
            raise ValueError(f"{self.spec.model_id} supports supervised FP32 training")
        if type(settings.imgsz) is not int or settings.imgsz < 64 or settings.imgsz % 32:
            raise ValueError(f"{self.spec.model_id} imgsz must be at least 64 and a multiple of 32")
        for name, minimum in (
            ("max_iters", 1),
            ("batch", 1),
            ("seed", 0),
            ("checkpoint_interval", 1),
        ):
            value = getattr(settings, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{self.spec.model_id} {name} must be an integer >= {minimum}")
        if not isinstance(settings.backend_options, dict):
            raise ValueError(f"{self.spec.model_id} backend_options must be a mapping")
        reject_unknown(settings.backend_options, {"lr"}, f"{self.spec.model_id} backend_options")
        if "lr" in settings.backend_options:
            lr = settings.backend_options["lr"]
            if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
                raise ValueError(
                    f"{self.spec.model_id} backend_options.lr must be positive and finite"
                )
        return replace(settings, device=canonical_device(settings.device))

    def training_workflow(self, learning: str) -> TrainingWorkflow:
        return TrainingWorkflow({"metric": "coco/bbox_mAP", "direction": "maximize"})

    def validate_training(self, settings: DetectionSettings, inputs: Initialization) -> None:
        if any(
            source is not None
            for source in (
                inputs.checkpoint,
                inputs.pretraining_run,
                inputs.backbone_weights,
                inputs.detector_run,
                inputs.resume_run,
            )
        ):
            raise ValueError(
                f"{self.spec.model_id} supports random initialization without optimizer resume"
            )

    def initialization(
        self, inputs: Initialization, dataset: Dataset, settings: DetectionSettings
    ) -> dict[str, Any]:
        return {"kind": "random"}

    def _invoke(self, directory: Path, request: dict[str, Any]) -> dict[str, Any]:
        return invoke_worker(
            self.python,
            self.worker,
            directory,
            {**request, "model_id": self.spec.model_id},
            self.spec.model_id,
        )

    def export(self, context: DetectionContext, directory: Path, format: str) -> Path:
        self.spec.require_export(format)
        raise ValueError(f"{self.spec.model_id} export is not supported")
