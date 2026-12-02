"""YOLO-NAS settings and isolated worker transport."""

from pathlib import Path
from typing import Any

from wvision.adapters.base import (
    DetectionAdapter,
    DetectionContext,
    DetectionSettings,
    Initialization,
    ModelSpec,
    TrainingWorkflow,
)
from wvision.adapters.openmmlab.backend import interpreter
from wvision.adapters.shared.coco_worker import CocoWorkerAdapter
from wvision.adapters.shared.process import invoke_worker
from wvision.adapters.ultralytics.config import TrainConfig
from wvision.datasets.detection import Dataset


class YoloNas(CocoWorkerAdapter):
    evaluator = "SuperGradients 3.7.1 detection AP"
    max_detections = 300

    def __init__(self, spec: ModelSpec, python: str | Path | None) -> None:
        self.spec = spec
        self.python = interpreter(
            python,
            env="WVISION_SUPER_GRADIENTS_PYTHON",
            backend="SuperGradients",
            guide="DETECTORS.md",
        )

    def resolve(self, values: dict[str, Any]) -> TrainConfig:
        config = TrainConfig.resolve({"imgsz": 640, "batch": 2, **values})
        if config.precision != "fp32" or config.devices or config.checkpoint_interval != 1:
            raise ValueError("YOLO-NAS supports single-device FP32 without recovery options")
        if set(config.backend_options) - {"lr0"}:
            raise ValueError("YOLO-NAS only accepts the backend option lr0")
        return config

    def training_workflow(self, learning: str) -> TrainingWorkflow:
        return TrainingWorkflow({"metric": "mAP@0.50:0.95", "direction": "maximize"})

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
            raise ValueError("YOLO-NAS supports random initialization without optimizer resume")

    def initialization(
        self, inputs: Initialization, dataset: Dataset, settings: DetectionSettings
    ) -> dict[str, Any]:
        if len(dataset.splits["train_labeled"]) < settings.batch:
            raise ValueError("YOLO-NAS needs at least one full labeled training batch")
        return {"kind": "random"}

    def _invoke(self, directory: Path, request: dict[str, Any]) -> dict[str, Any]:
        return invoke_worker(
            self.python, Path(__file__).with_name("operations.py"), directory, request, "YOLO-NAS"
        )

    def export(self, context: DetectionContext, directory: Path, format: str) -> Path:
        self.spec.require_export(format)
        raise ValueError("YOLO-NAS export is not supported")


def create_adapter(spec: ModelSpec, python: str | Path | None) -> DetectionAdapter:
    return YoloNas(spec, python)
