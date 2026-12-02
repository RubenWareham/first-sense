"""Shared COCO transport and evaluation for Transformers DETR adapters."""

import os
from pathlib import Path
from typing import Any

from wvision.adapters.base import (
    DetectionContext,
    DetectionSettings,
    ModelSpec,
    TrainingOutput,
    TrainingWorkflow,
)
from wvision.adapters.shared.process import invoke_worker
from wvision.adapters.transformers.config import DetrTrainingConfig
from wvision.datasets.detection import Dataset


class DetrAdapter:
    checkpoint_suffix = ".safetensors"
    external_checkpoint = False
    needs_model_config = True
    evaluator = "transformers DETR postprocessing + pycocotools COCO AP"
    max_detections = 100

    def __init__(self, spec: ModelSpec, python: str | Path | None, worker: Path) -> None:
        reference = python or os.environ.get("WVISION_TRANSFORMERS_PYTHON")
        if not reference:
            raise ValueError(
                "DETR requires its isolated environment; pass backend_python or set "
                "WVISION_TRANSFORMERS_PYTHON; see docs/DINOV3.md"
            )
        self.python = Path(reference).resolve(strict=True)
        if not self.python.is_file():
            raise ValueError("backend_python must reference a Python executable")
        self.spec = spec
        self.worker = worker

    def resolve(self, values: dict[str, Any]) -> DetrTrainingConfig:
        return DetrTrainingConfig.resolve(values)

    def training_workflow(self, learning: str) -> TrainingWorkflow:
        return TrainingWorkflow({"metric": "eval_loss", "direction": "minimize"})

    def check_dependency(self) -> None:
        # Exact package and Python checks execute in the isolated worker.
        pass

    def invoke(self, directory: Path, request: dict[str, Any]) -> dict[str, Any]:
        return invoke_worker(
            self.python,
            self.worker,
            directory,
            request,
            self.spec.model_id,
        )

    def train(
        self,
        dataset: Dataset,
        settings: DetectionSettings,
        initialization: dict[str, Any],
        directory: Path,
    ) -> TrainingOutput:
        result = self.invoke(
            directory,
            {
                "operation": "train",
                "config": settings.to_dict(),
                **initialization,
                "data": dataset.write_coco(directory, ("train_labeled", "val")),
                "classes": [dataset.classes[key] for key in sorted(dataset.classes)],
            },
        )
        return TrainingOutput(
            Path(result["best"]),
            Path(result["last"]),
            result["metrics"],
            Path(result["model_config"]),
        )

    def evaluate(
        self, dataset: Dataset, split: str, context: DetectionContext, directory: Path
    ) -> dict[str, float]:
        return dict(
            self.invoke(
                directory,
                {
                    "operation": split,
                    "device": context.device,
                    "checkpoint": str(context.checkpoint),
                    "model_config": str(context.model_config),
                    "imgsz": context.imgsz,
                    "classes": [dataset.classes[key] for key in sorted(dataset.classes)],
                    "data": dataset.write_coco(directory, (split,))[split],
                },
            )["metrics"]
        )

    def predict(self, samples: list[Path], context: DetectionContext, directory: Path) -> int:
        return int(
            self.invoke(
                directory,
                {
                    "operation": "predict",
                    "device": context.device,
                    "checkpoint": str(context.checkpoint),
                    "model_config": str(context.model_config),
                    "imgsz": context.imgsz,
                    "source": [str(path) for path in samples],
                    "score_threshold": context.score_threshold,
                    "max_detections": context.max_detections,
                },
            )["sample_count"]
        )
