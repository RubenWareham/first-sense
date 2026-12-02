"""Supervised, single-device detection from a bundled Ultralytics recipe."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wvision.adapters.base import (
    DetectionContext,
    DetectionSettings,
    Initialization,
    ModelSpec,
    TrainingOutput,
    TrainingWorkflow,
)
from wvision.adapters.ultralytics import operations
from wvision.adapters.ultralytics.backend import BACKEND_VERSION, check_dependency
from wvision.adapters.ultralytics.config import TrainConfig
from wvision.datasets.detection import Dataset


@dataclass(frozen=True)
class Recipe:
    variant: str
    definition: str
    version: str = BACKEND_VERSION


class UltralyticsDetector:
    checkpoint_suffix = ".pt"
    needs_model_config = False
    external_checkpoint = False
    max_detections = 300
    python: Path | None = None
    rtdetr = False

    def __init__(self, spec: ModelSpec, python: str | Path | None, recipe: Recipe) -> None:
        if python:
            raise ValueError("backend_python is not used by the in-process Ultralytics adapter")
        self.spec = spec
        self.recipe = recipe
        self.evaluator = f"ultralytics {recipe.version} detection AP"

    def resolve(self, values: dict[str, Any]) -> TrainConfig:
        config = TrainConfig.resolve(values)
        if config.precision != "fp32" or config.devices or config.checkpoint_interval != 1:
            raise ValueError(
                f"{self.recipe.variant} supports single-device FP32 without recovery options"
            )
        return config

    def training_workflow(self, learning: str) -> TrainingWorkflow:
        if self.recipe.version != BACKEND_VERSION:
            return TrainingWorkflow({"metric": "AP50_95", "direction": "maximize"})
        return TrainingWorkflow(dict(operations.SELECTION))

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
            raise ValueError(
                f"{self.recipe.variant} supports random initialization without optimizer resume"
            )

    def initialization(
        self, inputs: Initialization, dataset: Dataset, settings: DetectionSettings
    ) -> dict[str, Any]:
        return {"kind": "random"}

    def check_dependency(self) -> None:
        check_dependency(self.recipe.version)

    def create_model(self, factory: Any, source: str) -> Any:
        return factory(source, task="detect")

    def load_model(self, factory: Any, checkpoint: Path | None) -> Any:
        from ultralytics.utils import ROOT

        variant = self.recipe.variant
        bundled = ROOT / "cfg" / "models" / self.recipe.definition
        model = self.create_model(factory, str(checkpoint or bundled.with_name(f"{variant}.yaml")))
        definition = model.model.yaml
        name = Path(definition.get("yaml_file", "")).stem
        if (
            model.task != "detect"
            or name not in {variant, bundled.stem}
            or (name != variant and definition.get("scale") != variant[-1])
        ):
            raise ValueError(f"Checkpoint must belong to the registered {variant} architecture")
        return model

    def train(
        self,
        dataset: Dataset,
        settings: DetectionSettings,
        initialization: dict[str, Any],
        directory: Path,
    ) -> TrainingOutput:
        assert isinstance(settings, TrainConfig)
        result = operations.train(
            None,
            dataset.write_upstream(directory),
            settings,
            directory,
            load=self.load_model,
            model_id=self.spec.model_id,
            scale=self.recipe.variant[-1],
            recipe=self.recipe.definition,
            version=self.recipe.version,
            rtdetr=self.rtdetr,
        )
        return TrainingOutput(Path(result["best"]), Path(result["last"]), result["metrics"])

    def evaluate(
        self, dataset: Dataset, split: str, context: DetectionContext, directory: Path
    ) -> dict[str, float]:
        return operations.evaluate(
            context.checkpoint,
            dataset.write_upstream(directory, split),
            dataset.classes,
            directory,
            context.imgsz,
            context.batch,
            context.device,
            load=self.load_model,
            version=self.recipe.version,
            rtdetr=self.rtdetr,
        )

    def prediction_fields(self, result: Any, max_detections: int) -> dict[str, Any]:
        return operations.detection_fields(result.boxes)

    def predict(self, samples: list[Path], context: DetectionContext, directory: Path) -> int:
        options: dict[str, Any] = {}
        if context.score_threshold is not None:
            options["conf"] = context.score_threshold
        if context.max_detections is not None:
            options["max_det"] = context.max_detections
        return operations.predict(
            context.checkpoint,
            [str(path) for path in samples],
            directory,
            context.imgsz,
            context.device,
            load=self.load_model,
            version=self.recipe.version,
            rtdetr=self.rtdetr,
            serialize=lambda result: self.prediction_fields(
                result, context.max_detections or self.max_detections
            ),
            **options,
        )

    def export(self, context: DetectionContext, directory: Path, format: str) -> Path:
        self.spec.require_export(format)
        raise ValueError(f"{self.spec.model_id} export is not supported")
