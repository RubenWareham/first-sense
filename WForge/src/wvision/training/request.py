"""Framework-free preflight shared by direct training and experiment planning."""

from dataclasses import replace
from pathlib import Path
from typing import Any

from wvision.adapters.base import DetectionAdapter, DetectionSettings, Initialization


def require_checkpoint_file(path: Path | None, suffix: str) -> Path:
    if path is None or not path.is_file() or path.suffix != suffix:
        raise ValueError(
            f"Provide a trusted local {suffix} checkpoint file or load a completed run"
        )
    return path


def resolve_training_settings(
    adapter: DetectionAdapter, values: dict[str, Any]
) -> DetectionSettings:
    settings = adapter.resolve(values)
    adapter.spec.require(settings.learning, "train", settings.device)
    return settings


def validate_training_request(
    adapter: DetectionAdapter,
    values: dict[str, Any],
    *,
    checkpoint: str | Path | None = None,
    pretraining_run: str | Path | None = None,
    backbone_weights: str | Path | None = None,
    detector_run: str | Path | None = None,
    resume_run: str | Path | None = None,
    transfer_scope: str = "detector",
) -> tuple[DetectionSettings, Initialization]:
    settings = resolve_training_settings(adapter, values)
    inputs = Initialization(
        Path(checkpoint) if checkpoint is not None else None,
        Path(pretraining_run) if pretraining_run is not None else None,
        Path(backbone_weights) if backbone_weights is not None else None,
        Path(detector_run) if detector_run is not None else None,
        Path(resume_run) if resume_run is not None else None,
        transfer_scope,
    )
    adapter.validate_training(settings, inputs)
    if inputs.checkpoint is not None:
        inputs = replace(
            inputs,
            checkpoint=require_checkpoint_file(
                inputs.checkpoint.resolve(strict=True), adapter.checkpoint_suffix
            ),
        )
    return settings, inputs
