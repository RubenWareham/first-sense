"""YOLO11 training configuration."""

from typing import Any

from wvision.adapters.ultralytics.config import TrainConfig as TrainConfig


def resolve(values: dict[str, Any], task: str) -> TrainConfig:
    config = TrainConfig.resolve(values)
    if task == "pose" and (
        config.precision != "fp32" or config.devices or config.checkpoint_interval != 1
    ):
        raise ValueError("Pose supports single-device FP32 training without recovery options")
    return config
