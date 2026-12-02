"""Validation for a trusted local DINOv3 ConvNeXt Tiny backbone."""

import json
from pathlib import Path
from typing import Any

from wvision.adapters.transformers.config import DetrTrainingConfig as DinoDETRConfig
from wvision.datasets.detection import sha256

__all__ = ["DinoDETRConfig", "local_backbone"]


def local_backbone(path: Path) -> dict[str, Any]:
    """Inspect only local, single-file safetensors checkpoints. Never resolve remote IDs."""
    directory = path.resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("backbone_weights must be a local Hugging Face model directory")
    config, weights = directory / "config.json", directory / "model.safetensors"
    if not config.is_file() or not weights.is_file():
        raise ValueError("backbone_weights requires config.json and model.safetensors")
    values = json.loads(config.read_text(encoding="utf-8"))
    if (
        values.get("model_type") != "dinov3_convnext"
        or values.get("hidden_sizes") != [96, 192, 384, 768]
        or values.get("depths") != [3, 3, 9, 3]
        or values.get("auto_map")
    ):
        raise ValueError("Only the upstream DINOv3 ConvNeXt Tiny configuration is accepted")
    provenance_file = directory / "wvision-source.json"
    provenance = (
        json.loads(provenance_file.read_text(encoding="utf-8"))
        if provenance_file.is_file()
        else {
            "supervision": "unknown",
            "source": "user-provided local backbone",
            "pretraining_data": "unknown",
            "license": "supplied by owner",
        }
    )
    if not isinstance(provenance, dict):
        raise ValueError("wvision-source.json must contain a provenance mapping")
    files = {"config.json": sha256(config), "model.safetensors": sha256(weights)}
    if provenance_file.is_file():
        files[provenance_file.name] = sha256(provenance_file)
    return {
        "directory": str(directory),
        "files": files,
        "provenance": provenance,
        "provenance_verified": False,
    }
