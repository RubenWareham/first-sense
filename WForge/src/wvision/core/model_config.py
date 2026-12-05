"""Safe, framework-free model-config documents and training-setting precedence."""

import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wvision.core.config import load_yaml, reject_unknown
from wvision.core.registry import get_model, resolve_model_selection
from wvision.datasets.detection import sha256


@dataclass(frozen=True)
class ModelConfig:
    path: Path
    sha256: str
    model_id: str
    document: dict[str, Any]
    family: str | None = None
    backbone: str | None = None

    @classmethod
    def load(cls, path: str | Path, *, backbone: str | None = None) -> "ModelConfig":
        source = Path(path).resolve(strict=True)
        before = sha256(source)
        values = load_yaml(source)
        if before != sha256(source):
            raise ValueError("Model configuration changed while loading")
        reject_unknown(
            values,
            {
                "schema_version",
                "model",
                "backbone",
                "task",
                "profile",
                "description",
                "upstream",
                "training",
            },
            "model configuration",
        )
        if type(values.get("schema_version")) is not int or values["schema_version"] != 1:
            raise ValueError("Model configuration schema_version must be 1")
        model = values.get("model")
        if not isinstance(model, str):
            raise ValueError("Model configuration requires a registered model identifier")
        declared_backbone = values.get("backbone")
        if "backbone" in values and not isinstance(declared_backbone, str):
            raise ValueError("backbone must be a string when specified")
        model_id, selected_backbone = resolve_model_selection(model, backbone=declared_backbone)
        if backbone is not None:
            model_id, selected_backbone = resolve_model_selection(model, backbone=backbone)
        family = model if selected_backbone is not None else None
        spec = get_model(model_id)
        if values.get("task") != spec.task:
            raise ValueError(f"Model configuration task must be {spec.task!r} for {model}")
        upstream = values.get("upstream")
        if family is not None:
            if "upstream" in values:
                raise ValueError("Family model profiles must omit upstream metadata")
        elif (
            not isinstance(upstream, dict)
            or not upstream
            or any(
                not isinstance(k, str) or not isinstance(v, str) or not v.strip()
                for k, v in upstream.items()
            )
        ):
            raise ValueError("upstream must contain nonempty string metadata")
        if upstream is not None:
            reject_unknown(upstream, {"repository", "version", "reference", "license"}, "upstream")
        if values.get("profile") not in ("smoke", "baseline", "local_weights"):
            raise ValueError(
                "Model configuration profile must be smoke, baseline, or local_weights"
            )
        if not isinstance(values.get("description"), str) or not values["description"].strip():
            raise ValueError("Model configuration requires a nonempty description")
        training = values.get("training")
        if not isinstance(training, dict):
            raise ValueError("Model configuration training must be a mapping")
        if any(not isinstance(key, str) for key in training):
            raise ValueError("Model configuration training field names must be strings")
        if family is not None and "backbone" in training:
            raise ValueError("Select backbone at the profile top level beside model")
        return cls(source, before, model_id, deepcopy(values), family, selected_backbone)

    def assert_unchanged(self) -> None:
        if not self.path.is_file() or sha256(self.path) != self.sha256:
            raise ValueError(
                "Model configuration changed since construction; create a new instance"
            )

    def training(self) -> dict[str, Any]:
        return deepcopy(dict(self.document["training"]))

    def snapshot(self) -> dict[str, Any]:
        return {"path": str(self.path), "sha256": self.sha256, "document": deepcopy(self.document)}


def model_reference(value: str | Path) -> tuple[str, ModelConfig | None]:
    """YAML paths are model configs; other strings are exact registered model IDs."""
    if isinstance(value, Path) or Path(value).suffix.lower() in {".yaml", ".yml"}:
        definition = ModelConfig.load(value)
        if definition.family is not None:
            raise ValueError("This operation requires an exact model profile; use a registered ID")
        return definition.model_id, definition
    return value, None


def resolve_model_reference(
    value: str | Path, *, backbone: str | None = None
) -> tuple[str, ModelConfig | None, dict[str, str] | None]:
    """Resolve an exact model or family selection while retaining profile provenance."""
    if isinstance(value, Path) or Path(value).suffix.lower() in {".yaml", ".yml"}:
        definition = ModelConfig.load(value, backbone=backbone)
        selection: dict[str, str] | None = None
        if definition.family is not None and definition.backbone is not None:
            selection = {
                "model": definition.model_id,
                "family": definition.family,
                "backbone": definition.backbone,
            }
        return definition.model_id, definition, selection
    model_id, selected_backbone = resolve_model_selection(str(value), backbone=backbone)
    selection = (
        {"model": model_id, "family": str(value), "backbone": selected_backbone}
        if selected_backbone is not None
        else None
    )
    return model_id, None, selection


def validate_model_provenance(state: dict[str, Any], model_id: str) -> None:
    """Check optional saved family metadata without using the default or source file."""
    selection = state.get("model_selection")
    if selection is None:
        return
    error_message = "Saved model selection does not match the recorded exact model"
    if (
        not isinstance(selection, dict)
        or selection.get("model") != model_id
        or not isinstance(family := selection.get("family"), str)
        or not isinstance(backbone := selection.get("backbone"), str)
    ):
        raise ValueError(error_message)
    try:
        resolved = resolve_model_selection(family, backbone=backbone)
    except ValueError as error:
        raise ValueError(error_message) from error
    if resolved != (model_id, backbone):
        raise ValueError(error_message)

    definition = state.get("model_definition")
    if definition is not None and (
        not isinstance(definition, dict)
        or not isinstance(definition.get("path"), str)
        or not isinstance(digest := definition.get("sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        or not isinstance(document := definition.get("document"), dict)
        or document.get("schema_version") != 1
        or document.get("model") != family
    ):
        raise ValueError("Invalid saved model profile snapshot")


def training_values(definition: ModelConfig | None, overrides: dict[str, Any]) -> dict[str, Any]:
    """Replace individual fields in order; backend_options is one field, not deep-merged."""
    values = definition.training() if definition else {}
    values.update(overrides)
    return values


def comparison_model(model: str | Path, model_id: str) -> tuple[dict[str, Any], ModelConfig | None]:
    """Resolve an exact model ID or model document for a fixed comparison protocol."""
    selected, definition = model_reference(model)
    if selected != model_id:
        raise ValueError(f"This comparison requires model {model_id}")
    return training_values(definition, {}), definition
