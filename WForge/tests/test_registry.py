"""Adapter seam checks; mocked boundaries do not establish model support."""

import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from wvision import Vision, cli, list_model_backbones, list_models
from wvision.adapters.base import Capability, ModelSpec
from wvision.core import registry
from wvision.core.registry import resolve_model_selection
from wvision.models.transformers.dinov3_convnext_tiny_detr.adapter import DinoDETRAdapter
from wvision.models.transformers.dinov3_convnext_tiny_detr.config import (
    DinoDETRConfig,
    local_backbone,
)
from wvision.models.ultralytics.yolo11 import operations as ultralytics


def test_catalog_and_cli_are_framework_free() -> None:
    code = (
        "import sys; from wvision import Vision, list_model_backbones, list_models; "
        "modules = set(sys.modules); "
        "assert list_models(task='representation', operation='pretrain'); "
        "assert list_model_backbones(family='transformers/detr'); "
        "assert not any(name.startswith('wvision.models.') for name in sys.modules.keys() "
        "- modules); "
        "Vision('ultralytics/yolo11n'); Vision('ultralytics/yolo11n-pose'); "
        "Vision('mmpose/rtmpose-t', backend_python=sys.executable); "
        "Vision('mmdetection/faster-rcnn-r50', backend_python=sys.executable); "
        "Vision('transformers/dinov3-convnext-tiny-detr', backend_python=sys.executable); "
        "assert not {'torch','transformers','mmdet','mmpose','ultralytics'} & sys.modules.keys()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    result = subprocess.run(
        [sys.executable, "-m", "wvision", "models"], capture_output=True, text=True, check=True
    )
    assert json.loads(result.stdout) == json.loads(json.dumps([asdict(s) for s in list_models()]))


@pytest.mark.parametrize(
    "task,learning,operation,device,expected",
    [
        ("detect", "semi_supervised", "train", "cpu", ("mmdetection/faster-rcnn-r50",)),
        ("representation", "self_supervised", "pretrain", "cuda:2", ("mmpretrain/simsiam-r50",)),
        ("pose", "semi_supervised", "train", "cpu", ()),
        (
            "detect",
            "supervised",
            "export",
            "cpu",
            (
                "ultralytics/yolo11n",
                "ultralytics/yolo11s",
                "ultralytics/yolo11m",
                "ultralytics/yolo11l",
                "ultralytics/yolo11x",
                "mmdetection/faster-rcnn-r50",
                "transformers/dinov3-convnext-tiny-detr",
            ),
        ),
    ],
)
def test_catalog_filters_match_cli(
    task: str, learning: str, operation: str, device: str, expected: tuple[str, ...]
) -> None:
    specs = list_models(task=task, learning=learning, operation=operation, device=device)
    assert tuple(spec.model_id for spec in specs) == expected
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "wvision",
            "models",
            "--task",
            task,
            "--learning",
            learning,
            "--operation",
            operation,
            "--device",
            device,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == json.loads(json.dumps([asdict(spec) for spec in specs]))


def test_catalog_filters_require_a_single_capability(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = ModelSpec(
        "example/model",
        "example",
        "detect",
        (Capability("supervised", "train"), Capability("semi_supervised", "predict", "cuda")),
        "test only",
    )
    monkeypatch.setattr(registry, "_MODELS", ((spec, None),))
    assert list_models(learning="supervised") == (spec,)
    assert list_models(operation="predict", device="cuda") == (spec,)
    assert list_models(learning="supervised", operation="predict", device="cuda") == ()


def test_export_discovery_matches_registered_formats_and_devices() -> None:
    exporters = tuple(spec for spec in list_models() if spec.exports)
    assert list_models(operation="export") == exporters
    for spec in exporters:
        spec.require("supervised", "export", "cpu")
    soft_teacher = registry.get_model("mmdetection/faster-rcnn-r50")
    soft_teacher.require("semi_supervised", "export", "cpu")
    assert list_models(operation="export", learning="semi_supervised") == (soft_teacher,)
    assert list_models(operation="export", device="cuda:0") == ()


def test_detr_family_selection_and_backbone_discovery() -> None:
    assert resolve_model_selection("transformers/detr") == (
        "transformers/dinov2-small-detr",
        "dinov2-small",
    )
    assert resolve_model_selection("transformers/detr", backbone="dinov3-convnext-tiny") == (
        "transformers/dinov3-convnext-tiny-detr",
        "dinov3-convnext-tiny",
    )
    assert resolve_model_selection("transformers/dinov2-small-detr") == (
        "transformers/dinov2-small-detr",
        None,
    )
    with pytest.raises(ValueError, match="fixes its architecture.*transformers/detr"):
        resolve_model_selection("transformers/dinov2-small-detr", backbone="dinov2-small")
    with pytest.raises(ValueError, match="fixes its architecture; omit the backbone selector"):
        resolve_model_selection("mmdetection/faster-rcnn-r50", backbone="resnet-50")
    for backbone in ("", "unknown"):
        with pytest.raises(ValueError, match="choose from: dinov2-small, dinov3-convnext-tiny"):
            resolve_model_selection("transformers/detr", backbone=backbone)
    with pytest.raises(TypeError, match="backbone must be"):
        resolve_model_selection("transformers/detr", backbone=1)  # type: ignore[arg-type]
    choices = list_model_backbones(family="transformers/detr", operation="train", device="cpu")
    assert tuple(choice["model_id"] for choice in choices) == (
        "transformers/dinov2-small-detr",
        "transformers/dinov3-convnext-tiny-detr",
    )
    assert choices[0]["default"] is True and choices[1]["default"] is False
    assert choices[0]["selectable"] is True and choices[1]["selectable"] is True
    assert choices[0]["initialization_modes"] == ("random",)
    assert choices[1]["initialization_modes"] == ("random", "local_backbone")
    assert list_model_backbones(family="transformers/detr", device="cuda:0") == choices[1:]
    with pytest.raises(ValueError, match="Unknown model family.*transformers/detr"):
        list_model_backbones(family="unknown/detr")
    overview = list_model_backbones()
    fixed = next(row for row in overview if row["model_id"] == "mmdetection/faster-rcnn-r50")
    assert fixed["selectable"] is False
    assert fixed["family"] is None and fixed["backbone"] == "resnet-50"
    with pytest.raises(ValueError, match="Unknown model family"):
        list_model_backbones(family="mmdetection/faster-rcnn-r50")
    assert tuple(row["model_id"] for row in overview) == tuple(
        spec.model_id for spec in list_models()
    )


def test_backbone_discovery_cli_is_opt_in_and_filtered() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "wvision",
            "models",
            "--backbones",
            "--family",
            "transformers/detr",
            "--operation",
            "train",
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(result.stdout)
    assert [row["model_id"] for row in payload] == [
        "transformers/dinov2-small-detr",
        "transformers/dinov3-convnext-tiny-detr",
    ]
    records = list_model_backbones(family="transformers/detr", operation="train", device="cpu")
    assert payload == json.loads(json.dumps(records))


@pytest.mark.parametrize("backbone", [None, "dinov3-convnext-tiny"])
def test_train_cli_passes_optional_backbone(
    backbone: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    received: list[str | None] = []

    class StubVision:
        def __init__(
            self, model: str, *, backend_python: Path | None, backbone: str | None
        ) -> None:
            assert model == "transformers/detr"
            assert backend_python is None
            received.append(backbone)

        def train(self, data: Path, **kwargs: Any) -> dict[str, str]:
            return {"data": str(data)}

    monkeypatch.setattr(cli, "Vision", StubVision)
    argv = ["train", "--model", "transformers/detr", "--data", "dataset.yaml"]
    if backbone is not None:
        argv.extend(("--backbone", backbone))
    assert cli.main(argv) == 0
    assert received == [backbone]


def test_joint_capability_gate() -> None:
    spec = ModelSpec(
        "example/model", "example", "detect", (Capability("supervised", "predict"),), "test only"
    )
    spec.require("supervised", "predict")
    for learning, operation, device in (
        ("supervised", "train", "cpu"),
        ("semi_supervised", "predict", "cpu"),
        ("supervised", "predict", "cuda:0"),
    ):
        with pytest.raises(ValueError, match="not integrated"):
            spec.require(learning, operation, device)
    with pytest.raises(ValueError, match="representation model"):
        Vision("mmpretrain/simsiam-r50")


def test_catalog_extension_uses_existing_facade(
    manifest: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A new reviewed catalog entry can reuse an adapter without any Vision/CLI branch.
    spec = replace(registry.get_model("ultralytics/yolo11n"), model_id="test/yolo11n")
    monkeypatch.setattr(
        registry,
        "_MODELS",
        (*registry._MODELS, (spec, "wvision.models.ultralytics.yolo11.adapter:create_adapter")),
    )
    monkeypatch.setattr(ultralytics, "check_dependency", lambda: None)
    called = []

    def train(
        checkpoint: Any, data: Path, settings: Any, directory: Path, *, task: str, scale: str
    ) -> dict[str, Any]:
        assert task == "detect" and scale == "n"
        called.append("train")
        weights = directory / "best.pt"
        weights.write_bytes(b"fixture checkpoint, not a model")
        return {"best": weights, "last": weights, "metrics": {"fixture/loss": 1.0}}

    def evaluate(*args: Any, **kwargs: Any) -> dict[str, float]:
        called.append("evaluate")
        return {"fixture/AP": 0.0}

    def predict(
        checkpoint: Path, samples: list[str], directory: Path, imgsz: int, **kwargs: Any
    ) -> int:
        called.append("predict")
        (directory / "predictions.jsonl").write_text("{}\n", encoding="utf-8")
        return len(samples)

    monkeypatch.setattr(ultralytics, "train", train)
    monkeypatch.setattr(ultralytics, "evaluate", evaluate)
    monkeypatch.setattr(ultralytics, "predict", predict)
    run = Vision(spec.model_id).train(manifest, output=tmp_path / "runs", imgsz=128, batch=2)
    restored = Vision.from_run(run.artifact_dir)
    assert restored.val(output=tmp_path / "runs").split == "val"
    assert restored.test(output=tmp_path / "runs").split == "test"
    assert (
        restored.predict(
            manifest.parent / "images/test-0.png", output=tmp_path / "runs"
        ).sample_count
        == 1
    )
    assert called == ["train", "evaluate", "evaluate", "predict"]


@pytest.mark.parametrize(
    "options",
    [
        {"learning": "self_supervised"},
        {"device": "mps"},
        {"initialization": "auto"},
        {"freeze_backbone": "yes"},
        {"max_iters": True},
        {"imgsz": 33},
        {"lr": float("nan")},
        {"epochs": 2},
    ],
)
def test_invalid_dinov3_settings(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        DinoDETRConfig.resolve(options)


def test_dinov3_initialization_never_falls_back(manifest: Path) -> None:
    model = Vision("transformers/dinov3-convnext-tiny-detr", backend_python=sys.executable)
    with pytest.raises(ValueError, match="Provide backbone_weights"):
        model.train(manifest)
    with pytest.raises(ValueError, match="cannot also receive"):
        model.train(manifest, initialization="random", backbone_weights="missing")
    with pytest.raises(ValueError, match="not checkpoint/pretraining_run"):
        model.train(manifest, initialization="random", pretraining_run="missing")


def test_initialization_provenance_does_not_overwrite_adapter_settings(
    manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Inspect orchestration artifacts without claiming model execution support.
    def invoke(self: DinoDETRAdapter, directory: Path, request: dict[str, Any]) -> dict[str, Any]:
        assert request["config"]["initialization"] == "random" and request["backbone"] is None
        checkpoint = directory / "fixture.safetensors"
        checkpoint.write_bytes(b"boundary fixture")
        config = directory / "model.json"
        config.write_text("{}", encoding="utf-8")
        return {
            "best": str(checkpoint),
            "last": str(checkpoint),
            "metrics": {},
            "model_config": str(config),
        }

    monkeypatch.setattr(DinoDETRAdapter, "invoke", invoke)
    result = Vision(
        "models/detection/dinov3-convnext-tiny-detr/smoke.yaml", backend_python=sys.executable
    ).train(manifest, output=tmp_path / "runs")
    resolved = json.loads((result.artifact_dir / "config.json").read_text())
    state = json.loads((result.artifact_dir / "run.json").read_text())
    assert resolved["initialization"] == state["config"]["initialization"] == "random"
    assert resolved["initialization_sources"] == state["initialization"] == {"backbone": None}


def test_local_backbone_rejects_wrong_architecture_and_executable_config(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires config.json"):
        local_backbone(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"fixture")
    values = {
        "model_type": "dinov3_convnext",
        "hidden_sizes": [96, 192, 384, 768],
        "depths": [3, 3, 9, 3],
    }
    config = tmp_path / "config.json"
    config.write_text(json.dumps({**values, "auto_map": {"AutoModel": "custom.py"}}))
    with pytest.raises(ValueError, match="Only the upstream"):
        local_backbone(tmp_path)
    config.write_text(json.dumps(values))
    snapshot = local_backbone(tmp_path)
    assert snapshot["provenance"]["supervision"] == "unknown"
    assert snapshot["provenance_verified"] is False
    assert set(snapshot["files"]) == {"config.json", "model.safetensors"}


@pytest.mark.parametrize(
    "model_id,package",
    [
        ("ultralytics/yolov8n", "ultralytics.yolov8"),
        ("ultralytics/yolov10n", "ultralytics.yolov10"),
        ("ultralytics/yolo12n", "ultralytics.yolo12"),
        ("ultralytics/yolo26n", "ultralytics.yolo26"),
        ("ultralytics/rtdetr-l", "ultralytics.rtdetr"),
        ("super-gradients/yolo-nas-s", "super_gradients.yolo_nas"),
        ("mmdetection/dino-r50", "mmdetection.dino_detr"),
        ("mmdetection/efficientdet-d0", "mmdetection.efficientdet"),
        ("mmdetection/vitdet-b", "mmdetection.vitdet"),
        ("transformers/dinov2-small-detr", "transformers.dinov2_small_detr"),
    ],
)
def test_detector_families_have_their_own_adapter(model_id: str, package: str) -> None:
    spec = registry.get_model(model_id)
    factory = next(reference for candidate, reference in registry._MODELS if candidate == spec)
    assert factory == f"wvision.models.{package}.adapter:create_adapter"
    python = None if spec.backend == "ultralytics" else sys.executable
    assert registry.vision_adapter(model_id, python).spec == spec


@pytest.mark.parametrize(
    "worker",
    [
        "mmdetection/faster_rcnn_r50/operations.py",
        "mmpretrain/simsiam_r50/operations.py",
        "mmdetection/dino_detr/operations.py",
        "mmdetection/efficientdet/operations.py",
        "mmdetection/vitdet/operations.py",
        "transformers/dinov2_small_detr/operations.py",
        "transformers/dinov3_convnext_tiny_detr/operations.py",
    ],
)
def test_worker_helper_imports_do_not_shadow_upstream_packages(worker: str) -> None:
    package = Path(__file__).resolve().parents[1] / "src/wvision"
    code = """
import importlib.util
import runpy
import sys
from pathlib import Path

worker = Path(sys.argv[1])
package = worker.parents[3]
adapters = package / "adapters"
sys.path.insert(0, str(worker.parent))
runpy.run_path(str(worker), run_name="_worker_import_probe")
assert Path(sys.modules["devices"].__file__) == adapters / "shared/devices.py"
assert str(adapters) not in sys.path
assert str(package / "models") not in sys.path
assert not {"wvision", "torch", "mmdet", "mmpretrain"} & sys.modules.keys()
for name in ("transformers", "ultralytics"):
    spec = importlib.util.find_spec(name)
    assert spec is None or not Path(spec.origin).is_relative_to(package)
"""
    subprocess.run([sys.executable, "-I", "-c", code, str(package / "models" / worker)], check=True)
