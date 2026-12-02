"""Reviewed built-in catalog. No optional ML imports or automatic plugin discovery."""

from importlib import import_module
from pathlib import Path
from typing import cast

from wvision.adapters.base import Capability, DetectionAdapter, InitializationRule, ModelSpec
from wvision.adapters.shared.devices import device_family


def _vision_capabilities(
    learning: tuple[str, ...], devices: tuple[str, ...] = ("cpu",), *, export: bool = False
) -> tuple[Capability, ...]:
    capabilities = tuple(
        Capability(mode, operation, device)
        for mode in learning
        for operation in ("train", "val", "test", "predict")
        for device in devices
    )
    if export:
        capabilities += tuple(Capability(mode, "export", "cpu") for mode in learning)
    return capabilities


# Factories are fixed, reviewed source references. They cannot be supplied through YAML.
_MODELS: tuple[tuple[ModelSpec, str | None], ...] = (
    *(
        (
            ModelSpec(
                model_id,
                "ultralytics",
                "detect",
                _vision_capabilities(("supervised",), ("cpu", "cuda"), export=True),
                "Supervised YOLO11 detection; random or matching trusted local weights",
                (InitializationRule(model_id, "checkpoint", "detector", "supervised"),),
                exports=("onnx",),
            ),
            "wvision.models.ultralytics.yolo11.adapter:create_adapter",
        )
        for model_id in (
            "ultralytics/yolo11n",
            "ultralytics/yolo11s",
            "ultralytics/yolo11m",
            "ultralytics/yolo11l",
            "ultralytics/yolo11x",
        )
    ),
    *(
        (
            ModelSpec(
                f"ultralytics/{name}",
                "ultralytics",
                "detect",
                _vision_capabilities(("supervised",)),
                "Supervised detection from random initialization on CPU",
            ),
            f"wvision.models.ultralytics.{family}.adapter:create_adapter",
        )
        for name, family in (
            ("yolov8n", "yolov8"),
            ("yolov10n", "yolov10"),
            ("yolo12n", "yolo12"),
            ("yolo26n", "yolo26"),
            ("rtdetr-l", "rtdetr"),
        )
    ),
    (
        ModelSpec(
            "super-gradients/yolo-nas-s",
            "super-gradients",
            "detect",
            _vision_capabilities(("supervised",)),
            "YOLO-NAS-S supervised detection from random initialization",
        ),
        "wvision.models.super_gradients.yolo_nas.adapter:create_adapter",
    ),
    *(
        (
            ModelSpec(
                f"ultralytics/yolo11{size}-pose",
                "ultralytics",
                "pose",
                _vision_capabilities(("supervised",), ("cpu", "cuda")),
                "Human pose with a dataset-defined skeleton; supervised FP32 on CPU and single GPU",
            ),
            "wvision.models.ultralytics.yolo11.adapter:create_adapter",
        )
        for size in ("n", "s", "m", "l", "x")
    ),
    *(
        (
            ModelSpec(
                f"mmpose/rtmpose-{size}",
                "mmpose",
                "pose",
                _vision_capabilities(("supervised",), ("cpu", "cuda")),
                "Top-down COCO-17 or Halpe-26 pose; prediction takes explicit person boxes",
                requires_person_boxes=True,
            ),
            "wvision.models.mmpose.rtmpose.adapter:create_adapter",
        )
        for size in ("t", "s", "m", "l", "x")
    ),
    *(
        (
            ModelSpec(
                f"mmdetection/rtmdet-{size}",
                "mmdetection",
                "detect",
                _vision_capabilities(("supervised",), ("cpu", "cuda")),
                "Supervised RTMDet; random initialization and single-device FP32",
            ),
            "wvision.models.mmdetection.rtmdet.adapter:create_adapter",
        )
        for size in ("tiny", "s", "m", "l", "x")
    ),
    *(
        (
            ModelSpec(
                f"mmdetection/{name}",
                "mmdetection",
                "detect",
                _vision_capabilities(("supervised",)),
                description,
            ),
            f"wvision.models.mmdetection.{family}.adapter:create_adapter",
        )
        for name, family, description in (
            ("dino-r50", "dino_detr", "DINO-DETR with ResNet-50"),
            ("efficientdet-d0", "efficientdet", "EfficientDet D0 with EfficientNet-B0 and BiFPN"),
            ("vitdet-b", "vitdet", "ViTDet with a ViT-B backbone and box head"),
        )
    ),
    (
        ModelSpec(
            "mmdetection/faster-rcnn-r50",
            "mmdetection",
            "detect",
            _vision_capabilities(("supervised", "semi_supervised"), ("cpu", "cuda"), export=True),
            "Verified Windows CPU/single CUDA GPU; upstream Soft Teacher in semi-supervised mode",
            (
                InitializationRule(
                    "mmpretrain/simsiam-r50", "pretraining_run", "backbone", "supervised", "pytorch"
                ),
                InitializationRule(
                    "mmpretrain/simsiam-r50",
                    "pretraining_run",
                    "backbone",
                    "semi_supervised",
                    "pytorch",
                ),
                InitializationRule(
                    "mmdetection/faster-rcnn-r50", "detector_run", "detector", "semi_supervised"
                ),
                InitializationRule(
                    "mmdetection/faster-rcnn-r50", "detector_run", "detector", "supervised"
                ),
                InitializationRule(
                    "mmdetection/faster-rcnn-r50", "detector_run", "backbone", "supervised"
                ),
                InitializationRule(
                    "mmdetection/faster-rcnn-r50", "detector_run", "backbone", "semi_supervised"
                ),
            ),
            exports=("onnx",),
        ),
        "wvision.models.mmdetection.faster_rcnn_r50.adapter:create_adapter",
    ),
    (
        ModelSpec(
            "mmpretrain/simsiam-r50",
            "mmpretrain",
            "representation",
            (
                Capability("self_supervised", "pretrain"),
                Capability("self_supervised", "pretrain", "cuda"),
            ),
            "Verified Windows CPU/CUDA; backbone transfer to Faster R-CNN or Soft Teacher",
        ),
        None,
    ),
    (
        ModelSpec(
            "transformers/dinov2-small-detr",
            "transformers",
            "detect",
            _vision_capabilities(("supervised",)),
            "DETR with DINOv2 ViT-S/14; supervised detection from random initialization",
        ),
        "wvision.models.transformers.dinov2_small_detr.adapter:create_adapter",
    ),
    (
        ModelSpec(
            "transformers/dinov3-convnext-tiny-detr",
            "transformers",
            "detect",
            _vision_capabilities(("supervised",), ("cpu", "cuda"), export=True),
            "Verified CPU/CUDA random/local-fixture paths; official pretrained weights unverified",
            (
                InitializationRule(
                    "dinov3/convnext-tiny", "backbone_weights", "backbone", "supervised"
                ),
            ),
            exports=("onnx",),
        ),
        "wvision.models.transformers.dinov3_convnext_tiny_detr.adapter:create_adapter",
    ),
)


def list_models(
    *,
    task: str | None = None,
    learning: str | None = None,
    operation: str | None = None,
    device: str | None = None,
) -> tuple[ModelSpec, ...]:
    """List registered models with a capability matching all supplied filters."""
    specs = (spec for spec, _ in _MODELS if task is None or spec.task == task)
    if learning is None and operation is None and device is None:
        return tuple(specs)

    family = device_family(device) if device is not None else None
    return tuple(
        spec
        for spec in specs
        if any(
            (learning is None or capability.learning == learning)
            and (operation is None or capability.operation == operation)
            and (family is None or capability.device == family)
            for capability in spec.capabilities
        )
    )


def get_model(model_id: str) -> ModelSpec:
    for spec in list_models():
        if spec.model_id == model_id:
            return spec
    raise ValueError(
        f"Unknown model {model_id!r}; registered models: "
        + ", ".join(spec.model_id for spec in list_models())
    )


def vision_adapter(model_id: str, python: str | Path | None) -> DetectionAdapter:
    spec = get_model(model_id)
    factory = next(reference for candidate, reference in _MODELS if candidate == spec)
    if factory is None:
        raise ValueError(f"{model_id} is a representation model; use pretrain()")
    module, name = factory.split(":")
    create = getattr(import_module(module), name)
    return cast(DetectionAdapter, create(spec, python))
