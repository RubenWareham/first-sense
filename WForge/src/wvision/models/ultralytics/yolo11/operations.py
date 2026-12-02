"""YOLO11 architectures, pose protocol, and ONNX verification."""

import shutil
from functools import partial
from pathlib import Path
from typing import Any

from wvision.adapters.ultralytics import operations as upstream
from wvision.adapters.ultralytics.backend import BACKEND_VERSION, backend
from wvision.adapters.ultralytics.backend import check_dependency as check_dependency
from wvision.adapters.ultralytics.config import TrainConfig
from wvision.adapters.ultralytics.operations import SELECTION as SELECTION
from wvision.datasets.detection import sha256
from wvision.datasets.pose import JOINTS, PoseSkeleton
from wvision.experiments.artifacts import write_json

POSE_SELECTION = {
    "metric": "0.1 * (box AP50 + pose AP50) + 0.9 * (box AP50_95 + pose AP50_95)",
    "direction": "maximize",
}


def load_model(
    factory: Any,
    checkpoint: Path | None,
    task: str = "detect",
    *,
    scale: str = "n",
    skeleton: PoseSkeleton | None = None,
) -> Any:
    if task == "pose" and checkpoint is not None and skeleton is None:
        raise ValueError("A pose checkpoint requires its resolved skeleton")
    suffix = "-pose" if task == "pose" else ""
    model = factory(str(checkpoint) if checkpoint else f"yolo11{scale}{suffix}.yaml", task=task)
    definition = model.model.yaml
    if (
        model.task != task
        or "yolo11" not in Path(definition.get("yaml_file", "")).stem
        or definition.get("scale") != scale
        or (task == "pose" and checkpoint is not None and model.names != {0: "person"})
    ):
        raise ValueError(
            f"Checkpoint must belong to the registered YOLO11{scale} {task} architecture"
        )
    if (
        skeleton is not None
        and getattr(model.model.model[-1], "kpt_shape", None) != skeleton["kpt_shape"]
    ):
        raise ValueError(f"Checkpoint keypoint shape differs from skeleton {skeleton['id']!r}")
    return model


def train(
    checkpoint: Path | None,
    data: Path,
    config: TrainConfig,
    directory: Path,
    *,
    task: str = "detect",
    scale: str = "n",
    resume: dict[str, Any] | None = None,
    distributed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    suffix = "-pose" if task == "pose" else ""
    return upstream.train(
        checkpoint,
        data,
        config,
        directory,
        load=partial(load_model, task=task, scale=scale),
        model_id=f"ultralytics/yolo11{scale}{suffix}",
        scale=scale,
        recipe=f"11/yolo11{suffix}.yaml",
        recovery=task == "detect",
        resume=resume,
        distributed=distributed,
    )


def evaluate(
    checkpoint: Path,
    data: Path,
    classes: dict[int, str],
    directory: Path,
    imgsz: int,
    batch: int,
    device: str = "cpu",
    *,
    task: str = "detect",
    scale: str = "n",
    skeleton: PoseSkeleton | None = None,
) -> dict[str, float]:
    return upstream.evaluate(
        checkpoint,
        data,
        classes,
        directory,
        imgsz,
        batch,
        device,
        load=partial(load_model, task=task, scale=scale, skeleton=skeleton),
        record_protocol=partial(record_pose_protocol, skeleton) if skeleton is not None else None,
    )


def record_pose_protocol(skeleton: PoseSkeleton, directory: Path) -> None:
    from ultralytics.utils.metrics import OKS_SIGMA

    count = len(skeleton["joints"])
    # Ultralytics 8.3.4 selects COCO sigmas for [17, 3] and 1/K otherwise.
    coco = count == len(JOINTS)
    write_json(
        directory / "pose-protocol.json",
        {
            "version": BACKEND_VERSION,
            "skeleton": skeleton["id"],
            "keypoint_count": count,
            "oks_sigmas": OKS_SIGMA.tolist() if coco else [1.0 / count] * count,
            "oks_sigma_source": "coco17" if coco else "ultralytics_uniform",
            "oks_thresholds": [value / 100 for value in range(50, 100, 5)],
            "oks_area": "0.53 * ground-truth bounding box area in pixels",
        },
    )


def pose_persons(result: Any, count: int) -> list[dict[str, Any]]:
    """Read upstream keypoints in original pixels, preserving their person association."""
    points = result.keypoints
    boxes = result.boxes
    if not len(boxes):
        return []
    if points is None or tuple(points.data.shape[1:]) != (count, 3):
        raise ValueError(f"Expected {count} pose joints with confidence for each person")
    return [
        {
            "class_id": int(category),
            "box": box,
            "confidence": confidence,
            "joints": [
                {
                    "x": x if score >= 0.5 else None,
                    "y": y if score >= 0.5 else None,
                    "confidence": score,
                }
                for x, y, score in joints
            ],
        }
        for box, category, confidence, joints in zip(
            boxes.xyxy.cpu().tolist(),
            boxes.cls.cpu().tolist(),
            boxes.conf.cpu().tolist(),
            points.data.cpu().tolist(),
            strict=True,
        )
    ]


def pose_fields(skeleton: PoseSkeleton, result: Any) -> dict[str, Any]:
    keypoints = len(skeleton["joints"])
    return {
        "skeleton": skeleton["id"],
        "keypoint_count": keypoints,
        "joint_coordinate_format": "absolute_pixel_xy",
        "joint_confidence_threshold": 0.5,
        "persons": pose_persons(result, keypoints),
    }


def predict(
    checkpoint: Path,
    source: list[str],
    directory: Path,
    imgsz: int,
    device: str = "cpu",
    *,
    task: str = "detect",
    scale: str = "n",
    skeleton: PoseSkeleton | None = None,
    **options: Any,
) -> int:
    if skeleton is not None:
        options["serialize"] = partial(pose_fields, skeleton)
    return upstream.predict(
        checkpoint,
        source,
        directory,
        imgsz,
        device,
        load=partial(load_model, task=task, scale=scale, skeleton=skeleton),
        **options,
    )


def export(checkpoint: Path, size: int, directory: Path, *, scale: str = "n") -> Path:
    """Use upstream ONNX export and check raw outputs against the FP32 model."""
    try:
        import numpy as np
        import onnx
        import onnxruntime as ort
        import torch
    except ImportError as error:
        raise RuntimeError(
            "ONNX verification requires the optional extra: pip install '.[onnx]'"
        ) from error

    local = directory / "model.pt"
    shutil.copyfile(checkpoint, local)
    with backend("cpu", directory) as factory:
        model = load_model(factory, local, scale=scale)
        target = Path(
            model.export(
                format="onnx",
                imgsz=size,
                batch=1,
                device="cpu",
                half=False,
                dynamic=False,
                simplify=False,
                opset=17,
            )
        ).resolve(strict=True)
        onnx.checker.check_model(onnx.load(str(target)))
        session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        error_max = 0.0
        model.model.eval()
        for array in (
            np.zeros((1, 3, size, size), dtype=np.float32),
            np.linspace(0, 1, 3 * size * size, dtype=np.float32).reshape(1, 3, size, size),
        ):
            with torch.inference_mode():
                reference = model.model(torch.from_numpy(array))[0].cpu().numpy()
            actual = session.run(None, {session.get_inputs()[0].name: array})[0]
            if not np.isfinite(actual).all():
                raise ValueError("Export produced non-finite values")
            np.testing.assert_allclose(actual, reference, rtol=1e-3, atol=1e-4)
            error_max = max(error_max, float(np.max(np.abs(actual - reference))))
        write_json(
            directory / "export.json",
            {
                "schema_version": 1,
                "format": "onnx",
                "model": target.name,
                "sha256": sha256(target),
                "source_checkpoint_sha256": sha256(checkpoint),
                "classes": model.names,
                "precision": "fp32",
                "opset": 17,
                "input": {
                    "name": session.get_inputs()[0].name,
                    "shape": [1, 3, size, size],
                    "dtype": "float32",
                    "layout": "NCHW RGB",
                    "range": [0, 1],
                    "preprocessing": "resize/letterbox to input size, then normalize",
                },
                "output": {
                    "shape": list(actual.shape),
                    "layout": "batch, xywh coordinates plus class scores, candidates",
                    "coordinates": "input-image pixels",
                    "nms_included": False,
                },
                "verification": {
                    "runtime": "onnxruntime CPUExecutionProvider",
                    "samples": 2,
                    "rtol": 1e-3,
                    "atol": 1e-4,
                    "max_absolute_error": error_max,
                },
            },
        )
    return target
