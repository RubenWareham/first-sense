"""Standalone YOLO-NAS worker using the upstream SuperGradients trainer."""

import json
import os
import socket
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "adapters/shared"))
from checkpoints import worker_lock  # type: ignore[import-not-found]
from devices import record_model_device, runtime_device, runtime_precision, worker_context  # type: ignore[import-not-found]

ARCHITECTURE = "yolo_nas_s"
SELECTION = "mAP@0.50:0.95"


def dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def loader(path: str, size: int, batch: int, *, training: bool = False) -> Any:
    from super_gradients.training.datasets.detection_datasets.coco_format_detection import (
        COCOFormatDetectionDataset,
    )
    from super_gradients.training.transforms import (
        DetectionPaddedRescale,
        DetectionStandardize,
        DetectionTargetsFormatTransform,
    )
    from super_gradients.training.utils.collate_fn import (
        CrowdDetectionCollateFN,
        DetectionCollateFN,
    )
    from torch.utils.data import DataLoader

    dataset = COCOFormatDetectionDataset(
        data_dir=str(Path(path).parent),
        json_annotation_file=path,
        images_dir="",
        input_dim=(size, size),
        ignore_empty_annotations=False,
        with_crowd=not training,
        transforms=[
            DetectionPaddedRescale(input_dim=(size, size)),
            DetectionStandardize(max_value=255),
            DetectionTargetsFormatTransform(output_format="LABEL_CXCYWH"),
        ],
    )
    return DataLoader(
        dataset,
        batch_size=batch,
        shuffle=training,
        drop_last=training and len(dataset) % batch == 1,
        num_workers=0,
        collate_fn=DetectionCollateFN() if training else CrowdDetectionCollateFN(),
    )


def metric(model: Any, classes: list[str]) -> Any:
    from super_gradients.training.metrics import DetectionMetrics

    return DetectionMetrics(
        num_cls=len(classes),
        class_names=classes,
        iou_thres=(0.5, 0.95),
        post_prediction_callback=model.get_post_prediction_callback(
            conf=0.01,
            iou=0.7,
            nms_top_k=1000,
            max_predictions=300,
            multi_label_per_box=True,
            class_agnostic_nms=False,
        ),
        normalize_targets=True,
        calc_best_score_thresholds=False,
        top_k_predictions=300,
    )


def train(request: dict[str, Any], directory: Path) -> dict[str, Any]:
    import torch
    from super_gradients import Trainer
    from super_gradients.training import models

    cfg, classes, data = request["config"], request["classes"], request["data"]
    size, batch = cfg["imgsz"], cfg["batch"]
    torch.manual_seed(cfg["seed"])
    model = models.get(ARCHITECTURE, num_classes=len(classes), download_required_code=False)
    training = loader(data["train_labeled"], size, batch, training=True)
    validation = loader(data["val"], size, batch)
    if list(training.dataset.classes) != classes or list(validation.dataset.classes) != classes:
        raise ValueError("YOLO-NAS class ordering differs from the dataset manifest")
    resolved = directory / "resolved-super-gradients.json"
    dump(
        resolved,
        {
            "imgsz": size,
            "batch": batch,
            "classes": classes,
            "processing": validation.dataset.get_dataset_preprocessing_params(),
        },
    )
    dump(
        directory / "model-source.json",
        {
            "backend": "super-gradients",
            "version": version("super-gradients"),
            "repository": "https://github.com/Deci-AI/super-gradients",
            "model": "super-gradients/yolo-nas-s",
            "initialization": "random",
            "weights_downloaded": False,
        },
    )
    trainer = Trainer(experiment_name="upstream", ckpt_root_dir=str(directory))
    trainer.train(
        model=model,
        train_loader=training,
        valid_loader=validation,
        training_params={
            "max_epochs": cfg["epochs"],
            "seed": cfg["seed"],
            "initial_lr": cfg["backend_options"].get("lr0", 0.0002),
            "optimizer": "AdamW",
            "optimizer_params": {"weight_decay": 0.00001},
            "loss": "PPYoloELoss",
            "criterion_params": {"num_classes": len(classes), "use_static_assigner": False},
            "valid_metrics_list": [metric(model, classes)],
            "metric_to_watch": SELECTION,
            "average_best_models": False,
            "sg_logger_params": {"monitor_system": False},
        },
    )
    record_model_device(trainer.net, cfg["device"], directory)
    best, last = (
        Path(trainer.checkpoints_dir_path) / name for name in ("ckpt_best.pth", "ckpt_latest.pth")
    )
    if not best.is_file() or not last.is_file():
        raise RuntimeError("SuperGradients did not produce best and final checkpoints")
    return {
        "best": str(best),
        "last": str(last),
        "model_config": str(resolved),
        "metrics": {f"super-gradients/{SELECTION}": float(trainer.best_metric)},
    }


def evaluate_or_predict(request: dict[str, Any], directory: Path, device: str) -> dict[str, Any]:
    import numpy as np
    from super_gradients import Trainer
    from super_gradients.common.data_types.enum import StrictLoad
    from super_gradients.training import models

    cfg = json.loads(Path(request["model_config"]).read_text(encoding="utf-8"))
    classes = cfg["classes"]
    model = (
        models.get(
            ARCHITECTURE,
            num_classes=len(classes),
            checkpoint_path=request["checkpoint"],
            strict_load=StrictLoad.ON,
            download_required_code=False,
        )
        .to(device)
        .eval()
    )
    record_model_device(model, device, directory)
    if request["operation"] != "predict":
        dataset = loader(request["data"], cfg["imgsz"], cfg["batch"])
        if request["classes"] != classes or list(dataset.dataset.classes) != classes:
            raise ValueError("Checkpoint class map does not match the evaluation dataset")
        trainer = Trainer(experiment_name="upstream", ckpt_root_dir=str(directory))
        result = trainer.test(
            model=model, test_loader=dataset, test_metrics_list=[metric(model, classes)]
        )
        return {
            "metrics": {f"super-gradients/{key}": float(value) for key, value in result.items()}
        }

    model.set_dataset_processing_params(**cfg["processing"])
    with (directory / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for path in request["source"]:
            result = model.predict(
                path,
                conf=request.get("score_threshold"),
                max_predictions=request.get("max_detections"),
                fp16=False,
                fuse_model=False,
            )
            height, width = result.image.shape[:2]
            prediction = result.prediction
            boxes = np.clip(prediction.bboxes_xyxy, 0, [width, height, width, height])
            handle.write(
                json.dumps(
                    {
                        "sample": path,
                        "height": height,
                        "width": width,
                        "coordinate_format": "absolute_pixel_xyxy",
                        "classes": dict(enumerate(classes)),
                        "boxes": boxes.tolist(),
                        "scores": prediction.confidence.tolist(),
                        "class_ids": prediction.labels.astype(int).tolist(),
                    },
                    allow_nan=False,
                )
                + "\n"
            )
    return {"sample_count": len(request["source"])}


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    operation = request.get("operation")
    if request.get("schema_version") != 1 or operation not in {"train", "val", "test", "predict"}:
        raise ValueError("Unsupported YOLO-NAS worker request")
    if sys.version_info[:2] != (3, 10) or version("super-gradients") != "3.7.1":
        raise RuntimeError("YOLO-NAS requires Python 3.10 and SuperGradients 3.7.1")
    directory, device = worker_context(request)
    log_directory = directory / "super-gradients-logs"
    log_directory.mkdir()
    os.environ["SUPER_GRADIENTS_LOG_DIR"] = str(log_directory)
    if os.environ.get("WVISION_TEST_OFFLINE") == "1":
        with patch.object(socket.socket, "connect", side_effect=OSError("Network disabled")):
            result = execute(request, directory, device)
    else:
        result = execute(request, directory, device)
    dump(Path(sys.argv[2]), {"schema_version": 1, **result})


def execute(request: dict[str, Any], directory: Path, device: str) -> dict[str, Any]:
    import torch
    from super_gradients import setup_device

    runtime_device(device, directory)
    runtime_precision("fp32", directory)
    setup_device(device=device)
    torch.set_num_threads(2)
    if request["operation"] == "train":
        return train(request, directory)
    return evaluate_or_predict(request, directory, device)


if __name__ == "__main__":
    with worker_lock(Path(sys.argv[1])):
        main()
