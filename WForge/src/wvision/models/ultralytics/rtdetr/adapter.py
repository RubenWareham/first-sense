"""RT-DETR recipe, decoder input constraints, and prediction normalization."""

from pathlib import Path
from typing import Any

from wvision.adapters.base import DetectionAdapter, ModelSpec
from wvision.adapters.ultralytics.config import TrainConfig
from wvision.adapters.ultralytics.detector import Recipe, UltralyticsDetector
from wvision.adapters.ultralytics.operations import detection_fields

RECIPE = Recipe("rtdetr-l", "rt-detr/rtdetr-l.yaml")


class RTDETR(UltralyticsDetector):
    rtdetr = True

    def resolve(self, values: dict[str, Any]) -> TrainConfig:
        config = super().resolve(values)
        if config.imgsz < 160:
            raise ValueError("RT-DETR requires imgsz >= 160 for its upstream decoder queries")
        return config

    def create_model(self, factory: Any, source: str) -> Any:
        return factory(source)

    def prediction_fields(self, result: Any, max_detections: int) -> dict[str, Any]:
        from ultralytics.utils.ops import clip_boxes

        boxes = result.boxes
        ranked = boxes.conf.argsort(descending=True)
        boxes = boxes[ranked[:max_detections]]
        return detection_fields(boxes, clip_boxes(boxes.xyxy.clone(), result.orig_shape))


def create_adapter(spec: ModelSpec, python: str | Path | None) -> DetectionAdapter:
    return RTDETR(spec, python, RECIPE)
