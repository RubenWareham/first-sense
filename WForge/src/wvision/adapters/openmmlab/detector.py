"""MMDetection specialization of the COCO detector worker interface."""

from pathlib import Path

from wvision.adapters.base import ModelSpec
from wvision.adapters.openmmlab.backend import interpreter
from wvision.adapters.shared.coco_worker import CocoWorkerAdapter


class MMDetectionAdapter(CocoWorkerAdapter):
    evaluator = "mmdetection/pycocotools"
    max_detections = 100

    def __init__(self, spec: ModelSpec, python: str | Path | None) -> None:
        self.spec = spec
        self.python = interpreter(python)
