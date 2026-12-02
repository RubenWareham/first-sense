"""EfficientDet upstream recipe and model-specific configuration."""

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "adapters/shared"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "adapters/openmmlab"))
from mmdet_recipe_worker import run, square_pipeline  # type: ignore[import-not-found]

RECIPE = "projects/EfficientDet/configs/efficientdet_effb0_bifpn_8xb16-crop512-300e_coco.py"


def configure(cfg: Any, size: int, classes: int) -> tuple[list[Any], list[str]]:
    model = cfg.model
    model.bbox_head.num_classes = classes
    model.test_cfg.max_per_img = 100
    model.test_cfg.score_thr = 0.0
    model.data_preprocessor.pad_size_divisor = 128
    for part in (model.backbone, model.neck, model.bbox_head):
        part.norm_cfg.type = "BN"
    return square_pipeline(cfg, size), [
        "fixed square resize",
        "iteration budget at fixed learning rate",
        "single-device batch normalization",
        "no EMA",
    ]


if __name__ == "__main__":
    run(configure, RECIPE, project_module="projects.EfficientDet.efficientdet")
