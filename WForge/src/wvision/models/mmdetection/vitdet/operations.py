"""ViTDet upstream recipe and model-specific configuration."""

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "adapters/shared"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "adapters/openmmlab"))
from mmdet_recipe_worker import run, square_pipeline  # type: ignore[import-not-found]

RECIPE = "projects/ViTDet/configs/vitdet_mask-rcnn_vit-b-mae_lsj-100e.py"


def configure(cfg: Any, size: int, classes: int) -> tuple[list[Any], list[str]]:
    model = cfg.model
    model.type = "FasterRCNN"
    model.roi_head.pop("mask_head")
    model.roi_head.pop("mask_roi_extractor")
    model.roi_head.bbox_head.num_classes = classes
    model.test_cfg.rcnn.max_per_img = 100
    model.test_cfg.rcnn.score_thr = 0.0
    model.backbone.img_size = size
    cfg.optim_wrapper.type = "OptimWrapper"
    return square_pipeline(cfg, size), [
        "fixed square resize",
        "iteration budget at fixed learning rate",
        "bounding boxes only; mask branch removed",
    ]


if __name__ == "__main__":
    run(configure, RECIPE, project_module="projects.ViTDet.vitdet")
