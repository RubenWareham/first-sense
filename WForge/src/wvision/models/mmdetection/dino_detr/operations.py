"""DINO-DETR upstream recipe and model-specific configuration."""

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "adapters/shared"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "adapters/openmmlab"))
from mmdet_recipe_worker import run, square_pipeline  # type: ignore[import-not-found]

RECIPE = "dino/dino-4scale_r50_8xb2-12e_coco.py"


def configure(cfg: Any, size: int, classes: int) -> tuple[list[Any], list[str]]:
    cfg.model.bbox_head.num_classes = classes
    cfg.model.test_cfg.max_per_img = 100
    # Square inputs keep all 900 encoder matching queries valid for narrow images.
    return square_pipeline(cfg, size), [
        "fixed square resize",
        "iteration budget at fixed learning rate",
    ]


if __name__ == "__main__":
    run(configure, RECIPE, filter_scores=True)
