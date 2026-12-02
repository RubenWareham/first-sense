"""RTMDet upstream recipe and model-specific configuration."""

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "adapters/shared"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "adapters/openmmlab"))
from mmdet_recipe_worker import run  # type: ignore[import-not-found]

RECIPES = {
    f"mmdetection/rtmdet-{size}": f"rtmdet/rtmdet_{size}_8xb32-300e_coco.py"
    for size in ("tiny", "s", "m", "l", "x")
}


def configure(cfg: Any, size: int, classes: int) -> tuple[list[Any], list[str]]:
    cfg.model.bbox_head.num_classes = classes
    cfg.model.test_cfg.max_per_img = 100
    for part in (cfg.model.backbone, cfg.model.neck, cfg.model.bbox_head):
        part.norm_cfg = dict(type="BN")
    pipeline = cfg.train_pipeline_stage2
    for transform in pipeline:
        if transform["type"] == "RandomResize":
            transform["ratio_range"] = (1.0, 1.0)
        elif transform["type"] == "RandomCrop":
            transform["allow_negative_crop"] = True
    return pipeline, [
        "single-device batch normalization",
        "fixed-scale stage-two transforms",
        "iteration budget at fixed learning rate",
        "no EMA or pipeline switching",
    ]


if __name__ == "__main__":
    run(configure, RECIPES.__getitem__, default_lr=0.004)
