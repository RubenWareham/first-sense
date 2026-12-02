"""Shared standalone runner for fixed MMDetection recipes."""

import copy
import hashlib
import importlib
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from checkpoints import worker_lock  # type: ignore[import-not-found]
from detection import (  # type: ignore[import-not-found]
    dataset_config,
    evaluate,
    predict,
    resize_pipeline,
    train_detector,
)
from devices import record_model_device, runtime_device, runtime_precision, worker_context  # type: ignore[import-not-found]
from runtime import dependencies, disable_network_for_tests, dump  # type: ignore[import-not-found]

PROJECT_REVISION = "44ebd17b145c2372c4b700bfb9cb20dbd28ab64a"


def project_recipe(recipe: str, module: str, model_id: str) -> Path:
    source = os.environ.get("WVISION_MMDET_SOURCE")
    if not source:
        raise ValueError(f"{model_id} requires WVISION_MMDET_SOURCE pointing to MMDetection v3.3.0")
    root = Path(source).resolve(strict=True)
    git = ["git", "-C", str(root)]
    revision = subprocess.run(
        [*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    )
    clean = subprocess.run(
        [*git, "diff", "--quiet", "HEAD", "--", "configs", Path(recipe).parents[1].as_posix()],
        check=False,
    )
    if revision.stdout.strip() != PROJECT_REVISION or clean.returncode:
        raise ValueError(f"{model_id} requires the verified MMDetection v3.3.0 project sources")
    sys.path.insert(0, str(root))
    importlib.import_module(module)
    return root / recipe


Configure = Callable[[Any, int, int], tuple[list[Any], list[str]]]


def square_pipeline(cfg: Any, size: int) -> list[Any]:
    for transform in cfg.test_pipeline:
        if transform["type"] == "Resize":
            transform["keep_ratio"] = False
        elif transform["type"] == "LoadAnnotations":
            transform["with_mask"] = False
    return [
        cfg.train_pipeline[0],
        dict(type="LoadAnnotations", with_bbox=True),
        dict(type="Resize", scale=(size, size), keep_ratio=False),
        dict(type="RandomFlip", prob=0.5),
        dict(type="PackDetInputs"),
    ]


def train(
    request: dict[str, Any],
    directory: Path,
    device: str,
    recipe: Path,
    reference: str,
    configure: Configure,
    *,
    project: bool,
    default_lr: float | None,
) -> dict[str, Any]:
    from mmengine.config import Config
    from mmengine.runner import Runner

    cfg = Config.fromfile(str(recipe))
    settings, data, classes = request["config"], request["data"], request["classes"]
    size, max_iters = settings["imgsz"], settings["max_iters"]
    interval = min(settings["checkpoint_interval"], max_iters)
    cfg.model.backbone.init_cfg = None
    pipeline, changes = configure(cfg, size, len(classes))
    if project:
        cfg.model.data_preprocessor.batch_augments = None
        cfg.visualizer.vis_backends = [dict(type="LocalVisBackend")]
    resize_pipeline(pipeline, size)
    resize_pipeline(cfg.test_pipeline, size)
    cfg.train_dataloader = dict(
        batch_size=settings["batch"],
        num_workers=0,
        sampler=dict(type="InfiniteSampler", shuffle=True),
        dataset=dataset_config(data["train_labeled"], classes, pipeline),
    )
    validation = dataset_config(data["val"], classes, cfg.test_pipeline)
    validation["test_mode"] = True
    cfg.val_dataloader = dict(
        batch_size=1,
        num_workers=0,
        sampler=dict(type="DefaultSampler", shuffle=False),
        dataset=validation,
    )
    cfg.test_dataloader = copy.deepcopy(cfg.val_dataloader)
    cfg.val_evaluator = dict(type="CocoMetric", ann_file=data["val"], metric="bbox")
    cfg.test_evaluator = copy.deepcopy(cfg.val_evaluator)
    cfg.train_cfg = dict(type="IterBasedTrainLoop", max_iters=max_iters, val_interval=interval)
    cfg.param_scheduler = []
    cfg.custom_hooks = []
    cfg.auto_scale_lr = dict(enable=False)
    baseline_lr = cfg.optim_wrapper.optimizer.lr if default_lr is None else default_lr
    cfg.optim_wrapper.optimizer.lr = settings["backend_options"].get("lr", baseline_lr)
    cfg.default_hooks.checkpoint = dict(
        type="CheckpointHook",
        by_epoch=False,
        interval=interval,
        save_best="coco/bbox_mAP",
        rule="greater",
        max_keep_ckpts=1,
        save_optimizer=False,
    )
    cfg.default_hooks.logger.interval = 1
    cfg.env_cfg.mp_cfg = dict(mp_start_method="spawn", opencv_num_threads=0)
    cfg.randomness = dict(seed=settings["seed"], deterministic=True)
    cfg.launcher = "none"
    cfg.work_dir = str(directory / "upstream")
    cfg.load_from = None
    cfg.resume = False
    cfg.wvision_imgsz = size
    dump(directory / "resolved-mmdet.json", cfg.to_dict())
    dump(
        directory / "model-source.json",
        {
            "backend": "mmdet",
            "release": "v3.3.0",
            "model": request["model_id"],
            "recipe": reference,
            **({"source_revision": PROJECT_REVISION} if project else {}),
            "recipe_sha256": hashlib.sha256(recipe.read_bytes()).hexdigest(),
            "initialization": "random",
            "learning": "supervised",
            "recipe_changes": changes,
        },
    )
    runner = Runner.from_cfg(cfg)
    record_model_device(runner.model, device, directory)
    result: dict[str, Any] = train_detector(runner, directory, device, max_iters)
    return result


def main(
    configure: Configure,
    reference_for: Callable[[str], str],
    project_module: str | None,
    default_lr: float | None,
    filter_scores: bool,
) -> None:
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    operation = request.get("operation")
    if request.get("schema_version") != 1 or operation not in {"train", "val", "test", "predict"}:
        raise ValueError("Unsupported MMDetection recipe worker request")
    directory, device = worker_context(request)
    disable_network_for_tests()
    dependencies(directory)
    runtime_device(device, directory)
    runtime_precision("fp32", directory)
    import mmdet
    import torch
    from mmdet.utils import register_all_modules

    torch.set_num_threads(2)
    register_all_modules(init_default_scope=True)
    model_id = request["model_id"]
    reference = reference_for(model_id)
    recipe = (
        project_recipe(reference, project_module, model_id)
        if project_module
        else Path(mmdet.__file__).parent / ".mim/configs" / reference
    )
    if operation == "train":
        result = train(
            request,
            directory,
            device,
            recipe,
            reference,
            configure,
            project=project_module is not None,
            default_lr=default_lr,
        )
    elif operation == "predict":
        result = predict(request, directory, filter_scores=filter_scores)
    else:
        result = evaluate(request, directory)
    dump(Path(sys.argv[2]), {"schema_version": 1, **result})


def run(
    configure: Configure,
    reference: str | Callable[[str], str],
    *,
    project_module: str | None = None,
    default_lr: float | None = None,
    filter_scores: bool = False,
) -> None:
    reference_for = (lambda model_id: reference) if isinstance(reference, str) else reference
    with worker_lock(Path(sys.argv[1])):
        main(configure, reference_for, project_module, default_lr, filter_scores)
