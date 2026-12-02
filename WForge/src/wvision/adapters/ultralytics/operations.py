"""Shared Ultralytics detector execution and artifact handling."""

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

from wvision.adapters.shared.checkpoints import record_checkpoint
from wvision.adapters.shared.devices import record_model_device, runtime_precision
from wvision.adapters.ultralytics.backend import BACKEND_VERSION, backend, metrics
from wvision.adapters.ultralytics.config import TrainConfig
from wvision.datasets.detection import sha256
from wvision.experiments.artifacts import write_json

SELECTION = {"metric": "0.1 * AP50 + 0.9 * AP50_95", "direction": "maximize"}
ModelLoader = Callable[[Any, Path | None], Any]


def train(
    checkpoint: Path | None,
    data: Path,
    config: TrainConfig,
    directory: Path,
    *,
    load: ModelLoader,
    model_id: str,
    scale: str,
    recipe: str,
    version: str = BACKEND_VERSION,
    rtdetr: bool = False,
    recovery: bool = False,
    resume: dict[str, Any] | None = None,
    distributed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    selected_device = distributed["execution_device"] if distributed else config.device
    upstream = Path(distributed["upstream_directory"]) if distributed else directory / "upstream"
    with backend(
        selected_device,
        directory,
        managed_distributed=bool(distributed),
        requested_device=distributed.get("requested_device") if distributed else None,
        version=version,
        rtdetr=rtdetr,
    ) as factory:
        import torch

        runtime_precision(config.precision, directory)

        if resume:
            checkpoint = Path(resume["checkpoint"])
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if state.get("optimizer") is None:
                raise ValueError("YOLO checkpoint has no optimizer state")
            # The pinned upstream resume path restores these values from its checkpoint.
            # Rebase only the owned copy, so it cannot write into the source run.
            state["train_args"].update(
                epochs=config.epochs,
                data=str(data),
                project=str(upstream.parent),
                name="upstream",
                exist_ok=False,
                save_dir=str(upstream),
            )
            torch.save(state, checkpoint)
        model = load(factory, checkpoint)

        def save_recovery(trainer: Any) -> None:
            if (
                trainer.epoch + 1
            ) % config.checkpoint_interval and trainer.epoch + 1 != config.epochs:
                return
            target = directory / "recovery.pt"
            saved = torch.load(trainer.last, map_location="cpu", weights_only=False)
            saved["wvision_scaler"] = trainer.scaler.state_dict()
            temporary = target.with_suffix(".tmp")
            torch.save(saved, temporary)
            temporary.replace(target)
            record_checkpoint(directory, target, trainer.epoch + 1, selected=trainer.best)

        if recovery:
            model.add_callback("on_model_save", save_recovery)
        if resume:
            if resume.get("selected") and (not distributed or distributed["rank"] == 0):
                weights = upstream / "weights"
                weights.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(resume["selected"]["checkpoint"], weights / "best.pt")
            model.add_callback(
                "on_train_start",
                lambda trainer: trainer.scaler.load_state_dict(state["wvision_scaler"]),
            )
        model.add_callback(
            "on_train_start",
            lambda trainer: record_model_device(trainer.model, selected_device, directory),
        )
        from ultralytics.utils import ROOT

        definition = ROOT / "cfg" / "models" / recipe
        shutil.copyfile(definition, directory / "upstream-model.yaml")
        write_json(
            directory / "model-source.json",
            {
                "backend": "ultralytics",
                "version": version,
                "repository": "https://github.com/ultralytics/ultralytics",
                "release": f"v{version}",
                "model": model_id,
                "scale": scale,
                "bundled_definition": f"cfg/models/{recipe}",
                "definition_sha256": sha256(definition),
                "initialization": "optimizer-state resume"
                if resume
                else ("user-provided local checkpoint" if checkpoint else "random"),
                "resume_source": resume,
                "pretraining_data": "retained source-run provenance"
                if resume
                else ("unknown; supplied by caller" if checkpoint else None),
                "weights_downloaded": False,
            },
        )
        # Upstream's AMP probe downloads reference weights. CUDA and AMP are
        # explicitly requested here; verify numerical behavior in backend tests.
        with patch("ultralytics.engine.trainer.check_amp", return_value=True):
            result = model.train(
                data=str(data),
                epochs=config.epochs,
                imgsz=config.imgsz,
                batch=config.batch * len(distributed["config"]["devices"])
                if distributed
                else config.batch,
                seed=config.seed,
                device=list(range(len(distributed["config"]["devices"])))
                if distributed
                else config.device,
                workers=0,
                pretrained=False,
                amp=config.precision == "fp16",
                resume=bool(resume),
                plots=False,
                save=True,
                val=True,
                deterministic=True,
                project=str(upstream.parent),
                name="upstream",
                exist_ok=False,
                **config.backend_options,
            )
        record_model_device(model.trainer.model, selected_device, directory)
        if distributed and distributed["rank"] != 0:
            return {}
        weights = Path(model.trainer.save_dir) / "weights"
        best, last = weights / "best.pt", weights / "last.pt"
        if not best.is_file() or not last.is_file():
            raise RuntimeError("Upstream training did not produce best.pt and last.pt")
        if recovery:
            record_checkpoint(directory, directory / "recovery.pt", config.epochs, selected=best)
        return {"best": best, "last": last, "metrics": metrics(result)}


def evaluate(
    checkpoint: Path,
    data: Path,
    classes: dict[int, str],
    directory: Path,
    imgsz: int,
    batch: int,
    device: str = "cpu",
    *,
    load: ModelLoader,
    version: str = BACKEND_VERSION,
    rtdetr: bool = False,
    record_protocol: Callable[[Path], None] | None = None,
) -> dict[str, float]:
    with backend(device, directory, version=version, rtdetr=rtdetr) as factory:
        model = load(factory, checkpoint)
        if model.names != classes:
            raise ValueError("Checkpoint class map does not match the evaluation dataset")
        result = model.val(
            data=str(data),
            split="val",
            device=device,
            imgsz=imgsz,
            batch=batch,
            workers=0,
            plots=False,
            save_json=False,
            half=False,
            project=str(directory),
            name="upstream",
            exist_ok=False,
            max_det=300,
        )
        record_model_device(model.model, device, directory)
        if record_protocol is not None:
            record_protocol(directory)
        return metrics(result)


def detection_fields(boxes: Any, coordinates: Any = None) -> dict[str, Any]:
    if coordinates is None:
        coordinates = boxes.xyxy
    return {
        "boxes": coordinates.cpu().tolist(),
        "scores": boxes.conf.cpu().tolist(),
        "class_ids": [int(value) for value in boxes.cls.cpu().tolist()],
    }


def predict(
    checkpoint: Path,
    source: list[str],
    directory: Path,
    imgsz: int,
    device: str = "cpu",
    *,
    load: ModelLoader,
    version: str = BACKEND_VERSION,
    rtdetr: bool = False,
    serialize: Callable[[Any], dict[str, Any]] = lambda result: detection_fields(result.boxes),
    **options: Any,
) -> int:
    count = 0
    with backend(device, directory, version=version, rtdetr=rtdetr) as factory:
        model = load(factory, checkpoint)
        with (directory / "predictions.jsonl").open("w", encoding="utf-8") as handle:
            for result in model.predict(
                source=source,
                stream=True,
                device=device,
                imgsz=imgsz,
                save=False,
                verbose=False,
                **options,
            ):
                value = {
                    "sample": str(Path(result.path).resolve()),
                    "height": int(result.orig_shape[0]),
                    "width": int(result.orig_shape[1]),
                    "coordinate_format": "absolute_pixel_xyxy",
                    "classes": result.names,
                }
                value.update(serialize(result))
                handle.write(json.dumps(value, allow_nan=False) + "\n")
                count += 1
        record_model_device(model.predictor.model, device, directory)
    return count
