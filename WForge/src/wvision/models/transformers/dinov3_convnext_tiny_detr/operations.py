"""DINOv3 backbone initialization and export through the DETR worker."""

import inspect
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "adapters/shared"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "adapters/transformers"))
from detr_worker import restore, run  # type: ignore[import-not-found]
from devices import record_model_device  # type: ignore[import-not-found]
from runtime import digest, dump  # type: ignore[import-not-found]


def build_model(request: dict[str, Any], directory: Path) -> Any:
    import torch
    from transformers import (
        DetrConfig,
        DetrForObjectDetection,
        DINOv3ConvNextBackbone,
        DINOv3ConvNextConfig,
    )

    source = request.get("backbone")
    if source:
        root = Path(source["directory"])
        for name, expected in source["files"].items():
            if digest(root / name) != expected:
                raise ValueError(f"Backbone source changed after preflight: {name}")
        # The pinned AutoBackbone.from_pretrained probes Hub repo_exists even for local paths.
        # The concrete upstream class avoids that lookup without patching upstream code.
        backbone, loading = DINOv3ConvNextBackbone.from_pretrained(
            str(root),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            out_features=["stage4"],
            output_loading_info=True,
        )
        # A representation model has a final pooling norm which a dense backbone does not use.
        allowed_unused = {"layer_norm.weight", "layer_norm.bias"}
        if (
            loading.get("missing_keys")
            or loading.get("mismatched_keys")
            or set(loading.get("unexpected_keys", [])) - allowed_unused
        ):
            raise ValueError(f"Incomplete/incompatible DINOv3 backbone checkpoint: {loading}")
        config = backbone.config
    else:
        config = DINOv3ConvNextConfig(out_features=["stage4"])
        backbone = None
    classes = dict(enumerate(request["classes"]))
    cfg = DetrConfig(
        backbone_config=config,
        num_labels=len(classes),
        id2label=classes,
        label2id={name: key for key, name in classes.items()},
    )
    model = DetrForObjectDetection(cfg)
    if backbone is not None:
        assert source is not None
        # The upstream DETR feature wrapper preserves masks and positional encoding.
        target = model.model.backbone.model
        expected = target.state_dict()
        weights = backbone.state_dict()
        if set(expected) != set(weights) or any(
            expected[k].shape != weights[k].shape for k in expected
        ):
            raise ValueError("Backbone state does not match the configured DETR feature extractor")
        target.load_state_dict(weights, strict=True)
        if not all(torch.equal(v, weights[k]) for k, v in target.state_dict().items()):
            raise RuntimeError("Backbone tensor verification failed")
        dump(
            directory / "transfer.json",
            {
                "tensor_count": len(weights),
                "all_keys_and_shapes_match": True,
                "all_loaded_tensors_equal": True,
                "source_files": source["files"],
                "upstream_loading_info": {
                    key: sorted(loading.get(key, []))
                    for key in ("missing_keys", "unexpected_keys", "mismatched_keys")
                },
            },
        )
    if request["config"]["freeze_backbone"]:
        model.model.freeze_backbone()
    else:
        model.model.unfreeze_backbone()
    # Persist the complete upstream configuration; inference never executes Python config.
    dump(directory / "resolved-transformers.json", model.config.to_dict())
    dump(
        directory / "model-source.json",
        {
            "backend": "transformers",
            "version": "5.22.2",
            "repository": "https://github.com/huggingface/transformers",
            "release": "v5.22.2",
            "upstream_source_sha256": {
                "detr": digest(Path(inspect.getfile(DetrForObjectDetection))),
                "dinov3_convnext": digest(Path(inspect.getfile(DINOv3ConvNextBackbone))),
            },
            "detector": "DetrForObjectDetection",
            "backbone": "DINOv3ConvNextBackbone",
            "variant": "tiny",
            "backbone_source": source,
            "initialization": "user-provided local backbone; random detection head"
            if source
            else "random",
            "supervision": "supervised downstream detection; see source supervision separately",
            "official_pretrained_verification": False,
            "weights_downloaded": False,
            "freeze_backbone": request["config"]["freeze_backbone"],
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "augmentation": "square resize; ImageNet RGB normalization; no random augmentation",
            "selection": "minimum checkpoint-interval validation loss via upstream Trainer",
        },
    )
    return model


def export(request: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Export upstream forward outputs and verify them using ONNX Runtime on CPU."""
    try:
        import numpy as np
        import onnx
        import onnxruntime as ort
        import torch
    except ImportError as error:
        raise RuntimeError(
            "Install onnx==1.17.0 and onnxruntime==1.20.1 in the DINOv3 backend"
        ) from error

    model = restore(request).float().eval()
    size = request["imgsz"]

    class Outputs(torch.nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.detector = model

        def forward(self, pixel_values: Any, pixel_mask: Any) -> Any:
            values = self.detector(
                pixel_values=pixel_values, pixel_mask=pixel_mask, return_dict=True
            )
            return values.logits, values.pred_boxes

    wrapper = Outputs().eval()
    pixels = torch.zeros((1, 3, size, size), dtype=torch.float32)
    mask = torch.ones((1, size, size), dtype=torch.int64)
    target = directory / "model.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            (pixels, mask),
            str(target),
            opset_version=17,
            dynamo=False,
            input_names=["pixel_values", "pixel_mask"],
            output_names=["logits", "pred_boxes"],
        )
    onnx.checker.check_model(onnx.load(str(target)))
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    errors = {"logits": 0.0, "pred_boxes": 0.0}
    for sample in (pixels, torch.linspace(-1, 1, 3 * size * size).reshape(1, 3, size, size)):
        with torch.inference_mode():
            native = wrapper(sample, mask)
        feeds = {"pixel_values": sample.numpy(), "pixel_mask": mask.numpy()}
        actual = session.run(None, {item.name: feeds[item.name] for item in session.get_inputs()})
        for name, expected, observed in zip(errors, native, actual, strict=True):
            reference = expected.cpu().numpy()
            if not np.isfinite(observed).all():
                raise ValueError("DINOv3 export produced non-finite values")
            np.testing.assert_allclose(observed, reference, rtol=1e-3, atol=1e-4)
            errors[name] = max(errors[name], float(np.max(np.abs(observed - reference))))
    dump(
        directory / "export.json",
        {
            "schema_version": 1,
            "format": "onnx",
            "model": target.name,
            "sha256": digest(target),
            "source_checkpoint_sha256": digest(Path(request["checkpoint"])),
            "classes": model.config.id2label,
            "precision": "fp32",
            "opset": 17,
            "inputs": [
                {"name": item.name, "shape": item.shape, "type": item.type}
                for item in session.get_inputs()
            ],
            "preprocessing": {
                "resize": [size, size],
                "preserve_aspect_ratio": False,
                "resampling": "PIL bilinear",
                "layout": "NCHW RGB",
                "rescale": 1 / 255,
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
                "pixel_mask": "int64 ones; fixed square input",
            },
            "outputs": {
                "logits": "batch, queries, classes+1; final class is no-object",
                "pred_boxes": "batch, queries, normalized cxcywh",
                "postprocessing": "softmax logits over classes+1; discard final no-object column; "
                "select maximum foreground score/class per query; convert cxcywh to xyxy "
                "and scale to original image dimensions; clip to bounds; "
                "threshold and sort by score",
                "nms_included": False,
            },
            "verification": {
                "runtime": "onnxruntime CPUExecutionProvider",
                "samples": 2,
                "rtol": 1e-3,
                "atol": 1e-4,
                "max_absolute_error": errors,
            },
        },
    )
    record_model_device(model, "cpu", directory)
    return {"model": str(target)}


if __name__ == "__main__":
    run(build_model, export)
