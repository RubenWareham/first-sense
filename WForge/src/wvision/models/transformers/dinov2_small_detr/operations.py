"""DINOv2 ViT-S/14 backbone construction through the DETR worker."""

import inspect
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "adapters/shared"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "adapters/transformers"))
from detr_worker import run  # type: ignore[import-not-found]
from runtime import digest, dump  # type: ignore[import-not-found]


def build_model(request: dict[str, Any], directory: Path) -> Any:
    from transformers import DetrConfig, DetrForObjectDetection, Dinov2Backbone, Dinov2Config

    backbone = Dinov2Config(
        hidden_size=384, num_attention_heads=6, out_features=["stage12"], apply_layernorm=True
    )
    classes = dict(enumerate(request["classes"]))
    config = DetrConfig(
        backbone_config=backbone,
        num_labels=len(classes),
        id2label=classes,
        label2id={name: key for key, name in classes.items()},
    )
    model = DetrForObjectDetection(config)
    model.model.unfreeze_backbone()
    dump(directory / "resolved-transformers.json", model.config.to_dict())
    parameters = sum(parameter.numel() for parameter in model.parameters())
    dump(
        directory / "model-source.json",
        {
            "backend": "transformers",
            "version": "5.22.2",
            "repository": "https://github.com/huggingface/transformers",
            "release": "v5.22.2",
            "upstream_source_sha256": {
                "detr": digest(Path(inspect.getfile(DetrForObjectDetection))),
                "dinov2": digest(Path(inspect.getfile(Dinov2Backbone))),
            },
            "detector": "DetrForObjectDetection",
            "backbone": "Dinov2Backbone",
            "variant": "small",
            "backbone_source": None,
            "initialization": "random",
            "supervision": "supervised downstream detection; see source supervision separately",
            "official_pretrained_verification": False,
            "weights_downloaded": False,
            "freeze_backbone": False,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "parameter_count": parameters,
            "augmentation": "square resize; ImageNet RGB normalization; no random augmentation",
            "selection": "minimum checkpoint-interval validation loss via upstream Trainer",
        },
    )
    return model


if __name__ == "__main__":
    run(build_model)
