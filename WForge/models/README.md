# Model configs

Select a registered model and its training defaults with one readable YAML file:

```python
from wvision import Vision

model = Vision("models/detection/yolo11n/smoke.yaml")
run = model.train("datasets/examples/tiny-detection.yaml")
```

CLI equivalent:

```text
wvision train --model models/detection/yolo11n/smoke.yaml --data datasets/examples/tiny-detection.yaml
```

Prepare the example dataset explicitly using the [dataset catalog](../datasets/README.md). Paths are relative to the working directory when selecting a model file; its content contains no dataset or machine-specific paths. `Vision(Path(...))` also works. Registered IDs such as `Vision("ultralytics/yolo11n")` remain supported.

## Python model code versus YAML profiles

This directory holds reusable YAML documents. Every registered integration
has its Python code under `src/wvision/models/<framework>/<model>/`.
For example, YOLO11's Python integration lives
separately in [`src/wvision/models/ultralytics/yolo11/`](../src/wvision/models/ultralytics/yolo11/):
`adapter.py` connects the public workflow, `config.py` validates settings, and
`operations.py` invokes existing upstream training/evaluation/prediction. Shared
Ultralytics runtime utilities remain under `src/wvision/adapters/ultralytics/`.
The existing YAML paths and `Vision("ultralytics/yolo11n")` remain unchanged.

## Catalog

| Model | Configs | Purpose |
| --- | --- | --- |
| YOLO11 detection | Smoke profiles for [n](detection/yolo11n/smoke.yaml), [s](detection/yolo11s/smoke.yaml), [m](detection/yolo11m/smoke.yaml), [l](detection/yolo11l/smoke.yaml), [x](detection/yolo11x/smoke.yaml) | One-epoch execution check. See also [YOLO11n supervised defaults](detection/yolo11n/supervised.yaml). |
| Additional YOLO and RT-DETR | [YOLOv8n](detection/yolov8n/smoke.yaml), [YOLOv10n](detection/yolov10n/smoke.yaml), [YOLO12n](detection/yolo12n/smoke.yaml), [YOLO26n](detection/yolo26n/smoke.yaml), [YOLO-NAS-S](detection/yolo-nas-s/smoke.yaml), [RT-DETR-L](detection/rtdetr-l/smoke.yaml) | Supervised detection with [per-model setup](../docs/DETECTORS.md) |
| DINO-DETR, DINOv2 + DETR, EfficientDet, and ViTDet | [DINO R50](detection/dino-r50/smoke.yaml), [DINOv2-S](detection/dinov2-small-detr/smoke.yaml), [EfficientDet D0](detection/efficientdet-d0/smoke.yaml), [ViTDet-B](detection/vitdet-b/smoke.yaml) | Supervised detection with [isolated backends](../docs/DETECTORS.md) |
| YOLO11 pose | Smoke profiles for [n](pose/yolo11n-pose/smoke.yaml), [s](pose/yolo11s-pose/smoke.yaml), [m](pose/yolo11m-pose/smoke.yaml), [l](pose/yolo11l-pose/smoke.yaml), [x](pose/yolo11x-pose/smoke.yaml) | Supervised pose with the dataset's skeleton |
| RTMPose | Smoke profiles for [t](pose/rtmpose-t/smoke.yaml), [s](pose/rtmpose-s/smoke.yaml), [m](pose/rtmpose-m/smoke.yaml), [l](pose/rtmpose-l/smoke.yaml), [x](pose/rtmpose-x/smoke.yaml) | Top-down COCO-17 or Halpe-26 pose |
| RTMDet | Smoke profiles for [tiny](detection/rtmdet-tiny/smoke.yaml), [s](detection/rtmdet-s/smoke.yaml), [m](detection/rtmdet-m/smoke.yaml), [l](detection/rtmdet-l/smoke.yaml), [x](detection/rtmdet-x/smoke.yaml) | Supervised bounding-box detection |
| Faster R-CNN R50-FPN | [supervised](detection/faster-rcnn-r50/supervised.yaml), [supervised smoke](detection/faster-rcnn-r50/supervised-smoke.yaml) | Existing supervised detector |
| Soft Teacher / Faster R-CNN | [semi-supervised](detection/faster-rcnn-r50/soft-teacher.yaml), [smoke](detection/faster-rcnn-r50/soft-teacher-smoke.yaml), [PyTorch-style smoke](detection/faster-rcnn-r50/soft-teacher-pytorch-smoke.yaml) | Existing labeled/unlabeled method; optional checked detector/backbone initialization |
| Faster R-CNN / SimSiam transfer | [transfer smoke](detection/faster-rcnn-r50/transfer-smoke.yaml) | Supply a completed SimSiam run through `pretraining_run` |
| DINOv3 ConvNeXt Tiny / DETR | [frozen backbone](detection/dinov3-convnext-tiny-detr/frozen-backbone.yaml), [fine-tune](detection/dinov3-convnext-tiny-detr/fine-tune.yaml), [random smoke](detection/dinov3-convnext-tiny-detr/smoke.yaml) | Local backbone initialization or explicit random execution check |
| Transformers DETR family | [CPU smoke](detection/transformers-detr/smoke.yaml) | Randomly initialized `dinov2-small` or `dinov3-convnext-tiny` through one profile |
| SimSiam R50 | [pretrain](representation/simsiam-r50/pretrain.yaml), [smoke](representation/simsiam-r50/smoke.yaml) | Existing image-only representation pretraining |

Profiles describe intent:

- `smoke`: small execution checks. Low Soft Teacher thresholds deliberately exercise unlabeled losses and are not accuracy recommendations.
- `baseline`: starting defaults for the implemented adapter. Longer schedules have not been benchmarked on your dataset.
- `local_weights`: requires an explicit local backbone argument. Official pretrained DINOv3 verification remains pending.

None of these profiles is labeled state of the art or benchmark-tuned. Upstream references identify the existing implementation; WVision's CPU schedules and other adaptations remain documented in the backend guides. There is no fallback from unsupported methods or missing weights to another model or learning mode.

## Schema and precedence

```yaml
schema_version: 1
model: ultralytics/yolo11n
task: detect
profile: smoke
description: One-epoch execution check, not an accuracy recipe.
upstream:
  repository: https://github.com/ultralytics/ultralytics
  version: 8.3.4
  reference: cfg/models/11/yolo11.yaml
  license: AGPL-3.0 or upstream enterprise terms
training:
  epochs: 1
  imgsz: 128
  batch: 2
  backend_options:
    mosaic: 0.0
```

An exact-model profile uses an exact registered ID in `model` and a matching `task`. `training` uses that adapter's existing validated settings. Metadata references are recorded, not downloaded or executed. Imports remain independent of optional ML packages. Runtime adapter/version checks remain authoritative; descriptive metadata cannot select code or change the backend.

Resolution order: adapter defaults, model-file `training`, explicit call/CLI overrides. Each field replaces its earlier value. `backend_options` is replaced as a whole mapping. Shared profiles live only in this catalog; flat settings overlays are not accepted.

```python
model = Vision("models/detection/yolo11n/supervised.yaml")
run = model.train("datasets/my-dataset.yaml", epochs=50, batch=4)
```

Construction validates the document and adapter defaults without loading a model. Changes to the source YAML after construction are rejected before training; construct a new `Vision` instance to use edited defaults. Training saves `model-definition.json` with the source path, SHA-256, and parsed document. `run.json` also records it alongside the actual resolved settings. `Vision.from_run` uses the recorded model ID, checkpoint, and resolved settings and does not need the original YAML to remain present.

Datasets, checkpoints, backbone directories, output locations, and backend interpreters are explicit separate inputs. Initialization uses `checkpoint`, `pretraining_run`, `detector_run`, or `backbone_weights`, subject to each adapter's explicit rules; choose at most one. See [weight compatibility](../docs/WEIGHT_COMPATIBILITY.md). They are not embedded in shared model configs. Class counts and names come from the dataset manifest. No arbitrary config inheritance or executable YAML is supported.

## Select a DETR backbone

Use the [isolated Transformers interpreter](../docs/DINOV3.md#independent-backend-environment) for both DETR variants. Discover their exact IDs, capabilities, and initialization requirements without starting a backend.

```text
wvision models --backbones --family transformers/detr
```

Python exposes the same records through `wvision.list_model_backbones(family="transformers/detr")`. The `transformers/detr` family defaults to `dinov2-small`. Its family profiles use `model: transformers/detr` with an optional top-level `backbone`. They omit `upstream` because the selected adapter records its own recipe and version. Exact-model profiles fix the architecture and keep their required upstream metadata.

Generate the [tiny example dataset](../datasets/README.md#runnable-examples) from `WForge/` before running either training example.

```powershell
python examples/make_tiny_dataset.py .wvision/tiny
```

```python
from wvision import Vision

model = Vision("models/detection/transformers-detr/smoke.yaml", backbone="dinov3-convnext-tiny")
run = model.train("datasets/examples/tiny-detection.yaml")
```

```text
wvision train --model models/detection/transformers-detr/smoke.yaml --backbone dinov3-convnext-tiny --data datasets/examples/tiny-detection.yaml
```

An explicit Python or CLI backbone overrides the family-profile choice, then the family default applies if both omit a choice. Training settings retain their usual precedence and must fit the resolved adapter. Reload and continuation use the exact model ID in the run record. Family runs also record the selected family and backbone and retain the original YAML snapshot when supplied. Use exact-model profiles for pretraining, comparisons, and experiment plans.

## Pretraining and comparisons

Representation models retain their distinct public operation:

```python
from wvision import pretrain

representation = pretrain(
    "datasets/examples/tiny-semi-supervised.yaml",
    model="models/representation/simsiam-r50/smoke.yaml",
    backend_python=".wvision/mmdet-env/Scripts/python.exe",
)
```

CLI:

```text
wvision pretrain --model models/representation/simsiam-r50/smoke.yaml --data datasets/examples/tiny-semi-supervised.yaml
wvision compare --data datasets/examples/tiny-semi-supervised.yaml --model models/detection/faster-rcnn-r50/soft-teacher-smoke.yaml
wvision compare-pretraining --data datasets/examples/tiny-semi-supervised.yaml --pretraining-run runs/pretrain-<id> --model models/detection/faster-rcnn-r50/transfer-smoke.yaml
```

Comparisons accept `model=` / `--model` with a registered ID or a model document for the expected detector. They preserve the model-definition snapshot and existing safeguards. Their supervised arms override learning mode/options explicitly; the saved resolved settings describe the actual run.

See backend setup and limits in [development](../docs/DEVELOPMENT.md), [semi-supervised detection](../docs/SEMI_SUPERVISED.md), [self-supervised pretraining](../docs/SELF_SUPERVISED.md), and [DINOv3](../docs/DINOV3.md). The [adapter strategy](../docs/MODEL_ADAPTERS.md) explains how to add a genuinely supported model before adding its configs. [Catalog verification](../docs/verification/CATALOGS.md) records actual public workflows and checks. These source-repository catalogs are not currently bundled as package resources.
