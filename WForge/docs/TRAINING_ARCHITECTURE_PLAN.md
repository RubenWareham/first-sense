# WForge training architecture plan

Keep `wvision` as the entry point. The catalog filters and shared training preflight are already in the checkout. The first backbone selector covers two existing DETR registrations. The representation and classification work packages retain their own milestone gates.

## What the repository shows

| Area | Finding | Design consequence |
| --- | --- | --- |
| Model selection | The registry currently lists 22 detectors, 10 pose models and one representation model. It already resolves detector and pose factories lazily and checks exact learning, operation and device tuples. | Extend the existing catalog. A new size of an existing family should usually need only a registration, profile and evidence. [Registry](../src/wvision/core/registry.py) · [Adapter contracts](../src/wvision/adapters/base.py) |
| Methods | Faster R-CNN already runs supervised training and upstream Soft Teacher through one adapter. `Vision.train` gets required splits and checkpoint selection from that adapter's workflow. The SimSiam entry has no factory, and shared `pretrain` imports its config, interpreter and worker directly. | Reuse the split contract and add representation dispatch while preserving each workflow's checkpoint selection. [Training facade](../src/wvision/api.py) · [Pretraining](../src/wvision/training/pretraining.py) |
| Experiment setup | Direct training and experiment planning already share settings, capability and initialization-request validation. The planner still passes a model reference to a separate worker, which constructs `Vision` again. | Reuse preflight and pin the resolved model identity across that boundary when adding family selection. [Experiment planner](../src/wvision/experiments/comparison.py) · [Training preflight](../src/wvision/training/request.py) · [Experiment worker](../src/wvision/experiments/worker.py) |
| Task boundaries | The dataset loader accepts detection and pose. Their shared context includes boxes and skeletons. Experiment comparison explicitly uses COCO bounding-box validation. | Reuse split integrity, artifact handling and the public workflow for classification. Give classification its own label, prediction and metric semantics. [Dataset loader](../src/wvision/datasets/detection.py) · [M5 milestone](MILESTONES.md#m5--image-classification) |

## Interface to preserve and improve

Today a user can choose a model ID or YAML profile, pass a dataset to `Vision.train`, then use `val`, `test`, `predict` or `Vision.from_run`. A Soft Teacher profile already selects the method. Representation learning has its own `pretrain(data, model=...)` entry point and returns a checkpoint for compatible downstream training. Keep these calls, CLI verbs, result types and schema-1 runs usable across the changes.

The existing catalog answers “what can I run with my data?” For example, `wvision models --task detect --learning semi_supervised --operation train --device cpu` and `list_models(task="detect", learning="semi_supervised", operation="train", device="cpu")` both return Faster R-CNN. The [Soft Teacher profile](../models/detection/faster-rcnn-r50/soft-teacher-smoke.yaml) supplies its training defaults. A user can override the upstream budget in its native unit, such as `max_iters` here or `epochs` for YOLO.

## Work packages

### 1. Filter the existing catalog

**Implemented foundation.** `list_models` and `wvision models` accept task, learning, operation and device filters. All capability filters match the same capability tuple, with device-family normalization. Preserve the existing Python return type, ordering and CLI JSON shape. The catalog loads without constructing an adapter or requiring a backend interpreter.

**Acceptance:** Python and CLI agree on the Soft Teacher query, on SimSiam for self-supervised pretraining, and on an empty result for semi-supervised pose. A mixed-tuple test rejects a match assembled from two different capabilities. Extend the framework-free import and CLI checks in [test_registry.py](../tests/test_registry.py).

### 2. Share training request validation

**Implemented foundation.** `Vision.train` and experiment planning share `validate_training_request` for settings, exact capability, initialization-request shape and explicit checkpoint file and suffix checks. The adapter's training workflow supplies required splits and checkpoint selection. Supervised training needs labeled train and validation. Soft Teacher additionally needs unlabeled train. Preserve settings precedence, including whole-field replacement of `backend_options` and the existing dotted grid overrides, along with manifest-wide leakage checks. Artifact hashes, dataset-dependent transfer checks and backend execution retain their execution-time validation.

**Acceptance:** a profile with grid overrides produces the same resolved training config as the equivalent direct call. An invalid final grid entry prevents the first job from launching. Verify missing unlabeled data fails for Soft Teacher, ordinary supervised training still works without it, and existing-run experiment entries still skip training. Extend [model-config](../tests/test_model_config.py), [operations](../tests/test_operations.py) and [semi-supervised](../tests/test_semi_core.py) coverage where these cases are missing.

### 3. Dispatch representation pretraining through the registry

**Owner:** representation agent. Add a reviewed representation factory alongside the existing vision factory mechanism. Check the representation task explicitly in `Vision` so the existing `pretrain()` guidance still applies after SimSiam gains a factory. Move SimSiam-specific resolution, interpreter selection, batch constraints and worker invocation behind its existing model-owned adapter. Keep public `pretrain`, unlabeled-only staging, run lifecycle and normalized `PretrainResult` in the shared workflow. Keep SimSiam's default ID and final-iteration selection explicit.

**Acceptance:** a test-only second registration exercises dispatch. Core imports stay framework-free, the default still selects SimSiam, and `pretrain` rejects detector IDs. The real SimSiam smoke run stages only unlabeled images and records final-iteration selection. Resume a schema-1 run with valid recovery state, including an interrupted run, and verify checked backbone transfer to Faster R-CNN. Keep the existing diagnostic for older runs that predate recovery. Exercise [pretraining core](../tests/test_pretraining_core.py), [upstream pretraining](../tests/test_pretraining_integration.py), [training recovery integration](../tests/test_training_operations_integration.py) and [initialized semi-supervised transfer](../tests/test_initialized_semi_integration.py) in the appropriate environments.

### 4. Deliver one supervised classifier through the public workflow

**Owner:** classification agent. **Dependencies:** the existing catalog and preflight foundations, and M4 as specified in M5. Start with one single-label image classifier in an existing backend. An Ultralytics nano classifier is a candidate. First verify the exact bundled upstream recipe, installed version, initialization path and terms in its pinned environment. Record that choice before adding an ID or profile.

Implement one end-to-end slice: an explicit class-ID map, exactly one class label per labeled image, split and group isolation, a CPU smoke profile, training and reload, validation-based checkpoint selection, held-out test evaluation, and predictions containing class IDs and defined scores. Document top-1 accuracy and score semantics. Reuse shared sample identity and run lifecycle. Introduce a classifier-specific contract only where the current protocol requires boxes, skeletons or detection metrics. Preserve existing detection fingerprints and on-disk runs.

**Acceptance:** a tiny owned multiclass fixture completes train, reload, val, test and predict via Python, and the same profile works through the CLI. Class IDs stay stable when a held-out split omits a class. Invalid labels and cross-split duplicate images fail at preflight. Existing detection and pose regressions pass. Reject classification in COCO bbox evaluation and experiments. Reject optional bundle, optimizer resume and export requests before staging until the classifier has separately verified support for each. Publish the exact CPU execution evidence with the profile before marking M5 support.

### 5. Add the next learning method one verified pairing at a time

**Owner:** method integration agent. **Dependencies:** package 4 for classification methods, package 3 for a second representation method. Take M5's next step by selecting one upstream semi-supervised or self-supervised classification recipe that fits the verified classifier or has a documented transfer path. Before coding, identify its inputs, compatible model, upstream entry point, checkpoint selection, reference baseline and evaluation protocol. If none qualifies, leave the catalog unchanged and record the missing evidence.

Use the model profile to choose the recipe. When two implemented recipes share a model and learning mode, add an explicit method selector with the current recipe as the backward-compatible default. Persist the resolved method in run metadata and surface it in discovery. Keep weight initialization and optimizer-state resume as separate choices. For later requests, apply the same analysis to distillation (teacher checkpoint and student), pseudo-labeling (derived training labels and provenance), or active learning (sample selection and human annotation between runs). These workflows have different inputs and outputs, so each earns its own interface through a working integration.

**Acceptance:** one real upstream run and its appropriate baseline use the same held-out split and declared label budget. Record source supervision, extra compute and checkpoint provenance. Reject unsupported model/method pairs before staging. For fully unsupervised detection, the existing [semantic mapping and evaluation gate](UNSUPERVISED_ASSESSMENT.md) still applies.

## Optional backbone selection and advanced training

The selector covers the two registered Transformers DETR recipes. A backbone extracts image features for a task head. The existing beginner path continues to select YOLO11n through `Vision()` or `wvision train --data datasets/my-dataset.yaml`.

```python
from wvision import Vision

run = Vision().train("datasets/my-dataset.yaml")
```

The `transformers/detr` family defaults to DINOv2-Small. This example selects DINOv3 ConvNeXt Tiny and trains its randomly initialized backbone. The selector belongs at model construction. Set up the isolated Transformers interpreter and `WVISION_TRANSFORMERS_PYTHON`, and use an existing dataset manifest or generate a tiny one. Evaluation and prediction use the selected architecture from the completed run. [Transformers setup](DINOV3.md) · [Tiny dataset generator](../examples/make_tiny_dataset.py)

```python
model = Vision("transformers/detr", backbone="dinov3-convnext-tiny")
run = model.train(
    "datasets/my-dataset.yaml",
    max_iters=1,
    imgsz=224,
    batch=1,
    initialization="random",
    freeze_backbone=False,
)
```

Use `wvision train --model transformers/detr --backbone dinov2-small --data datasets/my-dataset.yaml --max-iters 1`. The profile below supplies random initialization and freezing settings through YAML and can select either backbone. [CLI](../src/wvision/cli.py)

### Where to put the choice

Use a model profile for a recipe that will be rerun or shared. A family profile uses the registered family ID in `model`, an optional top-level `backbone`, and the existing schema-1 `task`, `profile`, `description` and `training` fields. Family profiles omit `upstream` because model-owned metadata describes the selected recipe. Exact profiles still require their existing upstream metadata. The shared smoke profile uses settings that fit both DETR variants. [Runnable family profile](../models/detection/transformers-detr/smoke.yaml)

```yaml
schema_version: 1
model: transformers/detr
backbone: dinov2-small
task: detect
profile: smoke
description: One CPU iteration of the selected DETR recipe with random initialization.
training:
  initialization: random
  freeze_backbone: false
  max_iters: 1
  imgsz: 224
  batch: 1
```

Train from the profile with `Vision("training.yaml").train(data)` or `wvision train --model training.yaml --data datasets/my-dataset.yaml`. The constructor keyword or CLI flag takes precedence over the YAML backbone, which takes precedence over the family default. Omit an unset flag so the profile choice applies. After resolving the variant, layer profile training settings over its adapter defaults, then apply explicit training overrides. Validate profile settings at construction and the merged training request before dataset staging. Keep profile values when switching variants and explain which settings or initialization inputs the selected recipe rejects. A misplaced `training.backbone` or `train(..., backbone=...)` should point users to the model selector. [Profile loader](../src/wvision/core/model_config.py) · [Training preflight](../src/wvision/training/request.py)

### Discover which models allow a switch

Use `wvision models --backbones` as an opt-in catalog and `wvision models --backbones --family transformers/detr` for family detail. The matching Python query is `list_model_backbones(family="transformers/detr")`. Omitting `family` returns the overview. Each variant row shows its exact ID, family and backbone labels, default marker, capability tuples and initialization limits. Registrations outside selectable families are fixed. Apply the existing task, learning, operation and device filters with the same tuple semantics. Filtering changes visible rows while the configured default stays fixed. Existing `list_models()` results and `wvision models` JSON retain their fields and order. [Catalog](../src/wvision/core/registry.py) · [CLI serialization](../src/wvision/cli.py)

| Model or proposed family | Backbone discovery |
| --- | --- |
| `transformers/detr` · `dinov2-small` (default) | `transformers/dinov2-small-detr`. Supervised CPU, random initialization, trainable backbone. |
| `transformers/detr` · `dinov3-convnext-tiny` | `transformers/dinov3-convnext-tiny-detr`. Supervised CPU/CUDA, explicit random or local-backbone initialization. Official pretrained weights remain unverified. |
| `mmdetection/faster-rcnn-r50` | Fixed ResNet-50. The ability to load compatible backbone weights does not add another architecture choice. |
| `torchvision/faster-rcnn` | Candidate for ResNet-50-FPN and MobileNetV3-Large-FPN. Publish the family after both recipes qualify. |

Python returns a tuple of records and the CLI returns a JSON array with the same fields. `initialization_modes` lists known modes and `initializations` describes registered external weight sources. A fixed registration can leave its family and backbone labels unset when the registry has no reviewed label. Discovery works without resolving an interpreter or importing an ML framework.

### How a choice resolves

| User choice | Behavior |
| --- | --- |
| No model, an existing exact ID, or an existing exact YAML profile | Use today's defaults, settings precedence, upstream adapter and run format. Keep the minimal example above as a regression test. |
| Family with an optional backbone | Resolve the pair to one reviewed exact model ID in the existing registry, then use that model's settings, data checks, interpreter and worker. Omitting the backbone selects a documented, stable family default. Reject an unknown pair before staging data and list valid choices for the family. |
| Exact ID or exact-model profile plus any `backbone` argument or field | Reject it, including a redundant matching value. Explain that the ID or profile fixes the architecture and show a family form when one exists. Reject empty, non-string and unknown selectors with the choices for the family. |
| Weights, freezing, transfer or resume | Keep the exact adapter's validation and capability limits. The selector adds no downloads or learning modes. DINOv2 rejects optimizer resume. DINOv3 retains its existing recovery path. The resume command reads the source run's exact ID and configuration. |

Attach family and backbone metadata to the existing registry entries outside `ModelSpec`. Use an explicit default and validate that each pair maps to one exact ID. Use exact-ID lookup for persisted runs and recovery. A family name includes the backend. The feature pyramid (FPN), feature channels and strides, preprocessing and compatible head belong to each reviewed recipe.

### Implementation handoff

| Order and owner | Deliverable | Acceptance |
| --- | --- | --- |
| **A. Catalog and interface agent** | Implement the DETR selector and discovery through Python, CLI and model profiles. Resolve to the existing exact adapter and use the shared preflight. Record selection provenance in the existing run lifecycle. [Registry](../src/wvision/core/registry.py) · [Training facade](../src/wvision/api.py) · [DINOv2 adapter](../src/wvision/models/transformers/dinov2_small_detr/adapter.py) · [DINOv3 profiles](../models/detection/dinov3-convnext-tiny-detr) | Both variants resolve to the same adapter and effective settings as their exact IDs. Exercise the acceptance checks below and rerun the existing CPU DETR workflows through family selection. |
| **B. Detection integration agent** | Assess whether the pinned TorchVision reference trainer can support WForge's data and validation protocol. If feasible, qualify supervised FP32 CPU training for the MobileNetV3-Large-FPN and ResNet-50-FPN builders from scratch, starting with ResNet-50-FPN as the proposed default. Record the upstream entry point, version and terms. Reuse WForge's data validation, run lifecycle and shared COCO evaluation. | Each variant completes offline train, reload, val, test and predict on the same tiny owned fixture. Check class IDs, background handling and boxes in original-image coordinates. Inspect the backbone, feature maps and head inputs. Checkpoint reload reproduces predictions within a declared tolerance. Publish capabilities after verification. |
| **C. Experiments agent** | After A, accept `backbone` beside `model` for family IDs and family profiles. Reject `backbone` on existing-run and exact-model entries. Reject `training.backbone` and `grid.backbone`. Sibling training and grid overrides work as before. Resolve and preflight all expanded jobs before launch. Pass the exact ID, effective settings, normalized initialization inputs and selection provenance to the worker. Carry the original profile snapshot and verify its path and hash before training. Keep the existing aggregation key of exact ID, non-seed settings and initialization. [Experiment planner](../src/wvision/experiments/comparison.py) · [Experiment worker](../src/wvision/experiments/worker.py) | A bad final selection, device or incompatible initialization-request shape launches zero workers. A changed family default leaves the worker's preflighted choice intact. A changed or removed profile fails before training. Two explicit entries produce separate result rows with the same split fingerprint. Existing-run entries continue to skip training. Dataset-dependent checks still run at execution. |
| **D. Training controls agent** | After A, use the existing DINOv3 frozen and fine-tune profiles to illustrate advanced controls. Consider upstream-supported trainable stages or a backbone-specific learning rate when a concrete recipe needs one. Keep any backend-specific key in the adapter's validated `backend_options`. | Before exposing a new control, show the effective trainable stages or optimizer groups in a saved run, verify frozen parameters stay fixed and intended parameters receive updates, and verify unsupported settings fail before worker launch. |

A and B's feasibility check can start in parallel. B's public registration, C and D follow A. M5 starts with a single exact classifier registration.

For C, two proposed experiment entries can share the family profile above. An entry-level `backbone` takes precedence over the profile choice. An entry's `training` values override the profile's `training`, followed by each expanded grid's values.

```yaml
schema_version: 1
data: datasets/my-dataset.yaml
experiments:
  - name: detr_dinov2
    model: training.yaml
    backbone: dinov2-small
    training: {max_iters: 2}
  - name: detr_dinov3
    model: training.yaml
    backbone: dinov3-convnext-tiny
    training: {max_iters: 2}
```

**MobileNet feasibility gate.** WForge's CPU constraints pin TorchVision 0.19.1. Verify the pinned reference code can be sourced for offline use and driven by a small adapter. Its trainer assumes COCO paths and hard-coded class counts. Its loader filters empty-annotation training images and its default transform expects masks. Verify that WForge's box-only annotations and a labeled negative image with zero boxes survive staging and reach the upstream trainer. Verify the class mapping in both directions with `num_classes=len(classes)+1` and native background ID `0`. Pass `weights=None` and `weights_backbone=None` explicitly. The trainer writes epoch checkpoints. Select among them using validation COCO AP with the earlier epoch as a tie-break, and keep the held-out test split isolated. Keep the family at candidate status if this requires a WForge-owned training loop. [Dataset staging](../src/wvision/datasets/detection.py) · [CPU constraints](../constraints/cpu-py312.txt) · [MobileNetV3-FPN builder](https://docs.pytorch.org/vision/0.19/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn.html) · [ResNet-50-FPN builder](https://docs.pytorch.org/vision/0.19/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html) · [Pinned trainer](https://raw.githubusercontent.com/pytorch/vision/v0.19.1/references/detection/train.py) · [Pinned loader](https://raw.githubusercontent.com/pytorch/vision/v0.19.1/references/detection/coco_utils.py)

**First user comparison after TorchVision qualification.** Train both Faster R-CNN recipes on the same split, class map, seed, input resolution, precision, batch size and training budget. Report both exact recipes, initialization, validation COCO AP and checkpoint size. Record FPN, anchor and preprocessing differences. Use the tiny fixture to verify execution. Accuracy or speed claims require a representative dataset or timing measurements, with hardware and protocol recorded.

### DETR selector acceptance

- Cover no selector, the default family choice, both named backbones, profile override through Python and CLI, and malformed, unknown or misplaced options. Compare effective settings with equivalent exact-ID calls. Retain the plain and filtered catalog JSON, default YOLO11n behavior, fixed profile validation and training override precedence. Verify every advertised variant round-trips through the resolver, device filters use the registered tuples and catalog queries load without a backend interpreter. [Registry tests](../tests/test_registry.py) · [Model-config tests](../tests/test_model_config.py)
- Reject a DINOv2 request for freezing, CUDA, an incompatible image size or local weights. Reject DINOv3 local initialization without weights and random initialization with weights. Check that selecting DINOv3 with local initialization settings and overriding the selection to DINOv2 fails before dataset staging or worker launch. Use the same validation for exact and family selections. [DINOv2 adapter](../src/wvision/models/transformers/dinov2_small_detr/adapter.py) · [DINOv3 adapter](../src/wvision/models/transformers/dinov3_convnext_tiny_detr/adapter.py)
- Verify exact-ID and family runs both select the checkpoint with minimum validation `eval_loss`. Experiment comparisons continue to rank on shared validation COCO AP. Keep the checkpoint and generated model config hash checks. [DETR adapter](../src/wvision/adapters/transformers/detector.py) · [Experiment reports](../src/wvision/experiments/comparison.py)
- Keep `model` in `run.json` and `training.json` as the exact ID. Write optional family/backbone and input profile provenance to the training state before the worker starts, and retain it in the completed run and any continuation. Reuse adapter-owned source metadata and settings for the upstream recipe, preprocessing, initialization and freezing. Reload both DETR variants with their own checkpoint and generated config. Exercise a moved bundle without the original profile, with a compatible backend supplied and the dataset supplied or bundled. Verify schema-1 runs still load and that a changed family default leaves their exact identity intact. [Run reload](../src/wvision/api.py) · [Portable bundles](../src/wvision/experiments/portable.py)
- Verify DINOv2 still rejects resume. Resume DINOv3 from a moved `include_training=True` bundle with a higher total `max_iters`. Verify the original artifacts stay intact and that provenance carries over from checked training state without reopening the original profile. Exercise existing rejection checks for a changed recovery checkpoint and a mismatched exact model. [Recovery](../src/wvision/training/recovery.py) · [Recovery integration tests](../tests/test_training_operations_integration.py) · [Weight compatibility](WEIGHT_COMPATIBILITY.md)

### First task and outstanding decisions

Package A covers the DETR selector with the existing adapters, dataset contract and CPU fixtures. Package C extends the selector to experiment entries after A. The TorchVision qualification and advanced controls remain separate decisions.

- **TorchVision trainer fit.** Decide whether the pinned reference code can satisfy the dataset, validation and checkpoint-selection contract after the feasibility check. Keep its exact IDs and capability list provisional until then.
- **Advanced controls.** Choose the first upstream recipe and measured use case before adding trainable-stage or optimizer-group options. The existing DINOv3 freezing controls are sufficient for the first selector release.

## Merge and verification

Use packages 1 and 2 as regression baselines. Land the DETR selector before other changes to the same registry entries or coordinate ownership of the registry changes. Use package 4 to verify the supervised part of the M5 exit gate. Each owner updates the usage guide and tests for their own changed behavior.

From `WForge/`, run the existing offline suite with `python -m pytest -q`, then `python -m ruff check src examples tests`, `python -m ruff format --check src examples tests` and `python -m mypy`. For execution changes, run the affected tests with `-m integration` in the documented backend environments. Record exact commands, fixture, device, precision, upstream versions, artifact locations and skipped checks using the [verification index](verification/README.md). A new catalog entry requires evidence for each advertised combination. Official pretrained DINOv3 weights and real two-GPU execution retain their existing verification gates.
