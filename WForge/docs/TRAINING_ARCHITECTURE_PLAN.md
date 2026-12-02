# WForge training architecture plan

**Proposed implementation order.** Keep `wvision` as the entry point. Start by making the existing model catalog searchable. Then remove two places where a new training workflow needs to know the internals of an existing one. Use the first supervised classifier to test the resulting design against a genuinely different task. Each numbered package below can be assigned to an agent and reviewed independently.

## What the repository shows

| Area | Finding | Design consequence |
| --- | --- | --- |
| Model selection | The registry currently lists 22 detectors, 10 pose models and one representation model. It already resolves detector and pose factories lazily and checks exact learning, operation and device tuples. | Extend the existing catalog. A new size of an existing family should usually need only a registration, profile and evidence. [Registry](../src/wvision/core/registry.py) · [Adapter contracts](../src/wvision/adapters/base.py) |
| Methods | Faster R-CNN already runs supervised training and upstream Soft Teacher through one adapter. `Vision.train` chooses the required splits using a semi-supervised branch. The SimSiam entry has no factory, and the shared `pretrain` function imports its config, interpreter and worker directly. | Make the split requirements and representation dispatch extensible while preserving the different checkpoint-selection rules. [Training facade](../src/wvision/api.py) · [Pretraining](../src/wvision/training/pretraining.py) |
| Experiment setup | Experiment grid expansion reads `Vision._definition` and calls `Vision._adapter.resolve`. Direct training separately merges the profile and overrides, checks the capability, and validates initialization. | Share settings resolution and request checks so an invalid grid job fails before any worker starts. Keep grid expansion and reporting in the experiment package. [Experiment planner](../src/wvision/experiments/comparison.py) · [Config precedence](../src/wvision/core/model_config.py) |
| Task boundaries | The dataset loader accepts detection and pose. Their shared context includes boxes and skeletons. Experiment comparison explicitly uses COCO bounding-box validation. | Reuse split integrity, artifact handling and the public workflow for classification. Give classification its own label, prediction and metric semantics. [Dataset loader](../src/wvision/datasets/detection.py) · [M5 milestone](MILESTONES.md#m5--image-classification) |

## Interface to preserve and improve

Today a user can choose a model ID or YAML profile, pass a dataset to `Vision.train`, then use `val`, `test`, `predict` or `Vision.from_run`. A Soft Teacher profile already selects the method. Representation learning has its own `pretrain(data, model=...)` entry point and returns a checkpoint for compatible downstream training. Keep these calls, CLI verbs, result types and schema-1 runs usable across the changes.

The first proposed interface change answers “what can I run with my data?” For example, `wvision models --task detect --learning semi_supervised --operation train --device cpu` and `list_models(task="detect", learning="semi_supervised", operation="train", device="cpu")` should both select Faster R-CNN. The corresponding existing [Soft Teacher profile](../models/detection/faster-rcnn-r50/soft-teacher-smoke.yaml) supplies its training defaults. A user can still override the upstream budget in its native unit, such as `max_iters` here or `epochs` for YOLO.

## Work packages

### 1. Filter the existing catalog

**Owner:** registry and CLI agent. **Dependencies:** none. Extend `core/registry.py:list_models` with optional keyword filters and expose those filters on the existing `models` command in `cli.py`. Match all provided capability fields on the **same tuple**. Use the existing device-family normalization. Keep the unfiltered Python return type, ordering and CLI JSON shape. List metadata without constructing an adapter or requiring a backend interpreter.

**Acceptance:** Python and CLI agree on the Soft Teacher query, on SimSiam for self-supervised pretraining, and on an empty result for semi-supervised pose. A mixed-tuple test rejects a match assembled from two different capabilities. Extend the framework-free import and CLI checks in [test_registry.py](../tests/test_registry.py).

### 2. Share training request validation

**Owner:** training and experiments agent. **Dependencies:** none. Start in `api.py:Vision.train` and `experiments/comparison.py:_jobs`. Extract the smallest internal operation both need to resolve settings, check the exact training capability and validate the shape of the initialization request. Preserve the order of profile defaults, explicit overrides and per-job grid values, including whole-field replacement of `backend_options` and individual dotted grid overrides. Keep artifact hashes, dataset-dependent transfer checks and backend execution in their current execution path.

Make the selected training workflow supply required splits at the existing adapter/selection boundary. Supervised training needs labeled train and validation. Soft Teacher additionally needs unlabeled train. Keep manifest-wide leakage checks and checkpoint selection intact. Remove experiment setup's reads of private `Vision` fields where the shared operation replaces them.

**Acceptance:** a profile with grid overrides produces the same resolved training config as the equivalent direct call. An invalid final grid entry prevents the first job from launching. Verify missing unlabeled data fails for Soft Teacher, ordinary supervised training still works without it, and existing-run experiment entries still skip training. Extend [model-config](../tests/test_model_config.py), [operations](../tests/test_operations.py) and [semi-supervised](../tests/test_semi_core.py) coverage where these cases are missing.

### 3. Dispatch representation pretraining through the registry

**Owner:** representation agent. **Dependency:** merge package 1 before editing the registry. Add a reviewed representation factory alongside the existing vision factory mechanism. Move SimSiam-specific resolution, interpreter selection, batch constraints and worker invocation behind its existing model-owned adapter. Keep public `pretrain`, unlabeled-only staging, run lifecycle and normalized `PretrainResult` in the shared workflow. Keep SimSiam's final-iteration selection explicit in its run record. Preserve the default model ID and the existing guidance when someone passes a representation model to `Vision`.

**Acceptance:** a test-only second registration exercises dispatch without a new production model or a model-ID branch in the orchestration. The real SimSiam smoke run still stages only unlabeled images. A saved pretraining run still resumes and transfers its checked backbone to Faster R-CNN. Exercise [pretraining core](../tests/test_pretraining_core.py), [upstream pretraining](../tests/test_pretraining_integration.py) and [initialized semi-supervised transfer](../tests/test_initialized_semi_integration.py) in the appropriate environments.

### 4. Deliver one supervised classifier through the public workflow

**Owner:** classification agent. **Dependencies:** packages 1 and 2. Follow M5. Start with one single-label image classifier in an existing backend. An Ultralytics nano classifier is a candidate. First verify the exact bundled upstream recipe, installed version, initialization path and terms in its pinned environment. Record that choice before adding an ID or profile.

Implement one end-to-end slice: an explicit class-ID map, exactly one class label per labeled image, split and group isolation, a CPU smoke profile, training and reload, validation-based checkpoint selection, held-out test evaluation, and predictions containing class IDs and defined scores. Document top-1 accuracy and score semantics. Reuse shared sample identity and run lifecycle. Introduce a classifier-specific contract only where the current protocol requires boxes, skeletons or detection metrics. Preserve existing detection fingerprints and on-disk runs.

**Acceptance:** a tiny owned multiclass fixture completes train, reload, val, test and predict via Python, and the same profile works through the CLI. Invalid labels and cross-split duplicate images fail at preflight. Existing detection and pose regressions pass. COCO bbox experiment plans continue to reject classification. Publish the exact CPU execution evidence with the profile before marking M5 support.

### 5. Add the next learning method one verified pairing at a time

**Owner:** method integration agent. **Dependencies:** package 4 for classification methods, package 3 for a second representation method. Take M5's next step by selecting one upstream semi-supervised or self-supervised classification recipe that fits the verified classifier or has a documented transfer path. Before coding, identify its inputs, compatible model, upstream entry point, checkpoint selection, reference baseline and evaluation protocol. If none qualifies, leave the catalog unchanged and record the missing evidence.

Use the model profile to choose the recipe. When two implemented recipes share a model and learning mode, add an explicit method selector with the current recipe as the backward-compatible default. Persist the resolved method in run metadata and surface it in discovery. Keep weight initialization and optimizer-state resume as separate choices. For later requests, apply the same analysis to distillation (teacher checkpoint and student), pseudo-labeling (derived training labels and provenance), or active learning (sample selection and human annotation between runs). These workflows have different inputs and outputs, so each earns its own interface through a working integration.

**Acceptance:** one real upstream run and its appropriate baseline use the same held-out split and declared label budget. Record source supervision, extra compute and checkpoint provenance. Reject unsupported model/method pairs before staging. For fully unsupervised detection, the existing [semantic mapping and evaluation gate](UNSUPERVISED_ASSESSMENT.md) still applies.

## Merge and verification

Start packages **1 and 2 in parallel**. Package 1 owns registry filters and their CLI/tests. Package 2 owns training resolution, the split contract and experiment validation. After 1 merges, package 3 can proceed alongside 2. Keep registration of the M5 classifier in a separate commit after package 3's registry changes land if the branches overlap. Each owner updates the usage guide and tests for their own changed behavior.

From `WForge/`, run the existing offline suite with `python -m pytest -q`, then `python -m ruff check src examples tests`, `python -m ruff format --check src examples tests` and `python -m mypy`. For execution changes, run the affected tests with `-m integration` in the documented backend environments. Record exact commands, fixture, device, precision, upstream versions, artifact locations and skipped checks using the [verification index](verification/README.md). A new catalog entry requires evidence for each advertised combination. Official pretrained DINOv3 weights and real two-GPU execution retain their existing verification gates.
