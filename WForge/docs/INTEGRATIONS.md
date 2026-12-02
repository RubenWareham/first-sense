# Model integration policy

## Selection principle

Integrate existing implementations with documented entry points, accessible weights/configurations, acceptable terms, a viable dependency environment, and a reproducible evaluation path. An adapter is a translation layer, not a new training framework.

The support ledger covers implemented integrations and their verification. Official pretrained DINOv3 weights remain an open gate. Check maintenance, compatibility, and terms again before adding or upgrading a backend.

## Initial candidates

| Priority | Candidate | Intended role | Gate before adoption |
| --- | --- | --- | --- |
| First | Ultralytics | Accessible supervised detection baseline; later assess pose/classification reuse | Verify exact release, model/weight choice, environment, evaluation behavior, and license suitability |
| Second | MMDetection with an existing semi-supervised recipe such as Soft Teacher | Labeled/unlabeled teacher-student detection through upstream training | Reproduce the official recipe in an isolated compatible environment; validate configuration trust boundary |
| Research gate | Existing self-supervised representation and unsupervised detection implementations | Learn from unlabeled data without inventing an algorithm | Select a concrete task, maintained implementation, supervision definition, transfer protocol, and reproducible weights/configuration |

Ultralytics documents simple task/mode commands in its [official CLI guide](https://docs.ultralytics.com/usage/cli/). Its [licensing page](https://www.ultralytics.com/license) describes AGPL and enterprise options. Record the applicable package and weights terms before distributing an integration; do not assume that optional dependencies remove licensing obligations.

MMDetection documents labeled/unlabeled pipelines and an existing teacher-student workflow in its [semi-supervised detection guide](https://mmdetection.readthedocs.io/en/latest/user_guides/semi_det.html). This makes it a candidate for integration, not evidence that it shares the first backend's dependency environment or covers every learning mode.

Source references reviewed during the documentation foundation on 2026-11-07. These are selection starting points, not claims that a particular algorithm currently leads benchmarks.

## Acceptance checklist for every adapter

- [ ] Record upstream repository, exact release/commit, package name, model config, and weight source/checksum.
- [ ] Record code, weight, and example dataset licenses, attribution, and redistribution constraints.
- [ ] Provide a verified install path and Python/framework/accelerator compatibility matrix.
- [ ] Declare exact supported task/learning-mode/operation combinations; reject everything else.
- [ ] Translate configuration without silently dropping unsupported common settings.
- [ ] Validate class maps, split assignments, annotation conventions, and output coordinates.
- [ ] Execute a real tiny train/validation/test/prediction workflow for the advertised operations.
- [ ] Verify failure behavior for missing dependencies, invalid input, unsupported mode, and incompatible checkpoint.
- [ ] Save normalized results and preserve upstream artifacts and provenance.
- [ ] Document deterministic limitations, resume support, device support, and explicit download behavior.
- [ ] Publish a short runnable example and the actual verification evidence.

Export, distributed execution, mixed precision, resume, and CPU training are separate capabilities. Do not advertise them merely because the upstream framework exposes an option.

## Dependency isolation

Keep each backend in its own optional extra and documented environment. If compatible packages cannot share an interpreter, use separate environments and introduce a subprocess boundary only when required by a real integration. Exchange versioned config/artifact files across such a boundary; report failures and environment identity clearly.

## Support ledger

| Backend | Model/release | Learning modes | Operations verified | Status |
| --- | --- | --- | --- | --- |
| Ultralytics | YOLO11 n/s/m/l/x / 8.3.4 | Supervised detection | Train, val, test, predict, verified FP32 ONNX export | See [detection guide](DEVELOPMENT.md) and [milestone evidence](MILESTONES.md#m4b--yolo11-and-rtmpose-sizes-and-rtmdet-detection). |
| Ultralytics | YOLO11-pose n/s/m/l/x / 8.3.4 | Supervised pose with a dataset-defined skeleton | Train from random initialization, native val/test, prediction from a completed run | See [pose guide](POSE.md) and [milestone evidence](MILESTONES.md#m4b--yolo11-and-rtmpose-sizes-and-rtmdet-detection). |
| MMPose | RTMPose t/s/m/l/x / 1.3.2 | Supervised top-down 2D pose | COCO-17 and Halpe-26 training, ground-truth-box validation/test, prediction from supplied boxes | Isolated Python 3.10 OpenMMLab stack. See [RTMPose setup](RTMPOSE.md). |
| MMDetection | RTMDet tiny/s/m/l/x / 3.3.0 | Supervised detection | Train from random initialization, native bbox val/test, prediction from a completed run | Isolated Python 3.10 OpenMMLab stack. See [RTMDet setup](RTMDET.md). |
| MMDetection | Faster R-CNN R50-FPN / 3.3.0; upstream Soft Teacher in semi-supervised mode | Supervised and semi-supervised detection | Train, val, test, predict; label budgets and same-detector comparison; MMDeploy ONNX export | Verified isolated Windows CPU and single-NVIDIA-GPU CUDA, Python 3.10.20 backend / 3.12.3 core; see [GPU guide](GPU.md), [CUDA evidence](verification/OPENMMLAB_CUDA.md), and [CPU export evidence](verification/MMDET_ONNX.md) |
| MMPreTrain + MMDetection | SimSiam ResNet-50 / 1.2.0; Faster R-CNN / 3.3.0 | Self-supervised pretraining with supervised or semi-supervised detection transfer | Pretrain; checked backbone transfer; downstream train/val/test/predict and random-vs-transfer comparison | Verified isolated Windows CPU and CUDA backends; see [GPU evidence](verification/OPENMMLAB_CUDA.md) and [M3 evidence](verification/SIMSIAM.md) |
| Transformers | DINOv3 ConvNeXt Tiny + DETR / 5.22.2 | Supervised downstream detection; optional local backbone initialization | Train, val, test, predict; explicit random and owned local-fixture paths | Windows CPU/CUDA execution verified; **official pretrained DINOv3 transfer pending**; see [status](DINOV3.md) and [evidence](verification/DINOV3.md) |
| Ultralytics, SuperGradients, MMDetection, Transformers | Additional supervised detectors | Supervised FP32 from random weights | Train, val, test, predict | Windows CPU execution. See the [per-model setup and verification](DETECTORS.md). |

Add entries only after real upstream execution succeeds. YOLO supports random initialization or an explicitly supplied trusted local YOLO11n checkpoint. MMDetection supports random initialization, checked SimSiam backbone transfer into supervised or semi-supervised PyTorch-style Faster R-CNN, and supervised-detector or backbone initialization of supervised Faster R-CNN and both Soft Teacher branches. Compatible cross-dataset sources use explicit exposure checks. See [weight compatibility](WEIGHT_COMPATIBILITY.md) and [initialization evidence](verification/INITIALIZATION.md). Evaluation/prediction uses its selected detector checkpoint. See [GPU setup](GPU.md) for the workflows with verified single-GPU CUDA support. Explicit recovery, mixed precision, shared-metric comparison, portable bundles, and verified YOLO/DINOv3/MMDetection ONNX export are documented in [training operations](TRAINING_OPERATIONS.md). Actual two-GPU DDP verification remains open; fully unsupervised detection remains unsupported. Upstream identities, licensing decisions, dependency snapshots, and limitations are recorded in the [M1 report](verification/BASELINE.md), [M2 report](verification/SOFT_TEACHER.md), [M3 report](verification/SIMSIAM.md), [development guide](DEVELOPMENT.md), [semi-supervised guide](SEMI_SUPERVISED.md), [self-supervised guide](SELF_SUPERVISED.md), [unsupervised assessment](UNSUPERVISED_ASSESSMENT.md), and [third-party notices](../THIRD_PARTY_NOTICES.md).

The DINOv3 adapter uses upstream Transformers backbone/DETR entry points and `Trainer`, not Meta's 7B detector or an implementation of DINOv3's SSL training method. It accepts an explicitly supplied local Hugging Face safetensors backbone with recorded provenance. Owner-supplied metadata does not verify official origin. No licensed official weights were available during this integration; do not claim pretrained support or published accuracy from the random-fixture checks. The [model strategy](MODEL_ADAPTERS.md) specifies the protocol/catalog extension gate.
