# Supervised object detectors

Use one of the model IDs below or its [smoke profile](../models/README.md#catalog).
The profiles exercise training, validation, test, and prediction on a small
local dataset. They are sized for execution checks. New entries use supervised
FP32 training on CPU, initialize randomly, and use a WForge run for evaluation
and prediction. The existing [YOLO11](DEVELOPMENT.md) and
[Faster R-CNN](SEMI_SUPERVISED.md) workflows have their own capability limits.

| Model ID | Backend | Architecture |
| --- | --- | --- |
| `ultralytics/yolov8n` | Ultralytics 8.3.4 | YOLOv8 Nano |
| `ultralytics/yolov10n` | Ultralytics 8.3.4 | YOLOv10 Nano |
| `ultralytics/yolo12n` | Ultralytics 8.4.6 | YOLO12 Nano |
| `ultralytics/yolo26n` | Ultralytics 8.4.6 | YOLO26 Nano |
| `ultralytics/rtdetr-l` | Ultralytics 8.3.4 | RT-DETR Large |
| `super-gradients/yolo-nas-s` | SuperGradients 3.7.1 | YOLO-NAS Small |
| `mmdetection/dino-r50` | MMDetection 3.3.0 | Four-scale DINO-DETR with ResNet-50 |
| `transformers/dinov2-small-detr` | Transformers 5.22.2 | DETR with a DINOv2 ViT-S/14 backbone |
| `mmdetection/efficientdet-d0` | MMDetection 3.3.0 | EfficientDet D0 with EfficientNet-B0 and BiFPN |
| `mmdetection/vitdet-b` | MMDetection 3.3.0 | ViTDet ViT-B with its bounding-box head |

Each family has a Python adapter under `src/wvision/models/<framework>/<family>/`.
See the [folder map](MODEL_ADAPTERS.md#model-folders) for the implementation paths.

## Set up the backend

Use the [standard YOLO environment](DEVELOPMENT.md#environment-and-installation)
for YOLOv8n, YOLOv10n, and RT-DETR-L. For YOLO12n and YOLO26n, create a separate
Python 3.12 application environment and install the modern Ultralytics extra
from `WForge/` in PowerShell.

```powershell
py -3.12 -m venv .wvision/yolo-modern
$modernPython = '.wvision/yolo-modern/Scripts/python.exe'
& $modernPython -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1 torchvision==0.19.1
& $modernPython -m pip install -e '.[ultralytics-modern]'
```

Use the isolated [MMDetection environment](SEMI_SUPERVISED.md#separate-environment)
for DINO-DETR, EfficientDet, and ViTDet. EfficientDet and ViTDet also use the
project code from a clean MMDetection v3.3.0 checkout. Set the source path for
every operation on either model.

```powershell
git clone --depth 1 --branch v3.3.0 https://github.com/open-mmlab/mmdetection.git .wvision/mmdetection-v3.3.0
$env:WVISION_MMDET_SOURCE = (Resolve-Path .wvision/mmdetection-v3.3.0).Path
```

Use the [Transformers environment](DINOV3.md#independent-backend-environment) and
`WVISION_TRANSFORMERS_PYTHON` for DINOv2/DETR. For YOLO-NAS, install
SuperGradients into a separate Python 3.10 backend and select it with
`WVISION_SUPER_GRADIENTS_PYTHON`.

```powershell
$nasBootstrapPython = 'path/to/python3.10.exe'
& $nasBootstrapPython -m venv .wvision/nas-env
$nasPython = '.wvision/nas-env/Scripts/python.exe'
& $nasPython -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.2 torchvision==0.17.2
& $nasPython -m pip install -c constraints/super-gradients-py310.txt super-gradients==3.7.1
$env:WVISION_SUPER_GRADIENTS_PYTHON = (Resolve-Path $nasPython).Path
```

## Run a detector

From `WForge/`, use the application Python that matches the selected model.
`--backend-python` can select the interpreter for an isolated backend.

```powershell
python examples/make_tiny_dataset.py .wvision/detector-fixture
python -m wvision train --model models/detection/yolov8n/smoke.yaml --data .wvision/detector-fixture/dataset.yaml
$detectorRun = 'runs/train-<id>'
python -m wvision val --run $detectorRun
python -m wvision test --run $detectorRun
python -m wvision predict --run $detectorRun --source .wvision/detector-fixture/images/test-0.png
```

The run directory contains checkpoint paths, resolved settings, the dataset
fingerprint, and upstream model provenance. Prediction produces a JSONL file
with scores, class IDs, and boxes in original-image pixels. The
[shared COCO evaluator](TRAINING_OPERATIONS.md) is available for comparisons
across these detectors.

RT-DETR-L needs an image size of at least 160 pixels for its decoder queries.
DINO-DETR uses square inputs of at least 256 pixels for 900 matching queries.
DINOv2/DETR uses sizes divisible by both 14 and 32 and trains its backbone with
the detector. EfficientDet needs sizes divisible by 128 and training batches
of at least two. ViTDet uses the upstream ViT-B, Simple Feature Pyramid, and
box branch. The new variants accept completed WForge checkpoints for inference.
External weights, optimizer resume, ONNX export, and CUDA are outside their
current support. See the [upstream Ultralytics model list](https://docs.ultralytics.com/models/),
[MMDetection DINO recipe](https://github.com/open-mmlab/mmdetection/tree/v3.3.0/configs/dino),
[EfficientDet project](https://github.com/open-mmlab/mmdetection/tree/v3.3.0/projects/EfficientDet),
[ViTDet project](https://github.com/open-mmlab/mmdetection/tree/v3.3.0/projects/ViTDet),
and [Deci YOLO-NAS training reference](https://github.com/Deci-AI/super-gradients/blob/master/documentation/source/YoloNASQuickstart.md).

## Verification

On 2026-11-29, all ten entries completed training, validation, held-out test,
and prediction on Windows CPU with the synthetic detection fixture. The tests
used PyTorch 2.4.1 for Ultralytics, 2.1.0 for MMDetection, 2.8.0 for
Transformers, and 2.2.2 for SuperGradients. The smoke profiles record the
input size, batch size, and iteration or epoch budget.

With the selected environment configured, run the matching cases from
`WForge/`.

```powershell
$env:WVISION_TEST_OFFLINE = '1'
python -m pytest -q -m integration tests/test_detection_variants.py -k 'extended_ultralytics or dino-r50 or dinov2 or efficientdet or vitdet or yolo_nas'
```

### DETR backbone selection

On 2026-12-03, four real integration cases passed on Windows CPU with
Python 3.12.3, Transformers 5.22.2, PyTorch 2.8.0+cu128, TorchVision
0.23.0+cu128, Accelerate 1.10.1 and safetensors 0.8.0. All cases used FP32
and the owned [tiny detection fixture](../examples/make_tiny_dataset.py).
DINOv2 used one step at 224 px with batch 1. The DINOv3 CLI override and
both recovery cases used two steps at 64 px with batch 2. Recovery resumed
to three total steps, with resolved backbone and profile provenance retained
after bundle relocation and profile deletion. The DINOv3 recovery case with
a trainable backbone also exercised ONNX export.

With `WVISION_TRANSFORMERS_PYTHON` pointing to the compatible isolated
interpreter, run from `WForge/`.

```powershell
$env:WVISION_TEST_OFFLINE = '1'
$env:WVISION_TEST_DEVICE = 'cpu'
python -m pytest -q -m integration tests/test_detection_variants.py::test_dinov2_backbone_detr_workflow tests/test_dinov3_integration.py::test_real_dinov3_train_evaluate_predict_and_reload tests/test_training_operations_integration.py::test_dinov3_resume_and_relocated_detector
```

Local verification artifacts are under `.wvision/dv2-7ca86` and
`.wvision/dv3-1b87b`. These runs verify selector behavior and checkpoint
operations on CPU. Official DINOv3 weights, CUDA and distributed execution
were outside this verification run. [Family usage and profile](../models/README.md#select-a-detr-backbone)
