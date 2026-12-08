# Chilli Leaf Disease Detection (6 Classes)

A research project for folder-based image classification with YOLOv5-cls and YOLOv8-cls, plus official YOLOv7 object detection when a genuine bounding-box dataset is available.

## Important methodology note
The supplied `dataset_raw/` and `dataset/` folders contain class labels only. They are valid for YOLOv5/YOLOv8 **image classification**, but they do not contain bounding boxes and cannot train an official YOLOv7 detector. Earlier versions of this project generated identical near-full-frame boxes from the class folders. Those files are left untouched for data preservation, but the app and current training scripts do not use them.

For YOLOv7, annotate real leaf/disease regions with CVAT or Label Studio and export standard YOLO detection labels. Do not compare detection mAP with image-classification accuracy.

## 1. Classes (folder names must match)

The original leaf dataset currently provides these six classes:

0. `Healthy_Leaf`
1. `Bacterial_Leaf_Spot`
2. `Cercospora_Leaf_Spot`
3. `Powdery_Mildew`
4. `Chilli_Leaf_Curl_Virus`
5. `Nutrient_Deficiency`

`White spot` is mapped to `Powdery_Mildew`, and `Nutrition Deficiency` is mapped to `Nutrient_Deficiency`.

## 2. Raw dataset structure

Put your existing class folders under `dataset_raw/`:

```text
dataset_raw/
├── Healthy_Leaf/
├── Bacterial_Leaf_Spot/
├── Cercospora_Leaf_Spot/
├── Powdery_Mildew/
├── Chilli_Leaf_Curl_Virus/
└── Nutrient_Deficiency/
```

The preparation script creates stratified `train/val/test` splits (default 70/20/10):

```text
dataset/
├── train/<class>/*.jpg
├── val/<class>/*.jpg
└── test/<class>/*.jpg
```

Do not put the infographic itself into the training folders. You need many real, correctly labelled leaf photographs per class. Avoid duplicates and near-duplicates across splits.

## 3. Windows setup (PowerShell)

Use the project's `.venv` for Streamlit, YOLOv5, and YOLOv8. Python 3.10-3.12 is supported; the main application was validated with Python 3.12. The legacy official YOLOv7 repository requires a separate Python 3.10 environment because it uses NumPy APIs removed in NumPy 1.24.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install CPU PyTorch first:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then install project dependencies:

```powershell
pip install -r requirements.txt
```

For YOLOv5, clone its official repository:

```powershell
git clone https://github.com/ultralytics/yolov5.git external/yolov5
pip install -r external/yolov5/requirements.txt
```

If the official YOLOv7 repository is not already present:

```powershell
git clone https://github.com/WongKinYiu/yolov7.git external/yolov7
```

For official YOLOv7 training and inference, install Python 3.10 if needed:

```powershell
winget install --id Python.Python.3.10 --exact
```

Open a new PowerShell window and verify that the Python launcher sees it:

```powershell
py -0p
```

Create a separate environment. Install the compatible CPU PyTorch, NumPy, and
OpenCV versions first; then install the remaining official requirements so
they don't replace these tested legacy versions:

```powershell
py -3.10 -m venv .venv-yolov7
.\.venv-yolov7\Scripts\python.exe -m pip install --upgrade pip
.\.venv-yolov7\Scripts\python.exe -m pip install torch==1.13.1+cpu torchvision==0.14.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv-yolov7\Scripts\python.exe -m pip install numpy==1.23.5 opencv-python==4.10.0.84
.\.venv-yolov7\Scripts\python.exe -m pip install -r .\external\yolov7\requirements.txt
.\.venv-yolov7\Scripts\python.exe -m pip check
```

Keep the main `.venv` active for Streamlit. The app automatically uses
`.venv-yolov7\Scripts\python.exe` for official YOLOv7 inference when present.
Set `CHILLI_YOLOV7_PYTHON` only if you want to override that interpreter.

## 4. Prepare folder dataset

```powershell
python scripts/prepare_dataset.py --source dataset_raw --output dataset --seed 42
```

If your class folder names differ, rename them to the names above or edit `configs/classes.json` and pass the edited class list. The script checks that all expected classes exist and reports image counts.

## 5. Train YOLOv8 classification (recommended first)

CPU training is slow. Start with 20-30 epochs to verify the pipeline, then increase to 80-100 if the dataset and time permit.

```powershell
python scripts/train_yolov8.py --data dataset --epochs 30 --imgsz 224 --batch 8 --model yolov8n-cls.pt
```

The best checkpoint is normally written under:
`runs/classify/chilli_yolov8/weights/best.pt`.

## 6. Train YOLOv5 classification

```powershell
python scripts/train_yolov5.py --repo external/yolov5 --data dataset --epochs 30 --img 224 --batch 8
```

This invokes the official `classify/train.py` entry point. Checkpoint output is under the YOLOv5 classification runs directory.

## 7. Train YOLOv7 on real bounding boxes

YOLOv7 requires a detection dataset with real object boxes. The expected layout is:

```powershell
annotated_dataset\
  data.yaml
  images\train\...
  images\val\...
  labels\train\...
  labels\val\...
```

Each image must have a matching YOLO-format `.txt` label file with rows in `class_id x_center y_center width height` format and normalized coordinates. Empty label files are valid for images with no target objects. `data.yaml` must define `train`, `val`, `nc`, and `names`.

Example `data.yaml`:

```yaml
path: C:\path\to\annotated_dataset
train: images/train
val: images/val
nc: 6
names:
  - Healthy_Leaf
  - Bacterial_Leaf_Spot
  - Cercospora_Leaf_Spot
  - Powdery_Mildew
  - Chilli_Leaf_Curl_Virus
  - Nutrient_Deficiency
```

Train from scratch using the compatible Python 3.10 environment:

```powershell
# Replace this example with the full path to your exported annotation YAML.
$annotatedDataYaml = "D:\your\actual\annotated_dataset\data.yaml"
.\.venv-yolov7\Scripts\python.exe .\scripts\train_yolov7.py --repo .\external\yolov7 --data $annotatedDataYaml --epochs 30 --img 416 --batch 1 --device cpu
```

Do not run the example path literally. The project `dataset/` folders contain
image-level class labels, not detection boxes, and cannot train YOLOv7. First
annotate real target boxes and export a YOLO detection dataset with
`images/train`, `images/val`, `labels/train`, `labels/val`, and `data.yaml`.
The trainer rejects the old generated full-image proxy labels. It writes
`best.pt`, `last.pt`, and a copy of the training `data.yaml` beneath
`external/yolov7/runs/train/<run-name>/`.

## 8. Validation and comparison

YOLOv8:

```powershell
python scripts/evaluate_yolov8.py --weights runs/classify/chilli_yolov8/weights/best.pt --data dataset --split test
```

YOLOv5:

```powershell
python external/yolov5/classify/val.py --weights runs/train-cls/chilli_yolov5/weights/best.pt --data dataset --img 224 --device cpu
```

YOLOv5 output folder names may differ if you changed `--name`; use the actual path printed by training. Record its Top-1 accuracy in `results/metrics_yolov5.json` using the example format below. YOLOv8 evaluation automatically writes `results/metrics_yolov8.json`.

```json
{"model":"YOLOv5-cls","task":"classification","top1_accuracy":0.85,"notes":"Copy the Top-1 accuracy reported by classify/val.py"}
```

Then:

```powershell
python scripts/compare_models.py
```

The comparison script compares Top-1 accuracy only between classification models. YOLOv7 detection metrics are not comparable with classification accuracy.

## 9. Predict one image (YOLOv8)

```powershell
python scripts/predict.py --weights runs/classify/chilli_yolov8/weights/best.pt --image sample_leaf.jpg
```

## 10. Streamlit application

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

The app loads YOLOv5 classification checkpoints with the bundled
`external/yolov5` inference code and YOLOv8 checkpoints with Ultralytics.
It prefers `best.pt` over `last.pt` in `models/<model>/` and the respective
training run folders. Set `CHILLI_YOLOV5_MODEL`, `CHILLI_YOLOV8_MODEL`, or the
legacy `CHILLI_MODEL` variable to override a checkpoint path.

YOLOv7 runs the official `external/yolov7/detect.py` pipeline. It displays the
annotated image, each detected class, confidence, and normalized box. Its
checkpoint must have a companion `data.yaml` next to the training run directory
(saved there by `train_yolov7.py`), or be configured with
`CHILLI_YOLOV7_DATA`. The Streamlit environment should be the main `.venv`;
point inference to the Python 3.10 environment before starting the app:

```powershell
$env:CHILLI_YOLOV7_PYTHON=(Resolve-Path .venv-yolov7\Scripts\python.exe).Path
streamlit run app.py
```

YOLOv7 remains unavailable until a genuine detection checkpoint is trained or
placed in `models/yolov7/best.pt` (or `last.pt`). The app does not infer a
disease from the existing proxy labels.

## 11. CPU performance guidance

- Use `yolov8n-cls.pt` first; it is a small model.
- Start with `imgsz=160` or `224`, batch 4-8, workers 0 on Windows.
- CPU training can take hours or days depending on image count and laptop CPU. Your 4 GB RAM laptop may struggle with all three models. Close other applications and begin with a small test run.
- Do not train all models simultaneously.
- A high validation score on a small or duplicated dataset is not reliable. Keep a held-out test split and report per-class precision/recall/F1, confusion matrix, dataset size, and training settings.

## 12. Real-time inference timing

`scripts/predict.py` now does a warm-up prediction, then times the actual
inference call and prints it in milliseconds. The Streamlit app shows the
same per-prediction "Inference time (CPU)" metric next to each result, so
any "real-time" claim is backed by a number measured on your own machine
rather than assumed.

```powershell
python scripts/predict.py --weights runs/classify/chilli_yolov8/weights/best.pt --image sample_leaf.jpg
```

## 13. Mobile-friendly deployment export

`scripts/export_mobile.py` exports a trained classification checkpoint to
ONNX and TFLite (smaller, faster formats meant for phones) instead of
shipping the raw PyTorch `.pt` file:

```powershell
pip install onnx onnxruntime tensorflow   # see requirements.txt
python scripts/export_mobile.py --model yolov8 --weights runs/classify/chilli_yolov8/weights/best.pt --imgsz 160
python scripts/export_mobile.py --model yolov5 --weights runs/train-cls/chilli_yolov5/weights/best.pt --repo external/yolov5
```

A smaller `--imgsz` (160 instead of 224) trades a little accuracy for
noticeably faster on-device inference. Bundle the resulting `.tflite`
(Android) or `.onnx` (iOS, via coremltools/onnx-coreml) file into the
mobile app rather than the `.pt` checkpoint.

## 14. Research reporting

Report YOLOv5-cls and YOLOv8-cls using Top-1 accuracy, macro precision, macro recall, macro F1, confusion matrix, model size, and CPU inference time. Report YOLOv7 separately as detection (mAP50/mAP50-95) using genuine annotated boxes. Never invent performance values; use measured results from your run.

## 15. Standalone web homepage

The project root includes a responsive HTML/CSS/JavaScript homepage:
`index.html`, `style.css`, and `script.js`, plus a Flask API in `api.py`. Run
the frontend and API together from the project root:

```powershell
.\.venv\Scripts\python.exe api.py
```

Open `http://127.0.0.1:8000`. The REST API supports YOLOv5 and YOLOv8
classification checkpoints. It searches `external/yolov5/runs/train-cls/` and
`runs/classify/` respectively, preferring `best.pt`, and also checks
`models/yolov5/` and `models/yolov8/`. Set `CHILLI_YOLOV5_MODEL` or
`CHILLI_YOLOV8_MODEL` to override discovery. The first request loads the model
and may take longer; subsequent requests reuse it.

YOLOv7 remains unavailable until a detector is trained on genuine bounding-box
annotations. The current folder dataset has only image-level labels, so the
API reports this requirement rather than creating fake detections.

The existing Streamlit app remains available separately with the instructions
in section 10. Do not start `python -m http.server` for prediction: that
static-only server cannot accept `POST /predict`.

By default, the page sends requests to `/predict` on the same origin. To use an
API hosted elsewhere, set `window.CHILLI_API_BASE_URL` to its origin before
`script.js` loads, or change `API_BASE_URL` near the top of `script.js`. A
cross-origin API must allow the page's origin with CORS.

The page posts `multipart/form-data` fields `image` (JPG, PNG or WebP) and
`model` (`YOLOv5`, `YOLOv7` or `YOLOv8`). Return JSON such as:

```json
{
  "model": "YOLOv8",
  "prediction": {
    "class": "Healthy_Leaf",
    "confidence": 0.94,
    "bbox": [0.2, 0.15, 0.5, 0.6]
  },
  "inference_ms": 82.4
}
```

`prediction.bbox` is optional and uses normalized `[x, y, width, height]`
coordinates relative to the image. `inference_ms` is optional and must be
measured by the backend. A classification model can omit the box. Error
responses should use a non-2xx status and a JSON `error` message. The homepage
shows a clear service error if `/predict` cannot be reached.

The homepage's displayed 94.8% YOLOv8-cls test top-1 result is read from the
project's recorded `results/metrics_yolov8.json` evaluation. It is not a
performance claim for YOLOv5, YOLOv7, or future model runs.
