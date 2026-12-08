
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO

from model_paths import resolve_checkpoint
from yolov7_data import validate_detection_dataset


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Chilli Leaf Disease Detection",
    page_icon="🌶️",
    layout="centered"
)

st.title("🌶️ Chilli Leaf Disease Detection")
st.caption(
    "Deep learning-based chilli leaf disease classification and detection "
    "using YOLO models"
)

PROJECT_ROOT = Path(__file__).resolve().parent


# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_CONFIG = {
    "YOLOv5": {
        "directory": "models/yolov5",
        "type": "classification",
        "environment": "CHILLI_YOLOV5_MODEL",
        "run_roots": [
            "runs/train-cls",
            "external/yolov5/runs/train-cls",
        ],
    },
    "YOLOv7": {
        "directory": "models/yolov7",
        "type": "detection",
        "environment": "CHILLI_YOLOV7_MODEL",
        "run_roots": [
            "runs/train",
            "external/yolov7/runs/train",
        ],
    },
    "YOLOv8": {
        "directory": "models/yolov8",
        "type": "classification",
        "environment": "CHILLI_YOLOV8_MODEL",
        "run_roots": ["runs/classify"],
        "fallback_files": ["models/best.pt"],
    }
}


# ==========================================
# MODEL SELECTION
# ==========================================

st.subheader("Select Deep Learning Model")

selected_model = st.selectbox(
    "Choose a model",
    options=["YOLOv5", "YOLOv7", "YOLOv8"],
    index=2
)

config = MODEL_CONFIG[selected_model]

st.info(f"Selected Model: {selected_model}")


# ==========================================
# MODEL PATH RESOLUTION
# ==========================================

def resolve_model_path(model_name):
    config = MODEL_CONFIG[model_name]
    configured = os.getenv(config["environment"])
    if model_name == "YOLOv8":
        configured = configured or os.getenv("CHILLI_MODEL")

    return resolve_checkpoint(
        PROJECT_ROOT,
        config["directory"],
        config["run_roots"],
        fallback_files=config.get("fallback_files", ()),
        configured_path=configured,
    )


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model(model_name, path):

    if model_name == "YOLOv5":
        repo = PROJECT_ROOT / "external" / "yolov5"
        if not (repo / "models" / "common.py").is_file():
            raise FileNotFoundError(
                f"YOLOv5 repository not found at {repo}. "
                "Follow the setup instructions in README.md."
            )

        repo_path = str(repo)
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

        from models.common import DetectMultiBackend
        from utils.augmentations import classify_transforms

        model = DetectMultiBackend(path, device=torch.device("cpu"))
        model.eval()
        return model, classify_transforms(224)

    return YOLO(path)


def predict_yolov5(model, transform, image):

    image_tensor = transform(np.asarray(image)).unsqueeze(0).to(model.device)

    with torch.inference_mode():
        logits = model(image_tensor)

    if isinstance(logits, (tuple, list)):
        logits = logits[0]

    probabilities = torch.softmax(logits, dim=1)[0].cpu()
    indices = torch.argsort(probabilities, descending=True)[:5].tolist()
    return [
        (model.names[index], float(probabilities[index]))
        for index in indices
    ]


def resolve_yolov7_data_yaml(weights):
    configured = os.getenv("CHILLI_YOLOV7_DATA")
    if configured:
        data_yaml = Path(configured)
        if not data_yaml.is_absolute():
            data_yaml = PROJECT_ROOT / data_yaml
        if not data_yaml.is_file():
            raise FileNotFoundError(
                f"YOLOv7 dataset YAML not found: {data_yaml}"
            )
        return data_yaml.resolve()

    weights = Path(weights)
    if weights.parent.name.lower() == "weights":
        candidates = [weights.parent.parent / "data.yaml"]
    else:
        candidates = [weights.parent / "data.yaml"]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        "YOLOv7 class names require the training dataset YAML. Place data.yaml "
        "next to the checkpoint's run directory or set CHILLI_YOLOV7_DATA. "
        "The old generated proxy dataset is intentionally not used."
    )


def yolov7_python():
    configured = os.getenv("CHILLI_YOLOV7_PYTHON")
    if configured:
        interpreter = Path(configured)
        if not interpreter.is_file():
            raise FileNotFoundError(
                f"YOLOv7 Python interpreter not found: {interpreter}"
            )
        return str(interpreter.resolve())

    local_interpreter = PROJECT_ROOT / ".venv-yolov7" / "Scripts" / "python.exe"
    if local_interpreter.is_file():
        return str(local_interpreter.resolve())

    if sys.version_info >= (3, 12) or np.lib.NumpyVersion(np.__version__) >= "1.24.0":
        raise RuntimeError(
            "The official YOLOv7 code requires its compatible Python 3.10 "
            "environment (NumPy <1.24). Create .venv-yolov7 or set "
            "CHILLI_YOLOV7_PYTHON as shown in README.md."
        )
    return sys.executable


def predict_yolov7(weights, image):

    repo = PROJECT_ROOT / "external" / "yolov7"
    detector = repo / "detect.py"
    if not detector.is_file():
        raise FileNotFoundError(
            f"YOLOv7 repository not found at {repo}. "
            "Follow the setup instructions in README.md."
        )

    data_yaml = resolve_yolov7_data_yaml(weights)
    class_names = validate_detection_dataset(data_yaml)
    interpreter = yolov7_python()

    with tempfile.TemporaryDirectory(prefix="chilli_yolov7_") as temp_dir:
        temp_path = Path(temp_dir)
        image_path = temp_path / "upload.jpg"
        output_dir = temp_path / "results"
        image.save(image_path, format="JPEG")

        command = [
            interpreter,
            str(detector),
            "--weights", str(weights),
            "--source", str(image_path),
            "--img-size", "640",
            "--device", "cpu",
            "--save-txt",
            "--save-conf",
            "--no-trace",
            "--project", str(output_dir),
            "--name", "predict",
            "--exist-ok",
        ]
        result = subprocess.run(
            command,
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode:
            details = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError(
                f"YOLOv7 inference failed with exit code "
                f"{result.returncode}: {details}"
            )

        prediction_dir = output_dir / "predict"
        labels_path = prediction_dir / "labels" / "upload.txt"
        annotated_path = prediction_dir / "upload.jpg"
        if not annotated_path.is_file():
            raise RuntimeError(
                f"YOLOv7 did not save its annotated image. "
                f"Runner output: {result.stdout.strip()}"
            )
        annotated_image = Image.open(annotated_path).convert("RGB")
        if not labels_path.is_file():
            return annotated_image, []

        detections = []
        for line_number, line in enumerate(
            labels_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            values = line.split()
            if len(values) != 6:
                raise ValueError(
                    f"Malformed YOLOv7 detection output at "
                    f"{labels_path}:{line_number}"
                )
            class_id = int(values[0])
            if class_id < 0 or class_id >= len(class_names):
                raise ValueError(
                    f"YOLOv7 class id {class_id} is missing from {data_yaml}"
                )
            x_center, y_center, width, height, confidence = map(float, values[1:])
            detections.append({
                "Class": class_names[class_id].replace("_", " "),
                "Confidence": confidence,
                "Box (normalized xywh)": (
                    f"{x_center:.3f}, {y_center:.3f}, "
                    f"{width:.3f}, {height:.3f}"
                ),
            })

        return annotated_image, detections


try:
    WEIGHTS = resolve_model_path(selected_model)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()


if WEIGHTS is None:

    st.warning(
        f"No {selected_model} checkpoint is available yet."
    )

    st.code(
        f"Expected location: {config['directory']}\\best.pt "
        f"(or {config['directory']}\\last.pt)"
    )
    if selected_model == "YOLOv7":
        st.caption(
            "The app also searches external/yolov7/runs/train/**/weights/"
            "best.pt and falls back to last.pt."
        )

    if selected_model == "YOLOv8":

        st.info("Train YOLOv8 classification first.")

        st.code(
            "python scripts/train_yolov8.py "
            "--data dataset --epochs 30 --imgsz 224 --batch 4"
        )

    elif selected_model == "YOLOv5":

        st.info(
            "Train a YOLOv5 classification model first, or set "
            "CHILLI_YOLOV5_MODEL to an existing checkpoint."
        )

    else:

        st.info(
            "Official YOLOv7 is an object detector and requires genuine "
            "bounding-box annotations. The available folder dataset only "
            "has image-level disease labels. The existing generated proxy "
            "labels will not be used. Annotate real target boxes and keep "
            "the matching data.yaml beside the trained checkpoint."
        )
        st.caption(
            "Do not run the example as-is. Replace the sample path with the "
            "full path to your real annotated dataset's data.yaml. The "
            "current dataset cannot train YOLOv7."
        )
        st.code(
            r"$annotatedDataYaml = 'C:\replace\with\your\annotated_dataset\data.yaml'" "\n"
            r".\.venv-yolov7\Scripts\python.exe .\scripts\train_yolov7.py "
            r"--repo .\external\yolov7 --data $annotatedDataYaml "
            r"--epochs 30 --img 416 --batch 1 --device cpu"
        )

    st.stop()

if WEIGHTS.name == "last.pt":
    st.warning(
        "Using last.pt because no best.pt checkpoint was found. "
        "This may be an incomplete training run."
    )


# ==========================================
# LOAD MODEL
# ==========================================

try:

    if selected_model == "YOLOv7":
        model = None
    else:
        model = load_model(selected_model, str(WEIGHTS))

except Exception as exc:

    st.error(
        f"Unable to load {selected_model} checkpoint."
    )

    st.caption(str(exc))

    st.stop()


# ==========================================
# IMAGE UPLOAD
# ==========================================

st.subheader("Upload Chilli Leaf Image")

file = st.file_uploader(
    "Choose chilli leaf image",
    type=["jpg", "jpeg", "png", "webp"]
)


# ==========================================
# DISEASE PREDICTION
# ==========================================

if file:

    image = Image.open(file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Chilli Leaf",
        alt="Uploaded chilli leaf",
        width="stretch"
    )

    if st.button(
        "Predict Disease",
        type="primary",
        width="stretch"
    ):

        with st.spinner(
            f"Analysing image using {selected_model} on CPU..."
        ):

            inference_start = time.perf_counter()

            try:

                if selected_model == "YOLOv5":
                    predictions = predict_yolov5(model[0], model[1], image)
                elif selected_model == "YOLOv7":
                    annotated_image, detections = predict_yolov7(
                        WEIGHTS,
                        image,
                    )
                    class_scores = {}
                    for detection in detections:
                        class_name = detection["Class"]
                        class_scores[class_name] = max(
                            class_scores.get(class_name, 0.0),
                            detection["Confidence"],
                        )
                    predictions = sorted(
                        class_scores.items(),
                        key=lambda item: item[1],
                        reverse=True,
                    )[:5]
                else:
                    result = model.predict(
                        image,
                        device="cpu",
                        verbose=False
                    )[0]

                    if result.probs is None:
                        st.error(
                            "This checkpoint is not a classification model."
                        )
                        st.stop()

                    probs = result.probs
                    predictions = [
                        (
                            result.names[int(index)],
                            float(probs.data[int(index)]),
                        )
                        for index in probs.top5
                    ]

            except Exception as exc:

                st.error(f"Prediction failed: {exc}")
                st.stop()

            inference_ms = (time.perf_counter() - inference_start) * 1000

        st.metric("Inference time (CPU)", f"{inference_ms:.0f} ms")
        st.caption(
            "Real-time here means a single-image round trip measured on "
            "this machine's CPU, not a fixed guaranteed speed - GPU or "
            "mobile-exported runtimes will differ."
        )

        if selected_model == "YOLOv7":
            st.subheader("YOLOv7 detections")
            st.image(
                annotated_image,
                caption="Image with YOLOv7 bounding boxes",
                alt="YOLOv7 detections drawn on the uploaded chilli leaf",
                width="stretch",
            )
            if detections:
                st.metric("Detected objects", len(detections))
                st.dataframe(
                    detections,
                    hide_index=True,
                    width="stretch",
                )

        if not predictions:

            st.warning(
                "No disease objects were detected. A detection model cannot "
                "classify the full image when it finds no annotated objects."
            )

        else:

            label, confidence = predictions[0]

            st.success(
                "Disease detection completed."
                if selected_model == "YOLOv7"
                else "Disease prediction completed."
            )

            st.subheader(
                f"Prediction: {label.replace('_', ' ')}"
            )

            st.metric(
                "Detection confidence" if selected_model == "YOLOv7"
                else "Model Confidence",
                f"{confidence * 100:.2f}%"
            )

            if selected_model != "YOLOv7":
                st.subheader("Top 5 Predictions")
                st.table([
                    {
                        "Class": class_name.replace("_", " "),
                        "Confidence": f"{class_confidence * 100:.2f}%"
                    }
                    for class_name, class_confidence in predictions
                ])

            st.caption(
                "AI screening result only. "
                "Confirm uncertain cases with an agricultural expert."
            )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Chilli Leaf Disease Detection | "
    "MCA Deep Learning Project | Python + YOLO"
)
