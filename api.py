import logging
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from werkzeug.exceptions import RequestEntityTooLarge
from ultralytics import YOLO

from model_paths import resolve_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_CONFIGS = {
    "YOLOv5": {
        "directory": "models/yolov5",
        "run_roots": ["runs/train-cls", "external/yolov5/runs/train-cls"],
        "environment": "CHILLI_YOLOV5_MODEL",
    },
    "YOLOv8": {
        "directory": "models/yolov8",
        "run_roots": ["runs/classify"],
        "environment": "CHILLI_YOLOV8_MODEL",
    },
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def load_model(model_name, weights_path):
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

        model = DetectMultiBackend(weights_path, device=torch.device("cpu"))
        model.eval()
        return model, classify_transforms(224)

    return YOLO(weights_path)


def resolve_model_checkpoint(model_name):
    config = MODEL_CONFIGS[model_name]
    configured_path = os.getenv(config["environment"])
    if model_name == "YOLOv8":
        configured_path = configured_path or os.getenv("CHILLI_MODEL")
    return resolve_checkpoint(
        PROJECT_ROOT,
        config["directory"],
        config["run_roots"],
        configured_path=configured_path,
    )


@app.get("/")
def homepage():
    return send_from_directory(PROJECT_ROOT, "index.html")


@app.get("/style.css")
def stylesheet():
    return send_from_directory(PROJECT_ROOT, "style.css")


@app.get("/script.js")
def javascript():
    return send_from_directory(PROJECT_ROOT, "script.js")


@app.errorhandler(RequestEntityTooLarge)
def image_too_large(_error):
    return jsonify(error="Image is larger than the 10 MB upload limit."), 413


@app.post("/predict")
def predict():
    model_name = request.form.get("model", "")
    if model_name not in {"YOLOv5", "YOLOv7", "YOLOv8"}:
        return jsonify(error="Choose YOLOv5, YOLOv7 or YOLOv8."), 400

    image_file = request.files.get("image")
    if image_file is None or not image_file.filename:
        return jsonify(error="Upload an image using the 'image' field."), 400

    if model_name == "YOLOv7":
        return jsonify(
            error=(
                "YOLOv7 detection requires a trained checkpoint and genuine "
                "bounding-box annotations. The available project dataset has "
                "image-level labels only."
            )
        ), 503

    try:
        with Image.open(image_file.stream) as uploaded_image:
            image = uploaded_image.convert("RGB")
            image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return jsonify(error="The uploaded file is not a valid supported image."), 400

    try:
        checkpoint = resolve_model_checkpoint(model_name)
        if checkpoint is None:
            return jsonify(
                error=(
                    f"No {model_name} checkpoint was found. Train a model or "
                    f"set {MODEL_CONFIGS[model_name]['environment']} to its "
                    "checkpoint path."
                )
            ), 503

        model_resource = load_model(model_name, str(checkpoint))
        started = time.perf_counter()
        if model_name == "YOLOv5":
            model, transform = model_resource
            image_tensor = transform(np.asarray(image)).unsqueeze(0).to(model.device)
            with torch.inference_mode():
                logits = model(image_tensor)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            probabilities = torch.softmax(logits, dim=1)[0].cpu()
            class_index = int(torch.argmax(probabilities))
            prediction = {
                "class": model.names[class_index],
                "confidence": float(probabilities[class_index]),
            }
        else:
            result = model_resource.predict(image, device="cpu", verbose=False)[0]
            if result.probs is None:
                return jsonify(
                    error="The configured YOLOv8 checkpoint is not a classification model."
                ), 422
            class_index = int(result.probs.top1)
            prediction = {
                "class": result.names[class_index],
                "confidence": float(result.probs.top1conf),
            }
        inference_ms = (time.perf_counter() - started) * 1000

        return jsonify({
            "model": model_name,
            "prediction": prediction,
            "inference_ms": round(inference_ms, 2),
        })
    except Exception:
        logger.exception("%s prediction failed", model_name)
        return jsonify(
            error=f"{model_name} prediction failed. Check the server log for details."
        ), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
