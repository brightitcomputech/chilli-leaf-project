from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

import api


def image_upload():
    image = BytesIO()
    Image.new("RGB", (8, 8), color="green").save(image, format="PNG")
    image.seek(0)
    return image


def test_predict_requires_an_image():
    response = api.app.test_client().post(
        "/predict",
        data={"model": "YOLOv8"},
    )

    assert response.status_code == 400
    assert "image" in response.get_json()["error"].lower()


def test_predict_reports_yolov7_needs_real_detection_annotations():
    response = api.app.test_client().post(
        "/predict",
        data={
            "model": "YOLOv7",
            "image": (image_upload(), "leaf.png"),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 503
    assert "bounding-box annotations" in response.get_json()["error"]


def test_predict_formats_the_configured_model_result(monkeypatch):
    class FakeModel:
        def predict(self, image, device, verbose):
            assert image.mode == "RGB"
            assert device == "cpu"
            assert verbose is False
            return [SimpleNamespace(
                names={2: "Healthy_Leaf"},
                probs=SimpleNamespace(top1=2, top1conf=0.875),
            )]

    monkeypatch.setattr(api, "resolve_model_checkpoint", lambda _name: Path("best.pt"))
    monkeypatch.setattr(api, "load_model", lambda _name, _path: FakeModel())

    response = api.app.test_client().post(
        "/predict",
        data={
            "model": "YOLOv8",
            "image": (image_upload(), "leaf.png"),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert response.get_json()["prediction"] == {
        "class": "Healthy_Leaf",
        "confidence": 0.875,
    }
    assert response.get_json()["inference_ms"] >= 0


def test_predict_uses_yolov5_classification_checkpoint(monkeypatch):
    class FakeTensor:
        def unsqueeze(self, _dimension):
            return self

        def to(self, _device):
            return self

    class FakeTransform:
        def __call__(self, _image):
            return FakeTensor()

    class FakeModel:
        names = {1: "Powdery_Mildew"}
        device = "cpu"

        def __call__(self, _image):
            import torch

            return torch.tensor([[0.1, 0.9]])

    monkeypatch.setattr(api, "resolve_model_checkpoint", lambda _name: Path("best.pt"))
    monkeypatch.setattr(
        api,
        "load_model",
        lambda _name, _path: (FakeModel(), FakeTransform()),
    )

    response = api.app.test_client().post(
        "/predict",
        data={
            "model": "YOLOv5",
            "image": (image_upload(), "leaf.png"),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    prediction = response.get_json()["prediction"]
    assert prediction["class"] == "Powdery_Mildew"
    assert prediction["confidence"] == pytest.approx(0.6899744868)
