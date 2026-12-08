import argparse
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from yolov7_data import normalized_detection_data, validate_detection_dataset


def _check_runtime(device):
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError(
            "The official YOLOv7 code in this project requires Python 3.10. "
            "Run this script with .venv-yolov7\\Scripts\\python.exe."
        )

    import numpy as np
    import torch
    import torchvision

    try:
        import tensorboard  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "TensorBoard is required by the official YOLOv7 trainer. "
            "Install external/yolov7/requirements.txt in .venv-yolov7."
        ) from exc

    if np.lib.NumpyVersion(np.__version__) >= "1.24.0":
        raise RuntimeError(
            "Official YOLOv7 uses removed NumPy aliases. Install the "
            "YOLOv7 requirements in its Python 3.10 environment."
        )
    if not torch.__version__.startswith("1.13.1"):
        raise RuntimeError(
            f"Unsupported YOLOv7 PyTorch version: {torch.__version__}. "
            "Use torch 1.13.1+cpu and torchvision 0.14.1+cpu."
        )
    if not torchvision.__version__.startswith("0.14.1"):
        raise RuntimeError(
            f"Unsupported YOLOv7 torchvision version: {torchvision.__version__}. "
            "Use torchvision 0.14.1+cpu."
        )
    if device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device '{device}' was requested, but CUDA is unavailable."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Train official YOLOv7 on a genuine annotated detection dataset."
    )
    parser.add_argument(
        "--repo",
        default=str(PROJECT_ROOT / "external" / "yolov7"),
    )
    parser.add_argument("--data", required=True, help="YOLO detection data.yaml")
    parser.add_argument("--cfg", default="cfg/training/yolov7-tiny.yaml")
    parser.add_argument("--hyp", default="data/hyp.scratch.tiny.yaml")
    parser.add_argument("--weights", default="", help="Optional compatible pretrained checkpoint")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--img", type=int, default=416)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default="chilli_yolov7")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--adam", action="store_true", help="use Adam instead of SGD (official default)")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="e.g. 0.05-0.1 helps on small annotated sets")
    parser.add_argument("--multi-scale", action="store_true", help="vary image size +/-50% each epoch; improves scale robustness, slower on CPU")
    parser.add_argument("--cache-images", action="store_true", help="cache images in RAM for faster CPU epochs (needs enough RAM)")
    parser.add_argument("--image-weights", action="store_true", help="weight image sampling by class performance, useful for class imbalance")
    parser.add_argument("--resume", action="store_true", help="resume the most recent interrupted run for --name")
    args = parser.parse_args()

    if args.epochs < 1 or args.img < 32 or args.batch < 1:
        parser.error("--epochs, --img, and --batch must be positive.")

    data_yaml = Path(args.data)
    if not data_yaml.is_absolute():
        data_yaml = PROJECT_ROOT / data_yaml
    data_yaml = data_yaml.resolve()
    if not data_yaml.is_file():
        parser.error(
            f"YOLOv7 data.yaml was not found: {data_yaml}. Replace the "
            "example --data path with the full path to an existing data.yaml "
            "for a genuinely box-annotated dataset."
        )
    validate_detection_dataset(data_yaml)

    repo = Path(args.repo)
    if not repo.is_absolute():
        repo = PROJECT_ROOT / repo
    repo = repo.resolve()
    trainer = repo / "train.py"
    cfg = Path(args.cfg)
    cfg = cfg if cfg.is_absolute() else repo / cfg
    hyp = Path(args.hyp)
    hyp = hyp if hyp.is_absolute() else repo / hyp
    if not trainer.is_file():
        raise FileNotFoundError(f"Official YOLOv7 trainer not found: {trainer}")
    if not cfg.is_file():
        raise FileNotFoundError(f"YOLOv7 model configuration not found: {cfg}")
    if not hyp.is_file():
        raise FileNotFoundError(f"YOLOv7 hyperparameter file not found: {hyp}")

    weights = ""
    if args.weights:
        weights_path = Path(args.weights)
        if not weights_path.is_absolute():
            weights_path = PROJECT_ROOT / weights_path
        weights_path = weights_path.resolve()
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"Initial weights not found: {weights_path}. "
                "Provide a real compatible checkpoint or omit --weights to train from scratch."
            )
        weights = str(weights_path)

    _check_runtime(args.device)

    project = repo / "runs" / "train"
    run_name = args.name
    run_dir = project / run_name
    if run_dir.exists():
        run_name = f"{args.name}_{datetime.now():%Y%m%d_%H%M%S}"
        run_dir = project / run_name

    with tempfile.TemporaryDirectory(prefix="chilli_yolov7_data_") as temp_dir:
        training_data_yaml = Path(temp_dir) / "data.yaml"
        training_data_yaml.write_text(
            yaml.safe_dump(
                normalized_detection_data(data_yaml),
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        command = [
            sys.executable,
            str(trainer),
            "--workers", str(args.workers),
            "--device", args.device,
            "--batch-size", str(args.batch),
            "--data", str(training_data_yaml),
            "--img-size", str(args.img), str(args.img),
            "--cfg", str(cfg),
            "--hyp", str(hyp),
            "--weights", weights,
            "--name", run_name,
            "--project", str(project),
            "--epochs", str(args.epochs),
            "--seed", str(args.seed),
            "--label-smoothing", str(args.label_smoothing),
        ]
        if args.adam:
            command.append("--adam")
        if args.multi_scale:
            command.append("--multi-scale")
        if args.cache_images:
            command.append("--cache-images")
        if args.image_weights:
            command.append("--image-weights")
        if args.resume:
            command.append("--resume")
        print("Training with official YOLOv7:", " ".join(command))
        subprocess.run(command, cwd=repo, check=True)

        best = run_dir / "weights" / "best.pt"
        last = run_dir / "weights" / "last.pt"
        if not best.is_file() and not last.is_file():
            raise RuntimeError(
                f"YOLOv7 training finished without producing best.pt or last.pt "
                f"under {run_dir / 'weights'}."
            )

        (run_dir / "data.yaml").write_text(
            training_data_yaml.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    print(f"Training output: {run_dir}")
    print(f"Best checkpoint: {best if best.is_file() else 'not produced'}")
    print(f"Last checkpoint: {last if last.is_file() else 'not produced'}")


if __name__ == "__main__":
    main()
