"""Export a trained classification checkpoint for mobile-friendly deployment.

YOLOv8-cls -> ONNX and TFLite via Ultralytics' built-in exporter.
YOLOv5-cls -> ONNX and TFLite via the official yolov5/export.py (needs --repo).

Mobile apps (Android/iOS) and on-device runtimes generally want ONNX or
TFLite rather than a raw PyTorch .pt file, and a smaller input size (e.g.
160-224px) keeps inference fast on a phone CPU.

Examples:
    python scripts/export_mobile.py --model yolov8 --weights models/yolov8/best.pt
    python scripts/export_mobile.py --model yolov5 --weights models/yolov5/best.pt --repo external/yolov5
"""
import argparse
import subprocess
import sys
from pathlib import Path


def export_yolov8(weights, imgsz, formats):
    from ultralytics import YOLO

    model = YOLO(weights)
    outputs = []
    for fmt in formats:
        print(f'Exporting YOLOv8 -> {fmt} (imgsz={imgsz})')
        path = model.export(format=fmt, imgsz=imgsz)
        outputs.append(path)
    return outputs


def export_yolov5(weights, imgsz, formats, repo):
    repo = Path(repo).resolve()
    exporter = repo / 'export.py'
    if not exporter.is_file():
        raise SystemExit(f'YOLOv5 export.py not found: {exporter}. Clone https://github.com/ultralytics/yolov5')

    cmd = [
        sys.executable, str(exporter),
        '--weights', str(Path(weights).resolve()),
        '--img-size', str(imgsz),
        '--include', *formats,
        '--device', 'cpu',
    ]
    print('Running:', ' '.join(cmd))
    subprocess.run(cmd, cwd=repo, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, choices=['yolov5', 'yolov8'])
    p.add_argument('--weights', required=True, help='Path to the trained best.pt checkpoint')
    p.add_argument('--imgsz', type=int, default=224, help='Smaller (e.g. 160) is faster on mobile, at some accuracy cost')
    p.add_argument('--formats', nargs='+', default=['onnx', 'tflite'], help='Export targets, e.g. onnx tflite coreml')
    p.add_argument('--repo', default='external/yolov5', help='YOLOv5 repo path (only used with --model yolov5)')
    a = p.parse_args()

    if a.model == 'yolov8':
        export_yolov8(a.weights, a.imgsz, a.formats)
    else:
        export_yolov5(a.weights, a.imgsz, a.formats, a.repo)

    print(
        'Exported file(s) sit next to the source checkpoint. Bundle the '
        '.tflite (Android) or .onnx/.mlmodel (iOS, via onnx-coreml/coremltools) '
        'into your mobile app rather than the raw .pt file.'
    )


if __name__ == '__main__':
    main()
