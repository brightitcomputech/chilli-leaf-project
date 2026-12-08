import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Deprecated: proxy-label YOLOv7 training is disabled."
    )
    parser.parse_args()
    raise SystemExit(
        "Proxy-label training is disabled. Use scripts/train_yolov7.py with "
        "a genuine YOLO detection dataset containing annotated bounding boxes."
    )


if __name__ == "__main__":
    main()
