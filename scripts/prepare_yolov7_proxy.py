import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Deprecated: this project no longer creates proxy YOLOv7 boxes."
    )
    parser.add_argument("--source", default="dataset")
    parser.add_argument("--output", default="dataset_yolov7")
    parser.parse_args()
    raise SystemExit(
        "Proxy-label generation is disabled. Existing dataset_yolov7 files "
        "were left untouched. Annotate genuine object boxes and use "
        "scripts/train_yolov7.py with that dataset's data.yaml."
    )


if __name__ == "__main__":
    main()
