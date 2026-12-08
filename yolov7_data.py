from pathlib import Path

import yaml


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
FULL_IMAGE_BOX = (0.5, 0.5, 0.98, 0.98)


def _resolve_data_path(value, dataset_root):
    if isinstance(value, list):
        raise ValueError("YOLOv7 train/val paths must each name one image directory.")
    path = Path(value)
    return path.resolve() if path.is_absolute() else (dataset_root / path).resolve()


def _label_path_for_image(image_path):
    parts = list(image_path.parent.parts)
    image_directory_index = next(
        (
            index
            for index in range(len(parts) - 1, -1, -1)
            if parts[index].lower() == "images"
        ),
        None,
    )
    if image_directory_index is None:
        raise ValueError(
            f"Image path must be inside an 'images' directory: {image_path}"
        )
    parts[image_directory_index] = "labels"
    return Path(*parts) / f"{image_path.stem}.txt"


def normalized_detection_data(data_yaml):
    data_yaml = Path(data_yaml).resolve()
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Dataset YAML must contain a mapping: {data_yaml}")

    dataset_root = _resolve_data_path(data.get("path", "."), data_yaml.parent)
    data["path"] = str(dataset_root)
    for split in ("train", "val", "test"):
        if data.get(split):
            data[split] = str(_resolve_data_path(data[split], dataset_root))
    return data


def validate_detection_dataset(data_yaml):
    data_yaml = Path(data_yaml).resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Dataset YAML must contain a mapping: {data_yaml}")

    names = data.get("names")
    if isinstance(names, dict):
        names = [names[key] for key in sorted(names, key=lambda value: int(value))]
    if not isinstance(names, list) or not names:
        raise ValueError("Dataset YAML must define a non-empty 'names' list.")
    if int(data.get("nc", len(names))) != len(names):
        raise ValueError("'nc' must match the number of entries in 'names'.")

    dataset_root = _resolve_data_path(data.get("path", "."), data_yaml.parent)
    total_labels = 0
    full_image_labels = 0

    for split in ("train", "val"):
        image_dir_value = data.get(split)
        if not image_dir_value:
            raise ValueError(f"Dataset YAML is missing the '{split}' image path.")
        image_dir = _resolve_data_path(image_dir_value, dataset_root)
        if not image_dir.is_dir():
            raise FileNotFoundError(f"{split} image directory not found: {image_dir}")

        images = [
            path for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not images:
            raise ValueError(f"No images found in {split} directory: {image_dir}")

        for image_path in images:
            label_path = _label_path_for_image(image_path)
            if not label_path.is_file():
                raise FileNotFoundError(
                    f"Missing YOLO annotation for {image_path}: expected {label_path}"
                )
            for line_number, line in enumerate(
                label_path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != 5:
                    raise ValueError(
                        f"Expected 'class x_center y_center width height' at "
                        f"{label_path}:{line_number}"
                    )
                try:
                    class_id = int(fields[0])
                    box = tuple(float(value) for value in fields[1:])
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid numeric annotation at {label_path}:{line_number}"
                    ) from exc
                if class_id < 0 or class_id >= len(names):
                    raise ValueError(
                        f"Class id {class_id} is outside 0..{len(names) - 1} "
                        f"at {label_path}:{line_number}"
                    )
                if any(value < 0 or value > 1 for value in box):
                    raise ValueError(
                        f"Normalized box values must be in [0, 1] at "
                        f"{label_path}:{line_number}"
                    )
                if box[2] <= 0 or box[3] <= 0:
                    raise ValueError(
                        f"Box width and height must be positive at "
                        f"{label_path}:{line_number}"
                    )
                total_labels += 1
                if box == FULL_IMAGE_BOX:
                    full_image_labels += 1

    if total_labels == 0:
        raise ValueError("No bounding-box annotations found for train/val images.")
    if full_image_labels == total_labels:
        raise ValueError(
            "All annotations are identical full-image boxes. This is the "
            "project's old proxy-label dataset, not genuine YOLOv7 annotations. "
            "Annotate real disease/leaf boxes before training."
        )

    return [str(name) for name in names]
