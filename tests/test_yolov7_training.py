import tempfile
import unittest
from pathlib import Path

from yolov7_data import normalized_detection_data, validate_detection_dataset


class ValidateDetectionDatasetTests(unittest.TestCase):
    def _create_dataset(self, root, box):
        for split in ("train", "val"):
            image_dir = root / "images" / split
            label_dir = root / "labels" / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            (image_dir / "leaf.jpg").write_bytes(b"test")
            (label_dir / "leaf.txt").write_text(
                f"0 {box}\n",
                encoding="utf-8",
            )
        data_yaml = root / "data.yaml"
        data_yaml.write_text(
            "path: .\n"
            "train: images/train\n"
            "val: images/val\n"
            "nc: 1\n"
            "names: [disease]\n",
            encoding="utf-8",
        )
        return data_yaml

    def test_rejects_identical_full_image_proxy_boxes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_yaml = self._create_dataset(
                Path(temp_dir),
                "0.5 0.5 0.98 0.98",
            )
            with self.assertRaisesRegex(ValueError, "proxy-label dataset"):
                validate_detection_dataset(data_yaml)

    def test_accepts_real_bounding_box_labels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_yaml = self._create_dataset(
                Path(temp_dir),
                "0.5 0.5 0.4 0.3",
            )
            dataset = validate_detection_dataset(data_yaml)
            self.assertEqual(dataset, ["disease"])

    def test_normalizes_relative_paths_for_official_yolov7(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_yaml = self._create_dataset(root, "0.5 0.5 0.4 0.3")
            data = normalized_detection_data(data_yaml)
            self.assertEqual(Path(data["path"]), root.resolve())
            self.assertEqual(
                Path(data["train"]),
                (root / "images" / "train").resolve(),
            )


if __name__ == "__main__":
    unittest.main()
