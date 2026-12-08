import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from model_paths import resolve_checkpoint


class ResolveCheckpointTests(unittest.TestCase):
    def test_best_checkpoint_is_preferred_over_last(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_dir = root / "models" / "yolov7"
            run_weights = root / "external" / "yolov7" / "runs" / "train" / "exp" / "weights"
            model_dir.mkdir(parents=True)
            run_weights.mkdir(parents=True)
            (model_dir / "last.pt").touch()
            best = run_weights / "best.pt"
            best.touch()

            found = resolve_checkpoint(
                root,
                "models/yolov7",
                ["external/yolov7/runs/train"],
            )

            self.assertEqual(found, best.resolve())

    def test_last_checkpoint_is_used_when_no_best_exists(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            run_weights = root / "runs" / "classify" / "exp" / "weights"
            run_weights.mkdir(parents=True)
            last = run_weights / "last.pt"
            last.touch()

            found = resolve_checkpoint(
                root,
                "models/yolov8",
                ["runs/classify"],
            )

            self.assertEqual(found, last.resolve())

    def test_configured_checkpoint_path_is_respected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint = root / "custom.pt"
            checkpoint.touch()

            found = resolve_checkpoint(
                root,
                "models/yolov5",
                [],
                configured_path="custom.pt",
            )

            self.assertEqual(found, checkpoint.resolve())


if __name__ == "__main__":
    unittest.main()
