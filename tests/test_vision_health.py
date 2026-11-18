import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from vision import health


class VisionHealthTests(unittest.TestCase):
    def setUp(self):
        health.clear_vision_health_cache()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.checkpoint = Path(self.temp_dir.name) / "best_model.pt"

    def tearDown(self):
        self.temp_dir.cleanup()
        health.clear_vision_health_cache()

    def _write_checkpoint(self):
        self.checkpoint.write_bytes(b"test checkpoint")

    def test_missing_checkpoint_reports_error_mode(self):
        result = health.get_vision_health(self.checkpoint)
        self.assertEqual(result["mode"], "error")
        self.assertEqual(result["error"], "CHECKPOINT_NOT_FOUND")

    def test_dependency_missing_is_preserved(self):
        self._write_checkpoint()
        failure = health._failure("DEPENDENCY_MISSING", "No module named torch", self.checkpoint)
        with mock.patch.object(health, "_probe", return_value=failure):
            result = health.get_vision_health(self.checkpoint)
        self.assertEqual(result["error"], "DEPENDENCY_MISSING")
        self.assertFalse(result["ready"])

    def test_invalid_checkpoint_is_preserved(self):
        self._write_checkpoint()
        failure = health._failure("CHECKPOINT_INVALID", "corrupt archive", self.checkpoint)
        with mock.patch.object(health, "_probe", return_value=failure):
            result = health.get_vision_health(self.checkpoint)
        self.assertEqual(result["error"], "CHECKPOINT_INVALID")

    def test_model_load_failure_is_preserved(self):
        self._write_checkpoint()
        failure = health._failure("MODEL_LOAD_FAILED", "state mismatch", self.checkpoint)
        with mock.patch.object(health, "_probe", return_value=failure):
            result = health.get_vision_health(self.checkpoint)
        self.assertEqual(result["error"], "MODEL_LOAD_FAILED")

    def test_inference_failure_is_preserved(self):
        self._write_checkpoint()
        failure = health._failure("INFERENCE_FAILED", "transform failed", self.checkpoint)
        with mock.patch.object(health, "_probe", return_value=failure):
            result = health.get_vision_health(self.checkpoint)
        self.assertEqual(result["error"], "INFERENCE_FAILED")

    def test_success_is_cached_and_invalidated_when_checkpoint_changes(self):
        self._write_checkpoint()
        success = {
            "ready": True,
            "mode": "vision",
            "model_version": "resnet18-v1",
            "device": "cpu",
            "checkpoint": str(self.checkpoint),
        }
        with mock.patch.object(health, "_probe", return_value=success) as probe:
            self.assertEqual(health.get_vision_health(self.checkpoint)["mode"], "vision")
            self.assertEqual(health.get_vision_health(self.checkpoint)["model_version"], "resnet18-v1")
            self.assertEqual(probe.call_count, 1)
            self.checkpoint.write_bytes(b"changed checkpoint")
            os.utime(self.checkpoint, None)
            self.assertEqual(health.get_vision_health(self.checkpoint)["device"], "cpu")
            self.assertEqual(probe.call_count, 2)

    def test_cli_main_returns_exit_code_based_on_readiness(self):
        self.assertEqual(health.main(["--checkpoint", str(self.checkpoint)]), 1)
        self._write_checkpoint()
        with mock.patch.object(
            health,
            "_probe",
            return_value={"ready": True, "mode": "vision", "model_version": "resnet18-v1", "device": "cpu"},
        ):
            self.assertEqual(health.main(["--checkpoint", str(self.checkpoint)]), 0)


if __name__ == "__main__":
    unittest.main()
