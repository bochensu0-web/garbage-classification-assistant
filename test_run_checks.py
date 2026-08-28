import unittest
from unittest import mock

import run_checks


class RunChecksTests(unittest.TestCase):
    def test_reports_missing_vision_test_dependencies(self):
        with mock.patch("run_checks.importlib.util.find_spec") as find_spec:
            find_spec.side_effect = lambda name: None if name == "torch" else object()

            self.assertEqual(run_checks.missing_vision_test_dependencies(), ["torch"])

    def test_reports_no_missing_dependencies_when_all_are_available(self):
        with mock.patch("run_checks.importlib.util.find_spec", return_value=object()):
            self.assertEqual(run_checks.missing_vision_test_dependencies(), [])


if __name__ == "__main__":
    unittest.main()
