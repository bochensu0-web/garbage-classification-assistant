"""Final delivery check entry point."""

from __future__ import annotations

import compileall
import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PYTHON_SOURCES = [
    "final_integration.py",
    "final_server.py",
    "integration_backend.py",
    "server.py",
    "llm_service",
    "vision",
    "tests",
]
NODE_TESTS = [
    "tests/logic.test.js",
    "tests/ui-structure.test.js",
    "tests/app-behavior.test.js",
]
VISION_TEST_DEPENDENCIES = ("torch", "torchvision", "PIL")


def missing_vision_test_dependencies() -> list[str]:
    """Return optional packages required by the full vision test suite."""

    return [name for name in VISION_TEST_DEPENDENCIES if importlib.util.find_spec(name) is None]


def compile_project_sources() -> bool:
    ok = True
    for item in PYTHON_SOURCES:
        path = ROOT / item
        if path.is_dir():
            ok = compileall.compile_dir(path, quiet=1, maxlevels=8) and ok
        elif path.exists():
            ok = compileall.compile_file(path, quiet=1) and ok
    return ok


def run_python_tests() -> unittest.result.TestResult:
    suite = unittest.TestSuite()
    loader = unittest.defaultTestLoader
    suite.addTests(loader.discover(str(ROOT / "tests"), pattern="test_*.py"))
    missing = missing_vision_test_dependencies()
    if missing:
        print(f"Vision tests skipped; missing dependencies: {', '.join(missing)}")
    else:
        suite.addTests(loader.discover(str(ROOT / "vision" / "tests"), pattern="test_*.py"))
    return unittest.TextTestRunner(verbosity=2).run(suite)


def run_node_tests() -> bool:
    if subprocess.run(["node", "--version"], capture_output=True).returncode != 0:
        print("Node.js unavailable; JavaScript tests skipped.")
        return True
    completed = subprocess.run(["node", "--test", *NODE_TESTS], cwd=ROOT)
    return completed.returncode == 0


def main() -> int:
    os.chdir(ROOT)
    syntax_ok = compile_project_sources()
    python_result = run_python_tests()
    node_ok = run_node_tests()

    from final_integration import get_health

    print("\nService health:")
    print(json.dumps(get_health(), ensure_ascii=False, indent=2))
    return 0 if syntax_ok and python_result.wasSuccessful() and node_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
