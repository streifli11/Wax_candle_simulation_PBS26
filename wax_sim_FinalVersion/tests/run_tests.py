"""
Dependency-free test runner. Works with or without pytest installed.

    python tests/run_tests.py            # run all tests
    python tests/run_tests.py kernels    # run tests whose module name contains 'kernels'

Under pytest you can equally run:  python -m pytest tests -q
"""
import importlib.util
import os
import pathlib
import sys
import time
import traceback

TESTS_DIR = pathlib.Path(__file__).resolve().parent
# The tests compare NumPy arrays, so they always run on the CPU backend.
os.environ["WAX_BACKEND"] = "numpy"
sys.path.insert(0, str(TESTS_DIR.parent))


def main(pattern=""):
    files = sorted(TESTS_DIR.glob("test_*.py"))
    passed, failed = 0, []
    for path in files:
        if pattern and pattern not in path.stem:
            continue
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in sorted(dir(module)):
            if not name.startswith("test_"):
                continue
            func = getattr(module, name)
            t0 = time.time()
            try:
                func()
                passed += 1
                print(f"PASS  {path.stem}::{name}  ({time.time() - t0:.1f}s)")
            except Exception:
                failed.append(f"{path.stem}::{name}")
                print(f"FAIL  {path.stem}::{name}")
                traceback.print_exc()
    print(f"\n{passed} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else ""))
