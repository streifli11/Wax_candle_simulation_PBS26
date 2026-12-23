"""pytest setup: the tests compare NumPy arrays, so they always run on the CPU backend."""
import os

os.environ["WAX_BACKEND"] = "numpy"
