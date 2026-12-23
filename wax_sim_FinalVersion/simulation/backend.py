"""
Array backend: NumPy on the CPU, or CuPy on an NVIDIA GPU when one is available.

All particle arrays and every heavy per-step computation (neighbour search, SPH forces, heat conduction,
bonds, colour mixing, collisions) use `xp`, which is `numpy` or `cupy`. The two have the same API, so the
physics code is written once.

Selection (decided once, when the package is first imported):
    WAX_BACKEND=auto    (default) CuPy if it is installed and a working CUDA device exists, else NumPy
    WAX_BACKEND=numpy   force the CPU
    WAX_BACKEND=cupy    force the GPU (error if it is not usable)
    WAX_BACKEND=taichi  NumPy arrays, with each substep compiled by Taichi (CPU); see taichi_engine.py
    WAX_BACKEND=taichi-gpu  the same on an NVIDIA GPU through Taichi's CUDA backend
`python main.py --backend ...` and `python view.py --backend ...` set the variable for you.

Install the GPU build that matches your CUDA version, e.g.  pip install cupy-cuda12x
"""
import os

import numpy as np


def _load_cupy():
    """Return (cupy, None) if a CUDA device works, else (None, reason)."""
    try:
        import cupy
        if cupy.cuda.runtime.getDeviceCount() < 1:
            return None, "no CUDA device found"
        int(cupy.arange(8).sum())          # smoke test: compiles and runs a kernel
        return cupy, None
    except Exception as exc:               # ImportError, CUDA runtime/driver errors, missing NVRTC ...
        return None, f"{type(exc).__name__}: {exc}"


_choice = os.environ.get("WAX_BACKEND", "auto").strip().lower()
if _choice not in ("auto", "numpy", "cupy", "taichi", "taichi-gpu"):
    raise ValueError("WAX_BACKEND must be auto, numpy, cupy, taichi or taichi-gpu")

_taichi = _choice in ("taichi", "taichi-gpu")
taichi_gpu = _choice == "taichi-gpu"
if _choice == "numpy" or _taichi:
    _cupy, _reason = None, f"disabled by WAX_BACKEND={_choice}"
else:
    _cupy, _reason = _load_cupy()
if _taichi:
    import taichi  # noqa: F401  (fail here, with a clear error, if it is not installed)
if _choice == "cupy" and _cupy is None:
    raise RuntimeError(f"WAX_BACKEND=cupy but the GPU backend is not usable: {_reason}")

xp = _cupy if _cupy is not None else np
name = "cupy" if _cupy is not None else ("taichi" if _taichi else "numpy")
on_gpu = _cupy is not None
fallback_reason = _reason if (_cupy is None and _choice == "auto") else None


def to_numpy(a):
    """Host (NumPy) copy of a backend array; no copy for NumPy."""
    if on_gpu and hasattr(a, "get"):
        return a.get()
    return np.asarray(a)


def describe():
    if on_gpu:
        props = _cupy.cuda.runtime.getDeviceProperties(0)
        gpu = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
        return f"cupy (GPU: {gpu})"
    if name == "taichi":
        return "taichi (GPU, CUDA)" if taichi_gpu else "taichi (CPU, compiled)"
    why = f" ({fallback_reason})" if fallback_reason else ""
    return f"numpy (CPU){why}"
