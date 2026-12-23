"""
Starts Taichi once, for the physics (simulation/taichi_engine.py) and the surface (rendering/taichi_surface.py).

--backend taichi      CPU
--backend taichi-gpu  NVIDIA GPU through CUDA (needs only the graphics driver, not the CUDA toolkit)

WAX_TAICHI_THREADS sets the number of CPU threads (default: 4, or fewer on a smaller machine).
"""
import os

import taichi as ti

from . import backend

_threads = int(os.environ.get("WAX_TAICHI_THREADS", "0")) or min(4, os.cpu_count() or 1)
ti.init(arch=ti.cuda if backend.taichi_gpu else ti.cpu, default_fp=ti.f64, offline_cache=True,
        cpu_max_num_threads=_threads)

# Taichi falls back to the CPU with only a warning. Fail instead, so a "GPU" timing is really a GPU timing.
if backend.taichi_gpu and ti.lang.impl.current_cfg().arch != ti.cuda:
    raise RuntimeError("--backend taichi-gpu: no usable CUDA device. Use --backend taichi (CPU).")

VEC = ti.types.ndarray(dtype=ti.f64, ndim=2)      # (n, 3)
ARR = ti.types.ndarray(dtype=ti.f64, ndim=1)
GRID = ti.types.ndarray(dtype=ti.f64, ndim=3)
FACES = ti.types.ndarray(dtype=ti.i32, ndim=2)    # (triangles, 3)
