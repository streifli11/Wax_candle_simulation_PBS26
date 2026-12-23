"""
Taichi versions of the surface steps, used with --backend taichi or taichi-gpu.

Splatting, Taubin smoothing, vertex normals and vertex colouring follow surface_reconstruction.py and
WaxViewer._vertex_dye; tests/test_taichi.py checks that the results agree. Marching cubes stays in
scikit-image, which is already compiled code.

Loops that add into shared entries use "+=", which Taichi makes atomic, so they are also safe on a GPU.
They are marked serial because on the CPU one thread is faster than several threads contending.
"""
import math

import numpy as np
import taichi as ti

from simulation.taichi_runtime import ARR, FACES, GRID, VEC


@ti.kernel
def _splat_kernel(pos: VEC, field: GRID, lx: ti.f64, ly: ti.f64, lz: ti.f64, g: ti.f64, h: ti.f64,
                  volume: ti.f64, rad: ti.i32):
    coeff = 315.0 / (64.0 * math.pi * h ** 9)
    ti.loop_config(serialize=True)
    for p in range(pos.shape[0]):
        x, y, z = pos[p, 0], pos[p, 1], pos[p, 2]
        cx = ti.cast(ti.floor((x - lx) / g + 0.5), ti.i32)
        cy = ti.cast(ti.floor((y - ly) / g + 0.5), ti.i32)
        cz = ti.cast(ti.floor((z - lz) / g + 0.5), ti.i32)
        for i in range(ti.max(cx - rad, 0), ti.min(cx + rad + 1, field.shape[0])):
            dx = i * g + lx - x
            for j in range(ti.max(cy - rad, 0), ti.min(cy + rad + 1, field.shape[1])):
                dy = j * g + ly - y
                for k in range(ti.max(cz - rad, 0), ti.min(cz + rad + 1, field.shape[2])):
                    dz = k * g + lz - z
                    diff = h * h - (dx * dx + dy * dy + dz * dz)
                    if diff > 0.0:
                        field[i, j, k] += volume * coeff * diff * diff * diff


def splat(pos, lo, g, shape, support, volume):
    """Same result as surface_reconstruction._splat."""
    pos = np.ascontiguousarray(pos, dtype=np.float64)
    field = np.zeros(tuple(int(s) for s in shape))
    _splat_kernel(pos, field, float(lo[0]), float(lo[1]), float(lo[2]), g, support, volume,
                  int(math.ceil(support / g)))
    return field


@ti.kernel
def _smooth_kernel(v: VEC, faces: FACES, total: VEC, degree: ARR, iterations: ti.template(), lam: ti.f64,
                   mu: ti.f64):
    for i in range(v.shape[0]):
        degree[i] = 0.0
    ti.loop_config(serialize=True)
    for t in range(faces.shape[0]):
        for c in range(3):
            degree[faces[t, c]] += 2.0
    # Each sweep averages the neighbours across triangle edges. On a closed mesh every neighbour is counted
    # exactly twice, so the average equals the one over unique neighbours that the NumPy version takes.
    for sweep in ti.static(range(2 * iterations)):      # alternately shrink (lam) and inflate (mu)
        for i in range(v.shape[0]):
            for d in range(3):
                total[i, d] = 0.0
        ti.loop_config(serialize=True)
        for t in range(faces.shape[0]):
            a, b, c = faces[t, 0], faces[t, 1], faces[t, 2]
            for d in range(3):
                va, vb, vc = v[a, d], v[b, d], v[c, d]
                total[a, d] += vb + vc
                total[b, d] += va + vc
                total[c, d] += va + vb
        for i in range(v.shape[0]):
            if degree[i] > 0.0:
                for d in range(3):
                    v[i, d] += (lam if sweep % 2 == 0 else mu) * (total[i, d] / degree[i] - v[i, d])


@ti.kernel
def _normals_kernel(v: VEC, faces: FACES, out: VEC):
    for i in range(v.shape[0]):
        for d in range(3):
            out[i, d] = 0.0
    ti.loop_config(serialize=True)
    for t in range(faces.shape[0]):
        a, b, c = faces[t, 0], faces[t, 1], faces[t, 2]
        pa = ti.Vector([v[a, 0], v[a, 1], v[a, 2]])
        e1 = ti.Vector([v[b, 0], v[b, 1], v[b, 2]]) - pa
        e2 = ti.Vector([v[c, 0], v[c, 1], v[c, 2]]) - pa
        n = e1.cross(e2)
        for d in range(3):
            out[a, d] += n[d]
            out[b, d] += n[d]
            out[c, d] += n[d]
    for i in range(v.shape[0]):
        length = ti.max(ti.sqrt(out[i, 0] ** 2 + out[i, 1] ** 2 + out[i, 2] ** 2), 1e-12)
        for d in range(3):
            out[i, d] /= length


def smooth_and_normals(verts, faces, iterations, reference=None, lam=0.5, mu=-0.53):
    """Same result as smooth_taubin followed by vertex_normals."""
    v = np.array(verts, dtype=np.float64, order="C")
    f = np.ascontiguousarray(faces, dtype=np.int32)
    scratch, degree, normals = np.zeros_like(v), np.zeros(len(v)), np.zeros_like(v)
    _smooth_kernel(v, f, scratch, degree, int(iterations), lam, mu)
    _normals_kernel(v, f, normals)
    if reference is not None and np.sum(normals * reference) < 0:
        normals = -normals
    return v, normals


@ti.kernel
def _blend_kernel(verts: VEC, pos: VEC, colours: VEC, out: VEC, soft: ti.f64):
    for v in range(verts.shape[0]):
        best = ti.Vector([1e30, 1e30, 1e30, 1e30])      # squared distances of the 4 nearest so far
        ids = ti.Vector([-1, -1, -1, -1])
        for p in range(pos.shape[0]):
            d2 = (verts[v, 0] - pos[p, 0]) ** 2 + (verts[v, 1] - pos[p, 1]) ** 2 + (verts[v, 2] - pos[p, 2]) ** 2
            worst = 0
            for s in range(1, 4):
                if best[s] > best[worst]:
                    worst = s
            if d2 < best[worst]:
                best[worst] = d2
                ids[worst] = p
        weight_sum = 0.0
        colour = ti.Vector([0.0, 0.0, 0.0])
        for s in range(4):
            if ids[s] >= 0:
                w = 1.0 / (best[s] + soft)
                weight_sum += w
                for c in range(3):
                    colour[c] += w * colours[ids[s], c]
        for c in range(3):
            out[v, c] = colour[c] / weight_sum


def blend_colours(verts, pos, colours, dx):
    """Same result as WaxViewer._vertex_dye: inverse-distance blend of the 4 nearest particles."""
    verts = np.ascontiguousarray(verts, dtype=np.float64)
    out = np.zeros_like(verts)
    _blend_kernel(verts, np.ascontiguousarray(pos, dtype=np.float64),
                  np.ascontiguousarray(colours, dtype=np.float64), out, (0.25 * dx) ** 2)
    return out
