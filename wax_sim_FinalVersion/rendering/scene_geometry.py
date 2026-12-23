"""Geometry helpers for rendering: sphere mesh and domain wireframe. No GL dependency."""
import numpy as np


def sphere_mesh(center, radius, stacks=24, slices=32):
    """
    Latitude/longitude sphere.
    Returns (vertices (V,3), normals (V,3), triangles (T,3) int32).
    """
    center = np.asarray(center, dtype=float)
    verts, norms = [], []
    for i in range(stacks + 1):
        phi = np.pi * i / stacks          # 0 at north pole
        for j in range(slices + 1):
            theta = 2.0 * np.pi * j / slices
            n = np.array([np.sin(phi) * np.cos(theta), np.cos(phi), np.sin(phi) * np.sin(theta)])
            norms.append(n)
            verts.append(center + radius * n)
    verts = np.asarray(verts, dtype=np.float32)
    norms = np.asarray(norms, dtype=np.float32)

    tris = []
    row = slices + 1
    for i in range(stacks):
        for j in range(slices):
            a = i * row + j
            b = a + row
            tris.append([a, b, a + 1])
            tris.append([a + 1, b, b + 1])
    return verts, norms, np.asarray(tris, dtype=np.int32)


def box_edges(lo, hi):
    """Twelve edges of an axis-aligned box as line-segment endpoints, shape (24, 3)."""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    c = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], lo[1], hi[2]], [lo[0], lo[1], hi[2]],
                  [lo[0], hi[1], lo[2]], [hi[0], hi[1], lo[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]])
    pairs = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    out = []
    for a, b in pairs:
        out.append(c[a])
        out.append(c[b])
    return np.asarray(out, dtype=np.float32)


def dish_profile(r_in, r_out, y_floor, y_rim, fillet=0.008, n_arc=8):
    """Half cross-section (r, y) of the plate, from its centre over the rim down to the table (y = 0)."""
    pts = [(0.0, y_floor)]
    a = np.linspace(0.0, 0.5 * np.pi, n_arc)                 # fillet between floor and inner wall
    for t in a:
        pts.append((r_in - fillet + fillet * np.sin(t), y_floor + fillet - fillet * np.cos(t)))
    w = r_out - r_in
    r_mid = 0.5 * (r_in + r_out)
    for t in np.linspace(np.pi, 0.0, 2 * n_arc)[1:]:          # rounded rim
        pts.append((r_mid + 0.5 * w * np.cos(t), y_rim - 0.5 * w + 0.5 * w * np.sin(t)))
    pts.append((r_out, 0.0))
    return np.asarray(pts)


def dish_mesh(centre_xz, r_in, r_out, y_floor, y_rim, segments=96):
    """Surface of revolution of the plate. Returns (vertices (V,3), normals (V,3), triangles (T,3) int32)."""
    prof = dish_profile(r_in, r_out, y_floor, y_rim)
    n = len(prof)
    tan = np.zeros_like(prof)
    tan[1:-1] = prof[2:] - prof[:-2]
    tan[0] = prof[1] - prof[0]
    tan[-1] = prof[-1] - prof[-2]
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-12)
    nrm2 = np.stack([-tan[:, 1], tan[:, 0]], axis=1)         # (radial, vertical) outward normal
    verts, norms = [], []
    for j in range(segments + 1):
        phi = 2.0 * np.pi * j / segments
        c, s = np.cos(phi), np.sin(phi)
        for i in range(n):
            verts.append([centre_xz[0] + prof[i, 0] * c, prof[i, 1], centre_xz[1] + prof[i, 0] * s])
            norms.append([nrm2[i, 0] * c, nrm2[i, 1], nrm2[i, 0] * s])
    tris = []
    for j in range(segments):
        for i in range(n - 1):
            a = j * n + i
            b = (j + 1) * n + i
            tris.append([a, b, a + 1])
            tris.append([a + 1, b, b + 1])
    return (np.asarray(verts, dtype=np.float32), np.asarray(norms, dtype=np.float32),
            np.asarray(tris, dtype=np.int32))
