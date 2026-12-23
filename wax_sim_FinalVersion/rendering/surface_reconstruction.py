"""
Liquid surface reconstruction from particles (splatting + marching cubes).

Method
  1. Splat each particle's Poly6 kernel, weighted by its volume dx³, onto a regular grid.
     The field is ≈ 1 deep inside a packed block and falls to 0 outside the particles.
  2. Extract the iso-surface at `iso` with marching cubes (scikit-image).

Parameters (chosen in tests and documented in VALIDATION.md)
  support_factor = 1.5   kernel radius = 1.5 dx. Larger radii blur droplets; smaller radii
                         make the field too sparse for marching cubes to see small droplets.
  iso            = 0.25  a single particle's peak field is 0.46, so single-particle droplets are
                         still visible. The cost is a bulge: the reconstructed surface of a block
                         lies about 0.3 dx (3 mm) outside the outer particle surface (particle
                         radius 0.5 dx). Visually negligible, but it is a known approximation.
  grid_factor    = 0.5   grid spacing = dx/2.
"""
import numpy as np
from scipy import sparse
from skimage import measure

from simulation import backend
from simulation.kernels import poly6


def _splat(pos, lo, g, shape, support, volume):
    """
    Add each particle's volume-weighted Poly6 kernel to a regular grid, for all particles at once
    (one vectorised pass over the (2r+1)³ cells around every particle instead of a Python loop).
    """
    rad = int(np.ceil(support / g))
    off = np.arange(-rad, rad + 1)
    ox, oy, oz = np.meshgrid(off, off, off, indexing="ij")
    ox, oy, oz = ox.ravel(), oy.ravel(), oz.ravel()
    centre = np.round((pos - lo) / g).astype(np.int64)                   # (P, 3) nearest grid node
    field = np.zeros(int(np.prod(shape)))
    chunk = max(1, 4_000_000 // len(ox))                                  # bound the temporary arrays
    for s0 in range(0, len(pos), chunk):
        c = centre[s0:s0 + chunk]
        p = pos[s0:s0 + chunk]
        ix = c[:, 0:1] + ox[None, :]
        iy = c[:, 1:2] + oy[None, :]
        iz = c[:, 2:3] + oz[None, :]
        inside = ((ix >= 0) & (ix < shape[0]) & (iy >= 0) & (iy < shape[1])
                  & (iz >= 0) & (iz < shape[2]))
        dxp = ix * g + lo[0] - p[:, 0:1]
        dyp = iy * g + lo[1] - p[:, 1:2]
        dzp = iz * g + lo[2] - p[:, 2:3]
        w = volume * poly6(dxp * dxp + dyp * dyp + dzp * dzp, support)
        flat = (ix * shape[1] + iy) * shape[2] + iz
        field += np.bincount(flat[inside], weights=w[inside], minlength=field.size)
    return field.reshape(shape)


def reconstruct_surface(pos, dx, support_factor=1.5, iso=0.25, grid_factor=0.5, smooth_iters=0):
    """
    Return a dict with 'verts' (V,3), 'faces' (F,3), 'normals' (V,3), or None when no
    surface exists (no particles, or the field never reaches `iso`).
    """
    pos = np.asarray(pos, dtype=float).reshape(-1, 3)
    if len(pos) == 0:
        return None
    support = support_factor * dx
    g = grid_factor * dx
    pad = support + g
    lo = pos.min(axis=0) - pad
    hi = pos.max(axis=0) + pad
    shape = np.ceil((hi - lo) / g).astype(int) + 1
    if backend.name == "taichi":
        from . import taichi_surface
        field = taichi_surface.splat(pos, lo, g, shape, support, dx ** 3)
    else:
        field = _splat(pos, lo, g, shape, support, dx ** 3)

    if field.max() < iso:
        return None

    verts, faces, normals, _ = measure.marching_cubes(field, level=iso, spacing=(g, g, g))
    # scikit-image returns normals pointing out of the surface but triangles wound the other way
    # (verified: 0% agreement). Reverse the winding so faces and normals agree, which lighting needs.
    faces = faces[:, ::-1]
    verts = verts + lo
    if smooth_iters > 0 and backend.name == "taichi":
        verts, normals = taichi_surface.smooth_and_normals(verts, faces, smooth_iters, reference=normals)
    elif smooth_iters > 0:
        # Taubin smoothing removes the marching-cubes faceting. Topology and watertightness are kept.
        verts = smooth_taubin(verts, faces, smooth_iters)
        normals = vertex_normals(verts, faces, reference=normals)
    return {"verts": verts.astype(np.float32),
            "faces": faces.astype(np.int32),
            "normals": normals.astype(np.float32)}


def smooth_taubin(verts, faces, iterations=6, lam=0.5, mu=-0.53):
    """Taubin smoothing: alternate a shrink step and an inflate step, so the volume barely changes."""
    n = len(verts)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    adj = sparse.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    avg = sparse.diags(1.0 / deg) @ adj
    v = np.asarray(verts, dtype=float)
    for _ in range(iterations):
        v = v + lam * (avg @ v - v)
        v = v + mu * (avg @ v - v)
    return v


def vertex_normals(verts, faces, reference=None):
    """Area-weighted unit vertex normals. Flipped globally to agree with `reference` when given."""
    tri = verts[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros((len(verts), 3))
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    vn = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    if reference is not None and np.sum(vn * reference) < 0:
        vn = -vn
    return vn


def mesh_volume(verts, faces):
    """Signed volume of a closed triangle mesh via the divergence theorem."""
    a = verts[faces[:, 0]].astype(float)
    b = verts[faces[:, 1]].astype(float)
    c = verts[faces[:, 2]].astype(float)
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def boundary_edge_count(faces):
    """Number of edges used by other than exactly two triangles. Zero means a closed (watertight) mesh."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.sum(counts != 2))
