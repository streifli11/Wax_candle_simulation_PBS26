"""
Uniform-grid spatial hashing for SPH neighbor search.

The grid cell size equals the smoothing length h, so every neighbor within
distance h lies in the 27 cells surrounding a particle's own cell.

Cells are encoded into a single int64 key. Particles are sorted by key once
per call, and for each of the 27 neighbor-cell offsets we locate the matching
key range with searchsorted. Everything is vectorized with NumPy.
"""
import numpy as np

from .backend import on_gpu, xp

CELL_OFFSET = 2048          # shifts cell indices to be non-negative
CELL_DIM = 4096             # keys assume cell indices in [0, CELL_DIM)


def _cell_keys(cells):
    return (cells[:, 0] * CELL_DIM + cells[:, 1]) * CELL_DIM + cells[:, 2]


def build_pairs(pos, h):
    """
    Return all ordered pairs (i, j) with |x_i - x_j| < h, including i == j.

    Returns
    -------
    i, j : int64 arrays of particle indices
    r2   : float64 array with squared distances |x_i - x_j|²
    """
    m = xp if hasattr(pos, "get") else np     # works for device arrays and for host (NumPy) arrays
    n = len(pos)
    if n == 0:
        empty = m.zeros(0, dtype=m.int64)
        return empty, empty.copy(), m.zeros(0)

    cells = m.floor(pos / h).astype(m.int64) + CELL_OFFSET
    if cells.min() < 1 or cells.max() > CELL_DIM - 2:
        raise ValueError(
            "Particle positions exceed the spatial hash range; "
            "check domain size relative to smoothing length."
        )

    keys = _cell_keys(cells)
    order = m.argsort(keys) if on_gpu else m.argsort(keys, kind="stable")   # cupy has no `kind`
    sorted_keys = keys[order]
    all_idx = m.arange(n, dtype=m.int64)

    i_parts, j_parts = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                neighbor_keys = _cell_keys(
                    cells + m.array([dx, dy, dz], dtype=m.int64)
                )
                left = m.searchsorted(sorted_keys, neighbor_keys, side="left")
                right = m.searchsorted(sorted_keys, neighbor_keys, side="right")
                counts = right - left
                total = int(counts.sum())
                if total == 0:
                    continue
                i_rep = m.repeat(all_idx, counts)
                starts_rep = m.repeat(left, counts)
                offsets = m.cumsum(counts) - counts
                within = m.arange(total, dtype=m.int64) - m.repeat(offsets, counts)
                j_parts.append(order[starts_rep + within])
                i_parts.append(i_rep)

    i = m.concatenate(i_parts)
    j = m.concatenate(j_parts)

    d = pos[i] - pos[j]
    r2 = m.einsum("ij,ij->i", d, d)
    mask = r2 < h * h
    return i[mask], j[mask], r2[mask]


def brute_force_pairs(pos, h):
    """O(N²) reference implementation used to validate build_pairs in tests."""
    d = pos[:, None, :] - pos[None, :, :]
    r2 = xp.einsum("ijk,ijk->ij", d, d)
    i, j = xp.nonzero(r2 < h * h)
    return i.astype(xp.int64), j.astype(xp.int64), r2[i, j]


class NeighborCache:
    """
    Verlet-style neighbour list. Candidate pairs are searched within radius h + skin and reused
    until some particle has moved more than skin/2 from the position it had at the last build.
    Two particles that are closer than h now were closer than h + skin at the build, so no
    interacting pair can be missed. Each call returns exactly the pairs build_pairs(pos, h) returns.
    """

    def __init__(self, h, skin_factor=0.25):
        self.h = float(h)
        self.skin = float(skin_factor) * self.h
        self.reference = None
        self.i = None
        self.j = None
        self.rebuilds = 0

    def _needs_rebuild(self, pos):
        if self.reference is None or len(self.reference) != len(pos):
            return True
        d = pos - self.reference
        return float(xp.einsum("ij,ij->i", d, d).max()) > (0.5 * self.skin) ** 2

    def pairs(self, pos):
        if self._needs_rebuild(pos):
            i, j, _ = build_pairs(pos, self.h + self.skin)
            self.i, self.j = i, j
            self.reference = pos.copy()
            self.rebuilds += 1
        d = pos[self.i] - pos[self.j]
        r2 = xp.einsum("ij,ij->i", d, d)
        mask = r2 < self.h * self.h
        return self.i[mask], self.j[mask], r2[mask]
