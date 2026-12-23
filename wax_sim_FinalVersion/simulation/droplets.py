"""
Droplet detection: connected groups of liquid particles.

Two liquid particles belong to the same body when they are within `link_radius` (default 1.5 dx,
i.e. face- or edge-adjacent in the lattice, so a continuous film is one body). A body is
'detached' when none of its particles lies within `link_radius` of a solid particle. Detached
bodies are the drips and drops that have left the candle.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .neighbor_search import build_pairs
from .particle_system import LIQUID, SOLID


def liquid_bodies(ps, link_radius):
    """
    Return (labels, sizes) for liquid particles: labels has one entry per liquid particle
    (indices into the liquid subset), sizes[k] is the number of particles in body k.
    """
    liquid_idx = np.nonzero(ps.phase == LIQUID)[0]
    n = len(liquid_idx)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    i, j, _ = build_pairs(ps.pos[liquid_idx], link_radius)
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels, minlength=count)
    return labels, sizes


def summarise_bodies(ps, link_radius):
    """
    Return a dict with the number of liquid bodies, how many are detached from the solid,
    and the mass of the largest detached body.
    """
    liquid_idx = np.nonzero(ps.phase == LIQUID)[0]
    labels, sizes = liquid_bodies(ps, link_radius)
    if len(sizes) == 0:
        return {"bodies": 0, "detached": 0, "largest_detached_kg": 0.0, "liquid_mass_kg": 0.0}
    solid_idx = np.nonzero(ps.phase == SOLID)[0]
    attached = np.zeros(len(sizes), dtype=bool)
    if len(solid_idx):
        pos_all = np.concatenate([ps.pos[liquid_idx], ps.pos[solid_idx]])
        i, j, _ = build_pairs(pos_all, link_radius)
        nl = len(liquid_idx)
        cross = (i < nl) & (j >= nl)
        attached[np.unique(labels[i[cross]])] = True
    detached = ~attached
    masses = np.bincount(labels, weights=ps.mass[liquid_idx], minlength=len(sizes))
    return {
        "bodies": int(len(sizes)),
        "detached": int(detached.sum()),
        "largest_detached_kg": float(masses[detached].max()) if detached.any() else 0.0,
        "liquid_mass_kg": float(masses.sum()),
    }


def pool_mass(ps, floor_y, dx):
    """Mass of liquid particles lying on the floor (centre within one dx of the floor)."""
    on_floor = (ps.phase == LIQUID) & ((ps.pos[:, 1] - floor_y) < dx)
    return float(ps.mass[on_floor].sum())
