"""
Dye (wax colour) transport and mixing.

Every particle carries an RGB colour `ps.dye`. It moves with the particle, so wax that flows or drips
carries its colour along (advection comes for free from the SPH motion). On top of that, neighbouring
LIQUID particles exchange colour, which models mixing in the melt pool (diffusion):

    d c_i / dt = rate / W0 * sum_j w_ij (c_j - c_i)        w_ij = (1 - r_ij / h)^2,  liquid pairs only

The pair weights are symmetric and all particles have the same mass, so the total amount of each colour
channel is conserved. W0 is the weight sum of a particle inside a perfect lattice, which makes `rate` a
well-defined relaxation rate towards the local mean colour (1/s). Solid wax does not mix, and a particle
that freezes keeps whatever colour it has at that moment, so a cooled pool shows the blended pattern.
"""
import numpy as np

from .backend import xp

from .particle_system import LIQUID


def lattice_weight_sum(dx, h):
    """Sum of w_ij over the neighbours of a particle in a cubic lattice of spacing dx."""
    n = int(np.ceil(h / dx))
    g = np.arange(-n, n + 1) * dx
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2).ravel()
    r = r[(r > 1e-12) & (r < h)]
    return float(np.sum((1.0 - r / h) ** 2))


def mix_dye(ps, pairs, dt, h):
    """Diffuse colour between neighbouring liquid particles. `pairs` = (i, j, r2), both orders present."""
    rate = getattr(ps, "dye_mix_rate", 0.0)
    if rate <= 0.0 or ps.n == 0:
        return
    i, j, r2 = pairs
    liquid = ps.phase == LIQUID
    keep = (i != j) & liquid[i] & liquid[j] & (r2 < h * h)
    if not keep.any():
        return
    i, j = i[keep], j[keep]
    w = (1.0 - xp.sqrt(r2[keep]) / h) ** 2
    k = min(rate * dt / ps.dye_norm, 1.0)
    dye = ps.dye
    out = dye.copy()
    for ch in range(3):
        out[:, ch] += k * xp.bincount(i, weights=w * (dye[j, ch] - dye[i, ch]), minlength=ps.n)
    ps.dye = xp.clip(out, 0.0, 1.0)
