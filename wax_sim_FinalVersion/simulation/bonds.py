"""
Solid bonds: elastic spring-damper links between neighbouring solid particles.

Bonds give the cold wax its shape: a solid particle pair is linked by a spring of rest length L0
(the distance at creation) with a damper on the relative normal velocity:

    F_i = (k (L - L0) + c (v_j - v_i)·n) n,   n = (x_j - x_i)/L,   F_j = -F_i

Forces are equal and opposite, so momentum is conserved.

Breaking rules (permanent, once a bond is broken it never reactivates):
  * melting: a bond breaks as soon as either particle is liquid. Without permanence, a particle
    flickering around the 50 % liquid threshold re-activated bonds to partners that had already
    flowed away. The stretch was huge and the spring force exploded (measured: 10⁵ m/s² in the
    candle run).
  * fracture: a bond breaks when its length exceeds FRACTURE_RATIO times its rest length.
Re-solidification (milestone 5): when particles solidify again, every bond touching them is replaced
by new bonds to their solid neighbours, with rest lengths equal to the cooled configuration. The melted
wax therefore keeps the shape it has when it cools, rather than returning to the original candle shape.
Bonds between solid particles that did not change phase are left alone, so fractures stay fractures.
"""
import math

from .backend import xp

from .neighbor_search import build_pairs
from .particle_system import SOLID

FRACTURE_RATIO = 1.3


class BondSet:
    def __init__(self, i, j, rest_length, stiffness, damping, radius=None):
        self.radius = None if radius is None else float(radius)
        self.i = xp.asarray(i, dtype=xp.int64)
        self.j = xp.asarray(j, dtype=xp.int64)
        self.rest = xp.asarray(rest_length, dtype=float)
        self.k = float(stiffness)
        self.c = float(damping)
        self.broken = xp.zeros(len(self.i), dtype=bool)

    @classmethod
    def from_positions(cls, ps, radius, stiffness, damping):
        """Create bonds between all particle pairs within `radius` that are currently solid."""
        i, j, r2 = build_pairs(ps.pos, radius)
        keep = (i < j) & (ps.phase[i] == SOLID) & (ps.phase[j] == SOLID)
        rest = xp.sqrt(r2[keep])
        return cls(i[keep], j[keep], rest, stiffness, damping, radius)

    def rebond(self, ps, changed):
        """Replace bonds touching `changed` particles with bonds at the current configuration."""
        if self.radius is None or not changed.any():
            return
        keep = ~(changed[self.i] | changed[self.j])
        self.i = self.i[keep]
        self.j = self.j[keep]
        self.rest = self.rest[keep]
        self.broken = self.broken[keep]
        i, j, r2 = build_pairs(ps.pos, self.radius)
        sel = (i < j) & (ps.phase[i] == SOLID) & (ps.phase[j] == SOLID) & (changed[i] | changed[j])
        self.i = xp.concatenate([self.i, i[sel]])
        self.j = xp.concatenate([self.j, j[sel]])
        self.rest = xp.concatenate([self.rest, xp.sqrt(r2[sel])])
        self.broken = xp.concatenate([self.broken, xp.zeros(int(sel.sum()), dtype=bool)])

    def __len__(self):
        return len(self.i)

    def stable_dt(self, ps):
        """
        Explicit stability bound for the spring-damper network. A particle with n bonds has
        effective stiffness n·k and effective damping n·c, so the limits are
            ω_max = sqrt(n_max k / m_min)    dt < 2 / ω_max       (spring)
            γ_max = n_max c / m_min          dt < 2 / γ_max       (damper)
        We take half of the smaller limit as a safety factor.
        """
        if len(self.i) == 0:
            return float("inf")
        counts = xp.bincount(xp.concatenate([self.i, self.j]), minlength=ps.n)
        n_max = int(counts.max())
        m_min = float(ps.mass.min())
        omega = math.sqrt(n_max * self.k / m_min)
        gamma = n_max * self.c / m_min
        limit = 2.0 / max(omega, gamma, 1e-300)
        return 0.5 * limit

    def _solid_pair(self, ps):
        return (ps.phase[self.i] == SOLID) & (ps.phase[self.j] == SOLID)

    def active_mask(self, ps):
        return self._solid_pair(ps) & ~self.broken

    def _update_breaks(self, ps):
        """Apply the permanent breaking rules (melting and fracture)."""
        self.broken |= ~self._solid_pair(ps)
        d = ps.pos[self.j] - ps.pos[self.i]
        length = xp.sqrt(xp.einsum("ij,ij->i", d, d))
        self.broken |= length > FRACTURE_RATIO * self.rest

    def acceleration(self, ps):
        acc = xp.zeros((ps.n, 3))
        if len(self.i) == 0:
            return acc
        self._update_breaks(ps)
        act = self.active_mask(ps)
        if not act.any():
            return acc
        i = self.i[act]
        j = self.j[act]
        rest = self.rest[act]
        d = ps.pos[j] - ps.pos[i]
        length = xp.sqrt(xp.einsum("ij,ij->i", d, d))
        safe = xp.where(length > 1e-12, length, 1.0)
        n = d / safe[:, None]
        rel_vn = xp.einsum("ij,ij->i", ps.vel[j] - ps.vel[i], n)
        magnitude = self.k * (length - rest) + self.c * rel_vn
        f_i = magnitude[:, None] * n               # force on i (towards j when stretched)
        for dim in range(3):
            acc[:, dim] += xp.bincount(i, weights=f_i[:, dim] / ps.mass[i], minlength=ps.n)
            acc[:, dim] -= xp.bincount(j, weights=f_i[:, dim] / ps.mass[j], minlength=ps.n)
        return acc
