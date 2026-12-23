"""
Boundary handling for particles inside an axis-aligned box domain.

Particles are treated as spheres of radius `radius`, so their centres are kept
in [lo + radius, hi - radius] on each axis. On contact the normal velocity is
reflected with coefficient `restitution`, and the tangential velocity is reduced
by at most friction * |v_normal| (a Coulomb-style limit).

Embedded solids: SphereObstacle (a fixed ball) and DishObstacle (a round plate with a rim). Both
are static and use the same restitution and friction response as the box walls.
"""
import numpy as np

from .backend import to_numpy, xp


class BoxBoundary:
    def __init__(self, lo, hi, radius, restitution=0.0, friction=0.3):
        self.lo = np.asarray(lo, dtype=float)      # host copies: only scalars are used on the device
        self.hi = np.asarray(hi, dtype=float)
        self.radius = float(radius)
        self.restitution = float(restitution)
        self.friction = float(friction)
        if np.any(self.hi - self.lo <= 2 * self.radius):
            raise ValueError("Domain is smaller than the particle diameter")

    def apply(self, ps):
        """Project particles back into the domain and update their velocities."""
        x = ps.pos
        v = ps.vel
        for d in range(3):
            lo_c = self.lo[d] + self.radius
            hi_c = self.hi[d] - self.radius

            low = x[:, d] < lo_c
            high = x[:, d] > hi_c
            if not (low.any() or high.any()):
                continue

            x[low, d] = lo_c
            x[high, d] = hi_c
            contact = low | high

            vn = xp.abs(v[contact, d])
            # Reflect normal velocity only if moving into the wall.
            into_low = low & (v[:, d] < 0.0)
            into_high = high & (v[:, d] > 0.0)
            v[into_low | into_high, d] *= -self.restitution

            # Coulomb-limited tangential friction on contacting particles.
            for e in range(3):
                if e == d:
                    continue
                vt = v[contact, e]
                reduce = xp.minimum(xp.abs(vt), self.friction * vn)
                v[contact, e] = vt - xp.sign(vt) * reduce

    def inside(self, ps, tol=1e-9):
        """True if every particle centre lies inside the domain, accounting for radius."""
        pos = to_numpy(ps.pos)
        lo_ok = np.all(pos >= self.lo + self.radius - tol, axis=1)
        hi_ok = np.all(pos <= self.hi - self.radius + tol, axis=1)
        return bool(np.all(lo_ok & hi_ok))


class SphereObstacle:
    """
    Static solid sphere (e.g. a stand-in for the candle body in milestone 2).

    Particles are treated as spheres of radius `particle_radius`. A particle whose
    centre lies closer than (sphere radius + particle radius) is projected onto the
    surface along the contact normal. Normal velocity into the surface is reflected
    with restitution; tangential velocity is reduced by Coulomb friction.
    """

    def __init__(self, center, radius, particle_radius, restitution=0.0, friction=0.3):
        if radius <= 0 or particle_radius < 0:
            raise ValueError("radius must be positive, particle_radius non-negative")
        self.center = np.asarray(center, dtype=float)
        self._c = xp.asarray(self.center)
        self.radius = float(radius)
        self.particle_radius = float(particle_radius)
        self.restitution = float(restitution)
        self.friction = float(friction)

    @property
    def contact_radius(self):
        return self.radius + self.particle_radius

    def apply(self, ps):
        x = ps.pos
        v = ps.vel
        d = x - self._c
        dist = xp.sqrt(xp.einsum("ij,ij->i", d, d))
        R = self.contact_radius
        touching = dist < R
        if not touching.any():
            return

        idx = xp.nonzero(touching)[0]
        dd = d[idx]
        dist_t = dist[idx]
        # Particles exactly at the centre are pushed straight up (degenerate case).
        safe = dist_t > 1e-12
        normal = xp.where(safe[:, None], dd / xp.where(safe, dist_t, 1.0)[:, None],
                          xp.asarray([0.0, 1.0, 0.0]))

        x[idx] = self._c + normal * R

        vel = v[idx]
        vn_scalar = xp.einsum("ij,ij->i", vel, normal)
        into = vn_scalar < 0.0
        vn_vec = vn_scalar[:, None] * normal
        vt_vec = vel - vn_vec
        vt_mag = xp.sqrt(xp.einsum("ij,ij->i", vt_vec, vt_vec))
        vn_mag = xp.abs(vn_scalar)

        new_vn = xp.where(into, -self.restitution * vn_scalar, vn_scalar)
        reduce = xp.minimum(vt_mag, self.friction * vn_mag) * into
        scale = xp.where(vt_mag > 1e-12, 1.0 - reduce / xp.where(vt_mag > 1e-12, vt_mag, 1.0), 1.0)
        new_vt = vt_vec * scale[:, None]

        v[idx] = new_vt + new_vn[:, None] * normal

    def outside(self, ps, tol=1e-9):
        """True if no particle centre lies inside the contact sphere."""
        d = to_numpy(ps.pos) - self.center
        dist = np.sqrt(np.einsum("ij,ij->i", d, d))
        return bool(np.all(dist >= self.contact_radius - tol))


class DishObstacle:
    """
    Round plate with a raised rim, standing on the table (table surface = y 0, handled by the box floor).

    Geometry (y up, centre axis through `centre_xz`):
      * flat bottom   : top surface at y = y_floor for r < r_in
      * rim           : solid ring r_in <= r <= r_out reaching up to y = y_rim

    Particles are spheres of radius `particle_radius`: a centre inside the ring inflated by that radius is
    pushed out through the nearest face (inner wall, outer wall or rim top), and a centre below the floor
    is lifted onto it. Normal velocity into a surface is reflected with `restitution`; tangential velocity
    is reduced by Coulomb friction, as for the other obstacles.
    """

    def __init__(self, centre_xz, r_in, r_out, y_floor, y_rim, particle_radius,
                 restitution=0.0, friction=0.3):
        if not (0.0 < r_in < r_out) or not (0.0 <= y_floor < y_rim):
            raise ValueError("need 0 < r_in < r_out and 0 <= y_floor < y_rim")
        self.centre_xz = np.asarray(centre_xz, dtype=float)
        self._c = xp.asarray(self.centre_xz)
        self.r_in = float(r_in)
        self.r_out = float(r_out)
        self.y_floor = float(y_floor)
        self.y_rim = float(y_rim)
        self.particle_radius = float(particle_radius)
        self.restitution = float(restitution)
        self.friction = float(friction)

    def _respond(self, ps, idx, normal):
        v = ps.vel[idx]
        vn = xp.einsum("ij,ij->i", v, normal)
        into = vn < 0.0
        vn_vec = vn[:, None] * normal
        vt = v - vn_vec
        vt_mag = xp.sqrt(xp.einsum("ij,ij->i", vt, vt))
        reduce = xp.minimum(vt_mag, self.friction * xp.abs(vn)) * into
        scale = xp.where(vt_mag > 1e-12, 1.0 - reduce / xp.where(vt_mag > 1e-12, vt_mag, 1.0), 1.0)
        new_vn = xp.where(into, -self.restitution * vn, vn)
        ps.vel[idx] = vt * scale[:, None] + new_vn[:, None] * normal

    def apply(self, ps):
        rp = self.particle_radius
        x = ps.pos
        d = xp.stack([x[:, 0], x[:, 2]], axis=1) - self._c
        r = xp.sqrt(xp.einsum("ij,ij->i", d, d))
        er = d / xp.maximum(r, 1e-12)[:, None]

        # 1) rim ring (inflated by the particle radius): leave through the nearest face
        ring = (r > self.r_in - rp) & (r < self.r_out + rp) & (x[:, 1] < self.y_rim + rp)
        if ring.any():
            idx = xp.nonzero(ring)[0]
            pen_in = r[idx] - (self.r_in - rp)
            pen_out = (self.r_out + rp) - r[idx]
            pen_top = (self.y_rim + rp) - x[idx, 1]
            face = xp.argmin(xp.stack([pen_in, pen_out, pen_top]), axis=0)   # 0 inner, 1 outer, 2 top
            normal = xp.zeros((len(idx), 3))
            for f in range(3):
                sel = face == f
                if not sel.any():
                    continue
                k = idx[sel]
                if f == 0:
                    target = self.r_in - rp
                    sign = -1.0
                elif f == 1:
                    target = self.r_out + rp
                    sign = 1.0
                if f < 2:
                    x[k, 0] = self.centre_xz[0] + er[k, 0] * target
                    x[k, 2] = self.centre_xz[1] + er[k, 1] * target
                    normal[sel, 0] = sign * er[k, 0]
                    normal[sel, 2] = sign * er[k, 1]
                else:
                    x[k, 1] = self.y_rim + rp
                    normal[sel, 1] = 1.0
            self._respond(ps, idx, normal)

        # 2) flat bottom of the plate
        low = (r <= self.r_in - rp) & (x[:, 1] < self.y_floor + rp)
        if low.any():
            idx = xp.nonzero(low)[0]
            x[idx, 1] = self.y_floor + rp
            normal = xp.zeros((len(idx), 3))
            normal[:, 1] = 1.0
            self._respond(ps, idx, normal)
