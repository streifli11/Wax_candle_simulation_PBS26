"""
Taichi version of one simulation substep, selected with --backend taichi (or WAX_BACKEND=taichi).

It computes the same equations as sph_solver.py, bonds.py, thermal_solver.py, dye.py and collision.py,
but as compiled, multi-threaded loops over a neighbour list, which is much faster than the NumPy array
code. The NumPy code remains the reference: tests/test_taichi.py checks that both give the same result.
A change to the physics must therefore be made in both places.

The particle state is copied into Taichi fields at the start of a video frame, all substeps of the frame
run there, and it is copied back into the NumPy arrays of ParticleSystem at the end. The viewer and the
diagnostics therefore need no changes. (Passing NumPy arrays to every kernel instead cost about 0.2 ms
per call, which was most of the run time.)

Only the three heavy loops (density, forces, conduction) run on several threads. For about 800 particles,
handing a small loop to the thread pool costs more than running it, so the others are serial.
With --backend taichi-gpu the same kernels run on the GPU, where loops marked serial run in parallel.
Every loop here is therefore written to be race-free: shared entries are only changed with atomic
operations ("+=", ti.atomic_add, ti.atomic_max).
"""
import math

import numpy as np
import taichi as ti

from .collision import DishObstacle, SphereObstacle
from .particle_system import LIQUID, SOLID
from .sph_solver import _VISC_DT_FACTOR
from . import taichi_runtime  # noqa: F401  (starts Taichi on the chosen device)
from .thermal_solver import MELT_FRACTION, SOLIDIFY_FRACTION

MAX_NEIGHBOURS = 192      # candidates within h + skin; a packed lattice has about 65
SKIN_FACTOR = 0.25        # same Verlet skin as NeighborCache
MAX_BONDS_PER_PARTICLE = 40
CELL_CAPACITY = 64        # particles per neighbour-grid cell; a packed lattice has about 16


@ti.func
def _respond(v, normal, restitution, friction):
    """New velocity after contact with a surface that has the given outward normal."""
    vn = v.dot(normal)
    into = vn < 0.0
    vt = v - vn * normal
    vt_mag = vt.norm()
    scale = 1.0
    if into and vt_mag > 1e-12:
        scale = 1.0 - ti.min(vt_mag, friction * ti.abs(vn)) / vt_mag
    new_vn = -restitution * vn if into else vn
    return vt * scale + new_vn * normal


@ti.data_oriented
class Engine:
    """Fields and kernels for one particle count. Reused when the scene is reset."""

    def __init__(self, n, h, lo, hi):
        self.n, self.h = n, float(h)
        self.cell = self.h * (1.0 + SKIN_FACTOR)
        self.skin = self.h * SKIN_FACTOR
        self.lo = tuple(float(v) for v in lo)
        self.dims = tuple(int((b - a) / self.cell) + 3 for a, b in zip(lo, hi))
        cells = self.dims[0] * self.dims[1] * self.dims[2]
        if cells > 500_000:
            raise ValueError("Domain is too large for the Taichi neighbour grid")
        vec = lambda: ti.Vector.field(3, ti.f64, shape=n)
        num = lambda: ti.field(ti.f64, shape=n)
        self.pos, self.vel, self.acc, self.dye, self.dye_out, self.ref = vec(), vec(), vec(), vec(), vec(), vec()
        self.mass, self.rho, self.pressure, self.temp = num(), num(), num(), num()
        self.enthalpy, self.lf, self.viscosity, self.heat = num(), num(), num(), num()
        self.phase = ti.field(ti.i8, shape=n)
        self.newly_solid = ti.field(ti.i8, shape=n)
        self.within = ti.field(ti.i32, shape=n)
        self.cnt = ti.field(ti.i32, shape=n)
        self.nbr = ti.field(ti.i32, shape=(n, MAX_NEIGHBOURS))
        self.cell_count = ti.field(ti.i32, shape=cells)
        self.cell_items = ti.field(ti.i32, shape=(cells, CELL_CAPACITY))
        self.bond_cap = MAX_BONDS_PER_PARTICLE * n
        self.bi = ti.field(ti.i32, shape=self.bond_cap)
        self.bj = ti.field(ti.i32, shape=self.bond_cap)
        self.rest = ti.field(ti.f64, shape=self.bond_cap)
        self.broken = ti.field(ti.i8, shape=self.bond_cap)

    # ---- transfer ---------------------------------------------------------------------------------
    def upload(self, ps):
        for field, array in ((self.pos, ps.pos), (self.vel, ps.vel), (self.acc, ps.acc), (self.dye, ps.dye),
                             (self.mass, ps.mass), (self.rho, ps.density), (self.pressure, ps.pressure),
                             (self.temp, ps.temperature), (self.enthalpy, ps.enthalpy),
                             (self.lf, ps.liquid_fraction), (self.viscosity, ps.viscosity),
                             (self.phase, ps.phase)):
            field.from_numpy(np.ascontiguousarray(array))

    def download(self, ps):
        ps.pos, ps.vel, ps.acc = self.pos.to_numpy(), self.vel.to_numpy(), self.acc.to_numpy()
        ps.dye = self.dye.to_numpy()
        ps.density, ps.pressure = self.rho.to_numpy(), self.pressure.to_numpy()
        ps.temperature, ps.enthalpy = self.temp.to_numpy(), self.enthalpy.to_numpy()
        ps.liquid_fraction, ps.viscosity = self.lf.to_numpy(), self.viscosity.to_numpy()
        ps.phase = self.phase.to_numpy()

    def upload_bonds(self, bonds):
        m = len(bonds)
        if m > self.bond_cap:
            raise RuntimeError("Too many bonds; raise MAX_BONDS_PER_PARTICLE in taichi_engine.py")
        for field, array, dtype in ((self.bi, bonds.i, np.int32), (self.bj, bonds.j, np.int32),
                                    (self.rest, bonds.rest, np.float64), (self.broken, bonds.broken, np.int8)):
            full = np.zeros(self.bond_cap, dtype=dtype)
            full[:m] = array
            field.from_numpy(full)

    def download_broken(self, bonds):
        bonds.broken = self.broken.to_numpy()[:len(bonds)].astype(bool)

    # ---- neighbour list ---------------------------------------------------------------------------
    @ti.func
    def _cell_of(self, p):
        c = ti.Vector([0, 0, 0])
        for d in ti.static(range(3)):
            c[d] = ti.min(ti.max(ti.cast(ti.floor((p[d] - self.lo[d]) / self.cell), ti.i32) + 1, 0),
                          self.dims[d] - 1)
        return c

    @ti.kernel
    def max_displacement2(self) -> ti.f64:
        out = 0.0
        ti.loop_config(serialize=True)
        for i in range(self.n):
            d = self.pos[i] - self.ref[i]
            ti.atomic_max(out, d.dot(d))
        return out

    @ti.kernel
    def build_neighbours(self) -> ti.types.vector(2, ti.i32):
        """Sort particles into grid cells, then list each particle's neighbours. Returns the largest counts."""
        for k in range(self.cell_count.shape[0]):
            self.cell_count[k] = 0
        ti.loop_config(serialize=True)
        for i in range(self.n):
            c = self._cell_of(self.pos[i])
            key = (c[0] * self.dims[1] + c[1]) * self.dims[2] + c[2]
            slot = ti.atomic_add(self.cell_count[key], 1)
            if slot < CELL_CAPACITY:
                self.cell_items[key, slot] = i
        most = 0
        fullest = 0
        ti.loop_config(serialize=True)
        for i in range(self.n):
            c = self._cell_of(self.pos[i])
            m = 0
            for ox in range(-1, 2):
                for oy in range(-1, 2):
                    for oz in range(-1, 2):
                        x, y, z = c[0] + ox, c[1] + oy, c[2] + oz
                        if x < 0 or y < 0 or z < 0 or x >= self.dims[0] or y >= self.dims[1] or z >= self.dims[2]:
                            continue
                        key = (x * self.dims[1] + y) * self.dims[2] + z
                        ti.atomic_max(fullest, self.cell_count[key])
                        for q in range(ti.min(self.cell_count[key], CELL_CAPACITY)):
                            j = self.cell_items[key, q]
                            d = self.pos[i] - self.pos[j]
                            if d.dot(d) < self.cell * self.cell:
                                if m < MAX_NEIGHBOURS:
                                    self.nbr[i, m] = j
                                m += 1
            self.cnt[i] = ti.min(m, MAX_NEIGHBOURS)
            ti.atomic_max(most, m)
            self.ref[i] = self.pos[i]
        return ti.Vector([most, fullest])

    # ---- forces -----------------------------------------------------------------------------------
    @ti.kernel
    def limits(self) -> ti.types.vector(2, ti.f64):
        vmax = 0.0
        mumax = 0.0
        ti.loop_config(serialize=True)
        for i in range(self.n):
            ti.atomic_max(vmax, self.vel[i].norm())
            ti.atomic_max(mumax, self.viscosity[i])
        return ti.Vector([vmax, mumax])

    @ti.kernel
    def density(self, rho0: ti.f64, stiffness: ti.f64):
        h = self.h
        coeff = 315.0 / (64.0 * math.pi * h ** 9)
        for i in range(self.n):
            s = 0.0
            c = 0
            xi = self.pos[i]
            for k in range(self.cnt[i]):
                j = self.nbr[i, k]
                d = xi - self.pos[j]
                r2 = d.dot(d)
                if r2 < h * h:
                    c += 1
                    diff = h * h - r2
                    s += self.mass[j] * coeff * diff * diff * diff
            self.rho[i] = s
            self.pressure[i] = ti.max(stiffness * (s - rho0), 0.0)
            self.within[i] = c

    @ti.kernel
    def forces(self, rho0: ti.f64, c_sound: ti.f64, alpha: ti.f64, mu: ti.f64, use_particle_mu: ti.i32,
               gamma: ti.f64, kappa: ti.f64, gx: ti.f64, gy: ti.f64, gz: ti.f64):
        h = self.h
        grad_c = -45.0 / (math.pi * h ** 6)
        lap_c = 45.0 / (math.pi * h ** 6)
        for i in range(self.n):
            xi, vi = self.pos[i], self.vel[i]
            a = ti.Vector([gx, gy, gz])
            rho_i = self.rho[i]
            pi_term = self.pressure[i] / (rho_i * rho_i)
            mu_i = self.viscosity[i]
            liquid_i = self.phase[i] == LIQUID
            for k in range(self.cnt[i]):
                j = self.nbr[i, k]
                if j == i:
                    continue
                rvec = xi - self.pos[j]
                r2 = rvec.dot(rvec)
                if r2 >= h * h or r2 <= 1e-24:
                    continue
                r = ti.sqrt(r2)
                grad_w = (grad_c * (h - r) * (h - r) / r) * rvec
                dv = self.vel[j] - vi
                rho_j, m_j = self.rho[j], self.mass[j]
                s = pi_term + self.pressure[j] / (rho_j * rho_j)
                if alpha > 0.0:
                    vr = -dv.dot(rvec)
                    if vr < 0.0:
                        s += -alpha * c_sound * (h * vr / (r2 + 0.01 * h * h)) / (0.5 * (rho_i + rho_j))
                a += -(m_j * s) * grad_w
                mu_ij = mu
                if use_particle_mu == 1:
                    mu_ij = ti.min(mu_i, self.viscosity[j])
                a += (mu_ij / (rho_i * rho_j) * m_j * lap_c * (h - r)) * dv
                if gamma > 0.0 and liquid_i and self.phase[j] == LIQUID:
                    a += (kappa * gamma / (rho0 * h) * m_j / rho0) * grad_w
            self.acc[i] = a

    @ti.kernel
    def bond_forces(self, m: ti.i32, stiffness: ti.f64, damping: ti.f64, fracture: ti.f64):
        ti.loop_config(serialize=True)       # several bonds add to the same particle
        for b in range(m):
            i, j = self.bi[b], self.bj[b]
            d = self.pos[j] - self.pos[i]
            length = d.norm()
            if self.phase[i] != SOLID or self.phase[j] != SOLID or length > fracture * self.rest[b]:
                self.broken[b] = ti.i8(1)
            if self.broken[b] == 0:
                u = d / (length if length > 1e-12 else 1.0)
                f = (stiffness * (length - self.rest[b]) + damping * (self.vel[j] - self.vel[i]).dot(u)) * u
                self.acc[i] += f / self.mass[i]
                self.acc[j] -= f / self.mass[j]

    # ---- heat and colour --------------------------------------------------------------------------
    @ti.kernel
    def conduction(self, k_s: ti.f64, k_l: ti.f64):
        h = self.h
        grad_c = -45.0 / (math.pi * h ** 6)
        for i in range(self.n):
            q = 0.0
            ki = (1.0 - self.lf[i]) * k_s + self.lf[i] * k_l
            xi, rho_i, t_i = self.pos[i], self.rho[i], self.temp[i]
            for k in range(self.cnt[i]):
                j = self.nbr[i, k]
                if j == i:
                    continue
                d = xi - self.pos[j]
                r2 = d.dot(d)
                if r2 >= h * h or r2 <= 1e-24:
                    continue
                r = ti.sqrt(r2)
                dot = grad_c * (h - r) * (h - r) * r          # x_ij . grad W_ij
                kj = (1.0 - self.lf[j]) * k_s + self.lf[j] * k_l
                k_ij = 2.0 * ki * kj / (ki + kj)
                q += self.mass[j] / (rho_i * self.rho[j]) * 4.0 * k_ij * dot / (r2 + 0.01 * h * h) * (t_i - self.temp[j])
            self.heat[i] = q

    @ti.kernel
    def source(self, cx: ti.f64, cy: ti.f64, cz: ti.f64, sigma: ti.f64, power: ti.f64, reach: ti.f64):
        c = ti.Vector([cx, cy, cz])
        denom = 0.0
        ti.loop_config(serialize=True)
        for i in range(self.n):
            d = self.pos[i] - c
            d2 = d.dot(d)
            if d2 < reach * reach:
                denom += self.mass[i] * ti.exp(-d2 / (2.0 * sigma * sigma))
        ti.loop_config(serialize=True)
        for i in range(self.n):
            d = self.pos[i] - c
            d2 = d.dot(d)
            if denom > 0.0 and d2 < reach * reach:
                self.heat[i] += power * ti.exp(-d2 / (2.0 * sigma * sigma)) / denom

    @ti.kernel
    def losses(self, dx: ti.f64, threshold: ti.i32, h_amb: ti.f64, ambient: ti.f64, h_floor: ti.f64,
               floor_c: ti.f64, floor_y: ti.f64):
        area = dx * dx
        ti.loop_config(serialize=True)
        for i in range(self.n):
            if h_amb > 0.0 and self.within[i] < threshold:
                self.heat[i] -= h_amb * area * (self.temp[i] - ambient) / self.mass[i]
            if h_floor > 0.0 and self.pos[i][1] - floor_y < dx:
                self.heat[i] -= h_floor * area * (self.temp[i] - floor_c) / self.mass[i]

    @ti.kernel
    def phase_change(self, dt: ti.f64, tm: ti.f64, cp_s: ti.f64, cp_l: ti.f64, latent: ti.f64,
                     mu_solid: ti.f64, mu_ref: ti.f64, mu_a: ti.f64) -> ti.i32:
        solidus = cp_s * tm
        liquidus = solidus + latent
        count = 0
        ti.loop_config(serialize=True)
        for i in range(self.n):
            e = self.enthalpy[i] + self.heat[i] * dt
            self.enthalpy[i] = e
            t = tm
            if e <= solidus:
                t = e / cp_s
            elif e > liquidus:
                t = tm + (e - liquidus) / cp_l
            f = ti.min(ti.max((e - solidus) / latent, 0.0), 1.0)
            was = self.phase[i] == LIQUID
            now = f >= (SOLIDIFY_FRACTION if was else MELT_FRACTION)
            froze = was and not now
            self.newly_solid[i] = ti.i8(1 if froze else 0)
            if froze:
                count += 1
            self.temp[i] = t
            self.lf[i] = f
            self.phase[i] = ti.i8(LIQUID if now else SOLID)
            mu_liq = mu_ref * ti.exp(-mu_a * ti.max(t - tm, 0.0))
            g = 1.0 - f
            self.viscosity[i] = mu_liq * (mu_solid / mu_liq) ** (g * g * g)
        return count

    @ti.kernel
    def mix_dye(self, k: ti.f64):
        h = self.h
        ti.loop_config(serialize=True)
        for i in range(self.n):
            c = self.dye[i]
            s = ti.Vector([0.0, 0.0, 0.0])
            if self.phase[i] == LIQUID:
                for q in range(self.cnt[i]):
                    j = self.nbr[i, q]
                    if j == i or self.phase[j] != LIQUID:
                        continue
                    d = self.pos[i] - self.pos[j]
                    r2 = d.dot(d)
                    if r2 < h * h:
                        w = 1.0 - ti.sqrt(r2) / h
                        s += w * w * (self.dye[j] - c)
            self.dye_out[i] = ti.max(ti.min(c + k * s, 1.0), 0.0)
        ti.loop_config(serialize=True)
        for i in range(self.n):
            self.dye[i] = self.dye_out[i]

    # ---- motion and collisions --------------------------------------------------------------------
    @ti.kernel
    def move(self, dt: ti.f64, max_speed: ti.f64) -> ti.i32:
        clamps = 0
        ti.loop_config(serialize=True)
        for i in range(self.n):
            v = self.vel[i] + self.acc[i] * dt
            speed = v.norm()
            if speed > max_speed:
                v *= max_speed / speed
                clamps += 1
            self.vel[i] = v
            self.pos[i] += v * dt
        return clamps

    @ti.kernel
    def box(self, lx: ti.f64, ly: ti.f64, lz: ti.f64, hx: ti.f64, hy: ti.f64, hz: ti.f64,
            restitution: ti.f64, friction: ti.f64):
        lo = ti.Vector([lx, ly, lz])
        hi = ti.Vector([hx, hy, hz])
        ti.loop_config(serialize=True)
        for i in range(self.n):
            p, v = self.pos[i], self.vel[i]
            for d in ti.static(range(3)):
                low = p[d] < lo[d]
                high = p[d] > hi[d]
                if low or high:
                    p[d] = lo[d] if low else hi[d]
                    vn = ti.abs(v[d])
                    if (low and v[d] < 0.0) or (high and v[d] > 0.0):
                        v[d] *= -restitution
                    for e in ti.static(range(3)):
                        if e != d:
                            vt = v[e]
                            v[e] = vt - ti.math.sign(vt) * ti.min(ti.abs(vt), friction * vn)
            self.pos[i], self.vel[i] = p, v

    @ti.kernel
    def sphere(self, cx: ti.f64, cy: ti.f64, cz: ti.f64, radius: ti.f64, restitution: ti.f64, friction: ti.f64):
        centre = ti.Vector([cx, cy, cz])
        ti.loop_config(serialize=True)
        for i in range(self.n):
            d = self.pos[i] - centre
            dist = d.norm()
            if dist < radius:
                normal = ti.Vector([0.0, 1.0, 0.0])
                if dist > 1e-12:
                    normal = d / dist
                self.pos[i] = centre + normal * radius
                self.vel[i] = _respond(self.vel[i], normal, restitution, friction)

    @ti.kernel
    def dish(self, cx: ti.f64, cz: ti.f64, r_in: ti.f64, r_out: ti.f64, y_floor: ti.f64, y_rim: ti.f64,
             rp: ti.f64, restitution: ti.f64, friction: ti.f64):
        ti.loop_config(serialize=True)
        for i in range(self.n):
            p = self.pos[i]
            dx, dz = p[0] - cx, p[2] - cz
            r = ti.sqrt(dx * dx + dz * dz)
            ex, ez = dx / ti.max(r, 1e-12), dz / ti.max(r, 1e-12)
            # rim ring (inflated by the particle radius): leave through the nearest face
            if r > r_in - rp and r < r_out + rp and p[1] < y_rim + rp:
                pen_in = r - (r_in - rp)
                pen_out = (r_out + rp) - r
                pen_top = (y_rim + rp) - p[1]
                normal = ti.Vector([0.0, 1.0, 0.0])
                if pen_in <= pen_out and pen_in <= pen_top:
                    p[0], p[2] = cx + ex * (r_in - rp), cz + ez * (r_in - rp)
                    normal = ti.Vector([-ex, 0.0, -ez])
                elif pen_out <= pen_top:
                    p[0], p[2] = cx + ex * (r_out + rp), cz + ez * (r_out + rp)
                    normal = ti.Vector([ex, 0.0, ez])
                else:
                    p[1] = y_rim + rp
                self.vel[i] = _respond(self.vel[i], normal, restitution, friction)
            # flat bottom of the plate
            if r <= r_in - rp and p[1] < y_floor + rp:
                p[1] = y_floor + rp
                self.vel[i] = _respond(self.vel[i], ti.Vector([0.0, 1.0, 0.0]), restitution, friction)
            self.pos[i] = p


# ---- driver --------------------------------------------------------------------------------------

_engines = {}


def _engine_for(ps, solver, boundary):
    key = (ps.n, solver.h, tuple(boundary.lo), tuple(boundary.hi))
    if key not in _engines:
        _engines[key] = Engine(ps.n, solver.h, boundary.lo, boundary.hi)
    return _engines[key]


def _substep(e, ps, solver, boundary, dt, max_speed, stats, obstacles, thermal, bonds):
    """One substep on the engine's fields. Returns True if the bonds were rebuilt."""
    from .bonds import FRACTURE_RATIO

    rebonded = False
    if e.rebuild or e.max_displacement2() > (0.5 * e.skin) ** 2:
        most, fullest = (int(v) for v in e.build_neighbours())
        if fullest > CELL_CAPACITY:
            raise RuntimeError(f"A grid cell holds {fullest} particles; raise CELL_CAPACITY in taichi_engine.py")
        if most > MAX_NEIGHBOURS:
            raise RuntimeError(f"A particle has {most} neighbours; raise MAX_NEIGHBOURS in taichi_engine.py")
        e.rebuild = False
    g = solver._gravity_host
    e.density(solver.rho0, solver.stiffness)
    e.forces(solver.rho0, solver.c, solver.alpha, solver.mu, int(ps.particle_viscosity_active),
             solver.gamma, solver.kappa, float(g[0]), float(g[1]), float(g[2]))
    if bonds is not None and len(bonds):
        e.bond_forces(len(bonds), bonds.k, bonds.c, FRACTURE_RATIO)
    if thermal is not None:
        m = thermal.material
        e.conduction(m.k_s, m.k_l)
        for src in thermal.sources:
            if not src.enabled or src.power_w == 0.0:
                continue
            if src.off_after is not None and ps.time >= src.off_after:
                continue
            cx, cy, cz = src.position(ps.time)
            e.source(cx, cy, cz, src.sigma, src.power_w, src.cutoff_factor * src.sigma)
        env = thermal.environment
        if env is not None:
            e.losses(env.dx, env.exposed_threshold, env.h_ambient, env.ambient_c, env.h_floor,
                     env.floor_c, env.floor_y)
        froze = e.phase_change(dt, m.Tm, m.cp_s, m.cp_l, m.latent, m.mu_solid, m.mu_ref, m.mu_a)
        ps.particle_viscosity_active = True
        if bonds is not None and froze:
            # Re-bonding changes the number of bonds, so it stays in NumPy (bonds.rebond).
            ps.pos, ps.phase = e.pos.to_numpy(), e.phase.to_numpy()
            e.download_broken(bonds)
            bonds.rebond(ps, e.newly_solid.to_numpy().astype(bool))
            e.upload_bonds(bonds)
            rebonded = True
    if ps.dye_mix_rate > 0.0:
        e.mix_dye(min(ps.dye_mix_rate * dt / ps.dye_norm, 1.0))

    clamps = e.move(dt, max_speed)
    r = boundary.radius
    e.box(*(float(v) + r for v in boundary.lo), *(float(v) - r for v in boundary.hi),
          boundary.restitution, boundary.friction)
    for obs in obstacles:
        if isinstance(obs, DishObstacle):
            e.dish(float(obs.centre_xz[0]), float(obs.centre_xz[1]), obs.r_in, obs.r_out, obs.y_floor,
                   obs.y_rim, obs.particle_radius, obs.restitution, obs.friction)
        elif isinstance(obs, SphereObstacle):
            c = obs.center
            e.sphere(float(c[0]), float(c[1]), float(c[2]), obs.contact_radius, obs.restitution, obs.friction)
        else:
            raise TypeError(f"The Taichi backend does not support {type(obs).__name__}")
    ps.time += dt
    if stats is not None:
        stats.substeps += 1
        stats.velocity_clamps += int(clamps)
    return rebonded


def _begin(ps, solver, boundary, bonds):
    e = _engine_for(ps, solver, boundary)
    e.upload(ps)
    if bonds is not None:
        e.upload_bonds(bonds)
    e.rebuild = True
    return e


def _end(e, ps, bonds):
    e.download(ps)
    if bonds is not None:
        e.download_broken(bonds)
    if not ps.is_finite():
        raise FloatingPointError(
            f"Non-finite particle state at t={ps.time:.5f}s; reduce time step or check parameters."
        )


def step_frame(ps, solver, boundary, frame_dt, max_speed=10.0, stats=None, obstacles=(),
               thermal=None, bonds=None):
    """Same contract as integrator.step_frame."""
    if ps.n == 0:
        ps.time += frame_dt
        return stats
    e = _begin(ps, solver, boundary, bonds)
    g = float(np.linalg.norm(solver._gravity_host))
    dt_g = 0.25 * math.sqrt(solver.h / g) if g > 0 else float("inf")
    dt_bond = bonds.stable_dt(ps) if bonds is not None else float("inf")   # changes only on re-bonding
    remaining = float(frame_dt)
    while remaining > 1e-12:
        # the same bounds as SPHSolver.stable_dt
        vmax, mu_particles = (float(v) for v in e.limits())
        mu_max = mu_particles if ps.particle_viscosity_active else solver.mu
        dt = min(solver.cfl * solver.h / (solver.c + vmax), dt_g, solver.max_dt, dt_bond, remaining)
        if mu_max > 0:
            dt = min(dt, _VISC_DT_FACTOR * solver.h ** 2 / (mu_max / solver.rho0))
        if _substep(e, ps, solver, boundary, dt, max_speed, stats, obstacles, thermal, bonds):
            dt_bond = bonds.stable_dt(ps)
        remaining -= dt
    _end(e, ps, bonds)
    return stats


def advance(ps, solver, boundary, dt, max_speed, stats=None, obstacles=(), thermal=None, bonds=None):
    """One substep, same contract as integrator.advance. Used by the tests; step_frame is the fast path."""
    e = _begin(ps, solver, boundary, bonds)
    _substep(e, ps, solver, boundary, dt, max_speed, stats, obstacles, thermal, bonds)
    _end(e, ps, bonds)
