"""
Particle container. Stores state as struct-of-arrays (NumPy) for vectorized updates.

Units are SI throughout: metres, seconds, kilograms, kelvin/celsius as noted,
Pascal for pressure. Temperature is stored in degrees Celsius.
"""
import numpy as np

from .backend import on_gpu, to_numpy, xp

SOLID = 0
LIQUID = 1
DEFAULT_DYE = (0.93, 0.87, 0.70)   # plain cream wax


class ParticleSystem:
    def __init__(self):
        self.pos = xp.zeros((0, 3))
        self.vel = xp.zeros((0, 3))
        self.acc = xp.zeros((0, 3))
        self.mass = xp.zeros(0)
        self.density = xp.zeros(0)
        self.pressure = xp.zeros(0)
        self.temperature = xp.zeros(0)   # °C, used from milestone 3 onwards
        self.phase = xp.zeros(0, dtype=xp.int8)  # SOLID or LIQUID
        self.enthalpy = xp.zeros(0)              # J/kg (milestone 3)
        self.liquid_fraction = xp.zeros(0)       # 0..1 (milestone 3)
        self.viscosity = xp.zeros(0)             # Pa·s per particle (milestone 3)
        self.particle_viscosity_active = False   # True once a thermal model sets viscosity
        self.dye = xp.zeros((0, 3))              # RGB wax colour per particle (see dye.py)
        self.dye_mix_rate = 0.0                  # 1/s, colour mixing between liquid neighbours (0 = off)
        self.dye_norm = 1.0                      # lattice weight sum, set by the scene builder
        self.time = 0.0

    @property
    def n(self):
        return len(self.pos)

    def add_particles(self, positions, mass, temperature=20.0, phase=LIQUID, velocity=None, dye=None):
        positions = xp.asarray(positions, dtype=xp.float64).reshape(-1, 3)
        k = len(positions)
        vel = xp.zeros((k, 3)) if velocity is None else xp.asarray(velocity, dtype=xp.float64).reshape(-1, 3)
        self.pos = xp.concatenate([self.pos, positions])
        self.vel = xp.concatenate([self.vel, vel])
        self.acc = xp.concatenate([self.acc, xp.zeros((k, 3))])
        self.mass = xp.concatenate([self.mass, xp.full(k, float(mass))])
        self.density = xp.concatenate([self.density, xp.zeros(k)])
        self.pressure = xp.concatenate([self.pressure, xp.zeros(k)])
        self.temperature = xp.concatenate([self.temperature, xp.full(k, float(temperature))])
        self.phase = xp.concatenate([self.phase, xp.full(k, phase, dtype=xp.int8)])
        self.enthalpy = xp.concatenate([self.enthalpy, xp.zeros(k)])
        self.liquid_fraction = xp.concatenate([self.liquid_fraction, xp.zeros(k)])
        self.viscosity = xp.concatenate([self.viscosity, xp.zeros(k)])
        colour = xp.asarray(DEFAULT_DYE if dye is None else dye, dtype=xp.float64)
        self.dye = xp.concatenate([self.dye, xp.tile(colour, (k, 1))])
        return xp.arange(self.n - k, self.n)

    def add_cylinder(self, centre_xz, radius, y_base, height, spacing, particle_mass,
                     temperature=20.0, phase=SOLID, dye=None):
        """Fill a vertical solid cylinder with a lattice of particles at cell centres."""
        cx, cz = centre_xz
        xs = xp.arange(cx - radius - spacing, cx + radius + spacing, spacing) + 0.5 * spacing
        zs = xp.arange(cz - radius - spacing, cz + radius + spacing, spacing) + 0.5 * spacing
        ys = y_base + (xp.arange(int(round(height / spacing))) + 0.5) * spacing
        X, Y, Z = xp.meshgrid(xs, ys, zs, indexing="ij")
        inside = (X - cx) ** 2 + (Z - cz) ** 2 <= radius ** 2
        pts = xp.stack([X[inside], Y[inside], Z[inside]], axis=1)
        return self.add_particles(pts, particle_mass, temperature, phase, dye=dye)

    def add_block(self, origin, counts, spacing, particle_mass,
                  temperature=20.0, phase=LIQUID, velocity=None):
        """
        Fill an axis-aligned lattice block. origin is the lower corner of the block;
        particles are placed at cell centres (origin + (idx + 0.5) * spacing).
        """
        nx, ny, nz = counts
        gx = (xp.arange(nx) + 0.5) * spacing
        gy = (xp.arange(ny) + 0.5) * spacing
        gz = (xp.arange(nz) + 0.5) * spacing
        X, Y, Z = xp.meshgrid(gx, gy, gz, indexing="ij")
        pts = xp.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1) + xp.asarray(origin, dtype=float)
        return self.add_particles(pts, particle_mass, temperature, phase, velocity)

    def to_host(self):
        """Particle state as NumPy arrays (for rendering and diagnostics). Returns self on the CPU backend."""
        if not on_gpu:
            return self
        import copy
        host = copy.copy(self)
        for name, value in vars(self).items():
            if hasattr(value, "get"):
                setattr(host, name, to_numpy(value))
        return host

    def total_mass(self):
        return float(self.mass.sum())

    def _m(self):
        """Array module of this particle system's data: xp on the device, NumPy for the host copy."""
        return xp if hasattr(self.pos, "get") else np

    def kinetic_energy(self):
        m = self._m()
        return float(0.5 * m.sum(self.mass * m.einsum("ij,ij->i", self.vel, self.vel)))

    def center_of_mass(self):
        m = self._m()
        if self.n == 0:
            return m.zeros(3)
        return (self.mass[:, None] * self.pos).sum(axis=0) / self.mass.sum()

    def is_finite(self):
        m = self._m()
        return bool(
            m.isfinite(self.pos).all()
            and m.isfinite(self.vel).all()
            and m.isfinite(self.mass).all()
        )
