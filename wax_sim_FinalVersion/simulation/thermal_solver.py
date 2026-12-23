
"""
Thermal solver for SPH particles.

This class handles heat transfer between particles, heat sources and heat
loss to the environment. It also updates the enthalpy, temperature and
phase of each particle.

Heat conduction:
Heat is transferred between neighbouring particles using the SPH method.
The harmonic mean is used for the thermal conductivity of two particles.

Heat sources:
Heat is added around a specified position using a Gaussian distribution.
The weights are normalised so that the total added power equals the
specified power of the heat source.

Heat losses:
Particles can lose heat to the surrounding air or to the floor.
Particles with fewer neighbours are treated as exposed to the air.
Particles close to the floor can lose heat to the floor.

Phase changes:
A solid particle melts when its liquid fraction reaches 0.5.
A liquid particle becomes solid again when its liquid fraction drops
below 0.3. This prevents particles from constantly changing phase
when they are close to the threshold.

Temperature, liquid fraction, viscosity and phase are updated from
enthalpy after every time step. This also takes latent heat into account.
"""

import math
from dataclasses import dataclass, field
from typing import Optional

from .backend import xp
from .kernels import spiky_grad
from .particle_system import LIQUID, SOLID


# Values used to decide when particles change phase
MELT_FRACTION = 0.5
SOLIDIFY_FRACTION = 0.3


@dataclass
class HeatSource:
    center: tuple
    sigma: float
    power_w: float
    cutoff_factor: float = 3.0
    enabled: bool = True
    off_after: Optional[float] = None

    # Parameters for moving the heat source around its original position
    wander_amplitude: float = 0.0
    wander_period: float = 4.0
    wander_seed: Optional[int] = None
    _terms: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        # Create random movement if wandering is enabled
        if self.wander_amplitude > 0.0:
            import random
            rng = random.Random(self.wander_seed)

            # Add a few sine waves with different frequencies
            for weight in (1.0, 0.5, 0.25):
                for axis in (0, 2):
                    freq = rng.uniform(0.6, 1.6) / self.wander_period * (1.0 / weight) ** 0.5
                    self._terms.append(
                        (axis, weight, freq, rng.uniform(0.0, 2.0 * math.pi))
                    )

    def position(self, t):
        """Calculate the current position of the heat source."""
        c = list(self.center)

        # Return the original position if movement is disabled
        if self.wander_amplitude <= 0.0 or not self._terms:
            return tuple(c)

        total = sum(w for a, w, _, _ in self._terms if a == 0)
        off = [0.0, 0.0, 0.0]

        # Calculate the movement in the x and z directions
        for axis, w, freq, phase in self._terms:
            off[axis] += w * math.sin(2.0 * math.pi * freq * t + phase) / total

        # Make sure the movement does not exceed the maximum distance
        r = math.hypot(off[0], off[2])
        scale = self.wander_amplitude * (1.0 if r <= 1.0 else 1.0 / r)

        return (
            c[0] + scale * off[0],
            c[1],
            c[2] + scale * off[2]
        )


@dataclass
class Environment:
    dx: float
    ambient_c: float = 20.0
    h_ambient: float = 0.0
    floor_c: float = 20.0
    h_floor: float = 0.0
    floor_y: float = 0.0
    exposed_threshold: int = 24


class ThermalSolver:
    def __init__(self, material, h, sources=(), environment=None):
        self.material = material
        self.h = float(h)
        self.sources = list(sources)
        self.environment = environment

    def initialise(self, ps, temperature_c):
        """Set the initial temperature and calculate the other properties."""
        ps.temperature = xp.full(ps.n, float(temperature_c))
        ps.enthalpy = self.material.enthalpy_from_temperature(ps.temperature)

        self._update_state(ps)

    def conduction_rate(self, ps, pairs):
        """Calculate heat transfer between neighbouring particles."""
        i, j, r2 = pairs
        h = self.h

        # Ignore particles that are the same or have almost zero distance
        mask = (i != j) & (r2 > 1e-24)
        ii = i[mask]
        jj = j[mask]

        rvec = ps.pos[ii] - ps.pos[jj]
        r = xp.sqrt(r2[mask])

        # Calculate the SPH kernel gradient
        grad_w = spiky_grad(rvec, r, h)
        dot = xp.einsum("ij,ij->i", rvec, grad_w)

        # Calculate the average conductivity of each particle pair
        k = self.material.conductivity(ps.liquid_fraction)
        k_ij = 2.0 * k[ii] * k[jj] / (k[ii] + k[jj])

        rho = ps.density

        # Calculate the heat transfer between the particles
        coef = (
            ps.mass[jj] / (rho[ii] * rho[jj])
            * 4.0 * k_ij * dot
            / (r ** 2 + 0.01 * h * h)
        )

        contrib = coef * (ps.temperature[ii] - ps.temperature[jj])

        # Add all contributions belonging to the same particle
        return xp.bincount(ii, weights=contrib, minlength=ps.n)

    def source_rate(self, ps):
        """Calculate the heat added by all active heat sources."""
        rate = xp.zeros(ps.n)

        for src in self.sources:

            # Skip sources that are disabled or have no power
            if not src.enabled or src.power_w == 0.0:
                continue

            # Check if the source has reached its switch-off time
            if src.off_after is not None and ps.time >= src.off_after:
                continue

            c = xp.asarray(src.position(ps.time), dtype=float)

            # Calculate the distance from every particle to the source
            d2 = xp.einsum("ij,ij->i", ps.pos - c, ps.pos - c)

            reach = src.cutoff_factor * src.sigma
            inside = d2 < reach * reach

            if not inside.any():
                continue

            # Calculate the Gaussian weights
            w = xp.zeros(ps.n)
            w[inside] = xp.exp(
                -d2[inside] / (2.0 * src.sigma ** 2)
            )

            # Normalise the weights so the total power stays correct
            denom = xp.sum(ps.mass * w)

            if denom > 0.0:
                rate += src.power_w * w / denom

        return rate

    def loss_rate(self, ps, pairs):
        """Calculate heat loss to the air and the floor."""
        rate = xp.zeros(ps.n)
        env = self.environment

        if env is None:
            return rate

        # Heat loss from particles exposed to the surrounding air
        if env.h_ambient > 0.0:
            i = pairs[0]
            counts = xp.bincount(i, minlength=ps.n)

            exposed = counts < env.exposed_threshold
            area = env.dx ** 2

            rate[exposed] -= (
                env.h_ambient * area
                * (ps.temperature[exposed] - env.ambient_c)
                / ps.mass[exposed]
            )

        # Heat loss from particles close to the floor
        if env.h_floor > 0.0:
            on_floor = (ps.pos[:, 1] - env.floor_y) < env.dx
            area = env.dx ** 2

            rate[on_floor] -= (
                env.h_floor * area
                * (ps.temperature[on_floor] - env.floor_c)
                / ps.mass[on_floor]
            )

        return rate

    def heat_rate(self, ps, pairs):
        """Combine conduction, heat sources and environmental heat loss."""
        return (
            self.conduction_rate(ps, pairs)
            + self.source_rate(ps)
            + self.loss_rate(ps, pairs)
        )

    def step(self, ps, pairs, dt):
        """Update enthalpy and return particles that became solid."""
        ps.enthalpy = ps.enthalpy + self.heat_rate(ps, pairs) * dt

        return self._update_state(ps)

    def _update_state(self, ps):
        """Update temperature, liquid fraction, phase and viscosity."""
        T, f = self.material.state_from_enthalpy(ps.enthalpy)

        # Remember which particles were liquid before the update
        was_liquid = ps.phase == LIQUID

        # Apply different thresholds for melting and solidification
        is_liquid = xp.where(
            was_liquid,
            f >= SOLIDIFY_FRACTION,
            f >= MELT_FRACTION
        )

        # Find particles that changed from liquid to solid
        newly_solid = was_liquid & ~is_liquid

        # Update all particle properties
        ps.temperature = T
        ps.liquid_fraction = f
        ps.phase = xp.where(is_liquid, LIQUID, SOLID).astype(xp.int8)

        ps.viscosity = self.material.viscosity(T, f)
        ps.particle_viscosity_active = True

        return newly_solid
