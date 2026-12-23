import numpy as np

from .backend import xp
from .kernels import poly6, spiky_grad, visc_laplacian
from .neighbor_search import NeighborCache
from .particle_system import LIQUID


# Small value to avoid problems when particles are extremely close
EPS_R2 = 1e-24

# Used to calculate a stable time step for viscosity
VISC_DT_FACTOR = 0.125

# Correction factor for particle density on a regular grid
LATTICE_DENSITY_FACTOR = 1.0098


def block_particle_mass(rho, dx):
    """
    Calculate the mass of one particle.

    The correction factor helps make the density of particles
    on a regular grid equal to the rest density.
    """
    return rho * dx**3 / LATTICE_DENSITY_FACTOR


class SPHSolver:

    def __init__(self, h, rest_density, sound_speed, gravity,
                 cfl=0.25, max_dt=5e-4,
                 artificial_viscosity_alpha=0.1,
                 dynamic_viscosity=0.0,
                 surface_tension=0.0,
                 cohesion_factor=10.0):

        # Check that the main parameters are positive
        if h <= 0 or rest_density <= 0 or sound_speed <= 0:
            raise ValueError("h, rest_density and sound_speed must be positive")

        if dynamic_viscosity < 0:
            raise ValueError("dynamic_viscosity must be non-negative")

        self.h = float(h)
        self.rho0 = float(rest_density)
        self.c = float(sound_speed)

        # Stiffness used in the pressure calculation
        self.stiffness = self.c**2

        # Gravity
        self._gravity_host = np.asarray(gravity, dtype=float)
        self.gravity = xp.asarray(self._gravity_host)

        # Simulation settings
        self.cfl = float(cfl)
        self.max_dt = float(max_dt)

        # Artificial and physical viscosity
        self.alpha = float(artificial_viscosity_alpha)
        self.mu = float(dynamic_viscosity)

        # Surface tension settings
        self.gamma = float(surface_tension)
        self.kappa = float(cohesion_factor)

        # Store particle pairs for possible thermal calculations
        self.last_pairs = None

        # Used to find nearby particles
        self._neighbours = NeighborCache(self.h)

    def compute_accelerations(self, ps):
        """
        Calculate particle density, pressure and acceleration.
        """

        n = ps.n

        # If there are no particles, return an empty array
        if n == 0:
            return xp.zeros((0, 3))

        h = self.h
        m = ps.mass
        x = ps.pos
        v = ps.vel

        # Find all nearby particle pairs
        i, j, r2 = self._neighbours.pairs(x)

        self.last_pairs = (i, j, r2)


        # 1. Calculate density
        rho = xp.bincount(
            i,
            weights=m[j] * poly6(r2, h),
            minlength=n
        )

        ps.density = rho

        # 2. Calculate pressure
        # Linear equation of state
        # Pressure cannot become negative
        p = xp.maximum(
            self.stiffness * (rho - self.rho0),
            0.0
        )

        ps.pressure = p

        # Start with zero acceleration
        acc = xp.zeros((n, 3))

        # Ignore particles paired with themselves
        # Also ignore particles that are extremely close
        mask = (i != j) & (r2 > EPS_R2)

        ii = i[mask]
        jj = j[mask]

        # Distance between the particle pairs
        rvec = x[ii] - x[jj]
        r = xp.sqrt(r2[mask])

        # Calculate the pressure kernel gradient
        grad_w = spiky_grad(rvec, r, h)

        # 3. Calculate pressure forces
        pressure_term = (
            p[ii] / rho[ii]**2
            + p[jj] / rho[jj]**2
        )

        # 4. Artificial viscosity
        if self.alpha > 0.0:

            # Relative velocity between particles
            v_ij = v[ii] - v[jj]

            # Dot product of velocity and particle distance
            vr = xp.einsum("ij,ij->i", v_ij, rvec)

            # Monaghan artificial viscosity
            mu_bar = (
                h * vr /
                (r**2 + 0.01 * h**2)
            )

            # Average density
            rho_bar = 0.5 * (rho[ii] + rho[jj])

            # Only apply artificial viscosity when particles approach
            pi_ij = xp.where(
                vr < 0.0,
                -self.alpha * self.c * mu_bar / rho_bar,
                0.0
            )

            pressure_term = pressure_term + pi_ij

        # Calculate pressure acceleration
        pressure_force = (
            -m[jj, None] *
            pressure_term[:, None] *
            grad_w
        )

        # Add pressure forces to each particle
        for d in range(3):
            acc[:, d] += xp.bincount(
                ii,
                weights=pressure_force[:, d],
                minlength=n
            )

        # 5. Calculate physical viscosity
        if ps.particle_viscosity_active or self.mu > 0.0:

            # Calculate the viscosity kernel
            lap = visc_laplacian(r, h)

            if ps.particle_viscosity_active:

                # Use the smaller viscosity of the two particles
                mu_ij = xp.minimum(
                    ps.viscosity[ii],
                    ps.viscosity[jj]
                )

            else:
                mu_ij = self.mu

            # Viscosity coefficient
            coef = (
                mu_ij /
                (rho[ii] * rho[jj])
                * m[jj]
                * lap
            )

            # Viscosity force depends on the velocity difference
            visc_force = coef[:, None] * (v[jj] - v[ii])

            for d in range(3):
                acc[:, d] += xp.bincount(
                    ii,
                    weights=visc_force[:, d],
                    minlength=n
                )

        # 6. Surface tension / cohesion
        if self.gamma > 0.0:

            # Only liquid particles are affected
            liquid = ps.phase == LIQUID

            cohesion_mask = (
                (i != j)
                & (r2 > EPS_R2)
                & liquid[i]
                & liquid[j]
            )

            ci = i[cohesion_mask]
            cj = j[cohesion_mask]

            # Distance between liquid particles
            crvec = x[ci] - x[cj]
            cr = xp.sqrt(r2[cohesion_mask])

            # Kernel gradient
            cohesion_grad = spiky_grad(crvec, cr, h)

            # Calculate cohesion force
            scale = (
                self.kappa
                * self.gamma
                / (self.rho0 * h)
                * m[cj]
                / self.rho0
            )

            cohesion_force = scale[:, None] * cohesion_grad

            for d in range(3):
                acc[:, d] += xp.bincount(
                    ci,
                    weights=cohesion_force[:, d],
                    minlength=n
                )
        # 7. Add gravity
        acc += self.gravity

        # Save the acceleration in the particle system
        ps.acc = acc

        return acc

    def stable_dt(self, ps):
        """
        Calculate a stable time step for the simulation.

        The time step depends on:
        - Particle velocity and sound speed
        - Gravity
        - Physical viscosity
        - Maximum allowed time step
        """
        # 1. CFL time step
        if ps.n:
            speed = xp.sqrt(
                xp.einsum("ij,ij->i", ps.vel, ps.vel)
            )
            vmax = float(speed.max())
        else:
            vmax = 0.0

        dt_cfl = self.cfl * self.h / (self.c + vmax)

        # 2. Gravity time step

        g = float(np.linalg.norm(self._gravity_host))

        if g > 0:
            dt_gravity = 0.25 * np.sqrt(self.h / g)
        else:
            dt_gravity = float("inf")

        # 3. Viscosity time step

        if ps.particle_viscosity_active and ps.n:
            mu_max = float(ps.viscosity.max())
        else:
            mu_max = self.mu

        if mu_max > 0:

            # Kinematic viscosity
            nu = mu_max / self.rho0

            dt_viscosity = (
                VISC_DT_FACTOR * self.h**2 / nu
            )

        else:
            dt_viscosity = float("inf")

        # 4. Choose the smallest time step
        dt = min(
            dt_cfl,
            dt_gravity,
            dt_viscosity,
            self.max_dt
        )

        return float(dt)