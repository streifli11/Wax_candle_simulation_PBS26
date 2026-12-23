"""Static sphere obstacle: particles stay outside, normal velocity is removed, liquid drapes over it."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation import BoxBoundary, ParticleSystem, SPHSolver, SphereObstacle, StepStats, step_frame  # noqa: E402

DX = 0.01
H = 2.0 * DX
RHO0 = 800.0
MASS = RHO0 * DX ** 3
CENTER = [0.15, 0.06, 0.15]
RADIUS = 0.04


def test_particle_inside_sphere_is_projected_to_surface():
    obs = SphereObstacle(CENTER, RADIUS, particle_radius=0.005)
    ps = ParticleSystem()
    ps.add_particles([[0.15, 0.06, 0.15 + 0.01]], MASS, velocity=[[0.0, 0.0, -1.0]])
    obs.apply(ps)
    dist = np.linalg.norm(ps.pos[0] - np.asarray(CENTER))
    assert abs(dist - obs.contact_radius) < 1e-12
    # Velocity directed into the sphere (-z here, along the normal) must be removed.
    normal = (ps.pos[0] - np.asarray(CENTER)) / dist
    assert np.dot(ps.vel[0], normal) >= -1e-12


def test_normal_velocity_into_surface_is_reflected_with_restitution():
    obs = SphereObstacle(CENTER, RADIUS, particle_radius=0.0, restitution=0.5, friction=0.0)
    ps = ParticleSystem()
    start = np.asarray(CENTER) + [0.0, 0.0, RADIUS - 1e-4]
    ps.add_particles([start], MASS, velocity=[[0.0, 0.0, -2.0]])
    obs.apply(ps)
    assert np.isclose(ps.vel[0, 2], 1.0, atol=1e-9)


def test_particle_outside_sphere_is_untouched():
    obs = SphereObstacle(CENTER, RADIUS, particle_radius=0.005)
    ps = ParticleSystem()
    ps.add_particles([[0.0, 0.2, 0.0]], MASS, velocity=[[1.0, -1.0, 0.0]])
    before_pos = ps.pos.copy()
    before_vel = ps.vel.copy()
    obs.apply(ps)
    assert np.array_equal(ps.pos, before_pos)
    assert np.array_equal(ps.vel, before_vel)


def test_liquid_block_never_enters_sphere():
    """Liquid runs off the sphere: there is no adhesion model yet (see VALIDATION.md)."""
    ps = ParticleSystem()
    ps.add_block([0.12, 0.13, 0.12], [4, 4, 4], DX, MASS)
    solver = SPHSolver(H, RHO0, 15.0, [0.0, -9.81, 0.0], 0.25, 5e-4, dynamic_viscosity=2.0)
    boundary = BoxBoundary([0, 0, 0], [0.3, 0.3, 0.3], 0.5 * DX, 0.0, 0.3)
    sphere = SphereObstacle(CENTER, RADIUS, particle_radius=0.5 * DX, friction=0.3)
    stats = StepStats()
    for _ in range(90):
        step_frame(ps, solver, boundary, 1.0 / 60.0, 10.0, stats, obstacles=[sphere])
        assert sphere.outside(ps)
        assert boundary.inside(ps)
    assert ps.is_finite()
    assert stats.velocity_clamps == 0


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
