"""Surface tension (cohesion) and droplet detection."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation import BoxBoundary, ParticleSystem, SPHSolver, StepStats, step_frame, LIQUID, SOLID  # noqa: E402
from simulation.droplets import liquid_bodies, summarise_bodies  # noqa: E402
from simulation.sph_solver import LATTICE_DENSITY_FACTOR, block_particle_mass  # noqa: E402

DX = 0.01
H = 2.0 * DX
RHO = 800.0
M = block_particle_mass(RHO, DX)


def _radii(ps):
    c = ps.center_of_mass()
    d = np.linalg.norm(ps.pos - c, axis=1)
    return float(np.sqrt((d ** 2).mean())), float(d.max())


def _cube_after(gamma, seconds=1.0):
    ps = ParticleSystem()
    ps.add_block([0.1, 0.1, 0.1], [6, 6, 6], DX, M)
    solver = SPHSolver(H, RHO, 15.0, [0.0, 0.0, 0.0], 0.25, 5e-4,
                       artificial_viscosity_alpha=0.1, surface_tension=gamma, cohesion_factor=10.0)
    boundary = BoxBoundary([-1, -1, -1], [2, 2, 2], 0.5 * DX, 0.0, 0.0)
    stats = StepStats()
    for _ in range(int(seconds * 60)):
        step_frame(ps, solver, boundary, 1 / 60, 10.0, stats)
    return ps, stats


def test_lattice_mass_correction_gives_exact_rest_density():
    """A resting lattice must have density ρ0 (within 0.2 %) so that the pressure is zero at rest."""
    ps = ParticleSystem()
    ps.add_block([0.0, 0.0, 0.0], [10, 10, 10], DX, M)
    solver = SPHSolver(H, RHO, 15.0, [0.0, 0.0, 0.0])
    solver.compute_accelerations(ps)
    idx = np.round(ps.pos / DX - 0.5).astype(int)
    inner = np.all((idx >= 2) & (idx <= 7), axis=1)
    assert abs(ps.density[inner].mean() / RHO - 1.0) < 0.002


def test_resting_liquid_cube_without_surface_tension_does_not_expand():
    ps0 = ParticleSystem()
    ps0.add_block([0.1, 0.1, 0.1], [6, 6, 6], DX, M)
    r0 = _radii(ps0)
    ps, stats = _cube_after(0.0, seconds=0.5)
    r1 = _radii(ps)
    assert r1[0] < 1.02 * r0[0], (r0, r1)
    assert stats.velocity_clamps == 0


def test_surface_tension_rounds_a_liquid_cube():
    ps0 = ParticleSystem()
    ps0.add_block([0.1, 0.1, 0.1], [6, 6, 6], DX, M)
    _, max0 = _radii(ps0)
    ps, stats = _cube_after(0.03, seconds=1.0)
    _, max1 = _radii(ps)
    assert max1 < 0.85 * max0, f"corner radius {max0 * 1000:.1f} -> {max1 * 1000:.1f} mm"
    assert ps.is_finite() and stats.velocity_clamps == 0


def test_cohesion_conserves_momentum():
    rng = np.random.default_rng(11)
    ps = ParticleSystem()
    ps.add_particles(rng.random((250, 3)) * 0.05, M, velocity=rng.normal(0, 0.1, (250, 3)))
    solver = SPHSolver(H, RHO, 15.0, [0.0, 0.0, 0.0], artificial_viscosity_alpha=0.0,
                       surface_tension=0.03, cohesion_factor=10.0)
    acc = solver.compute_accelerations(ps)
    net = (ps.mass[:, None] * acc).sum(axis=0)
    gross = np.abs(ps.mass[:, None] * acc).sum()
    assert np.linalg.norm(net) / gross < 1e-10


def test_cohesion_cancels_in_the_bulk():
    """Deep inside a lattice the net cohesive pull is essentially zero; it acts only at the surface."""
    ps = ParticleSystem()
    ps.add_block([0.0, 0.0, 0.0], [12, 12, 12], DX, M)
    base = SPHSolver(H, RHO, 15.0, [0.0, 0.0, 0.0], artificial_viscosity_alpha=0.0)
    coh = SPHSolver(H, RHO, 15.0, [0.0, 0.0, 0.0], artificial_viscosity_alpha=0.0,
                    surface_tension=0.03, cohesion_factor=10.0)
    a0 = base.compute_accelerations(ps).copy()
    a1 = coh.compute_accelerations(ps).copy()
    diff = np.linalg.norm(a1 - a0, axis=1)
    idx = np.round(ps.pos / DX - 0.5).astype(int)
    interior = np.all((idx >= 3) & (idx <= 8), axis=1)
    surface = ~interior
    assert diff[interior].max() < 1e-6 * diff[surface].max()


def test_cohesion_does_not_act_on_solid_particles():
    ps = ParticleSystem()
    ps.add_block([0.0, 0.0, 0.0], [6, 6, 6], DX, M, phase=SOLID)
    base = SPHSolver(H, RHO, 15.0, [0.0, 0.0, 0.0], artificial_viscosity_alpha=0.0)
    coh = SPHSolver(H, RHO, 15.0, [0.0, 0.0, 0.0], artificial_viscosity_alpha=0.0,
                    surface_tension=0.03, cohesion_factor=10.0)
    a0 = base.compute_accelerations(ps).copy()
    a1 = coh.compute_accelerations(ps).copy()
    assert np.allclose(a0, a1, atol=1e-12)


def test_two_separate_blobs_are_two_bodies_and_touching_blobs_are_one():
    ps = ParticleSystem()
    ps.add_block([0.0, 0.0, 0.0], [3, 3, 3], DX, M)
    ps.add_block([0.2, 0.0, 0.0], [3, 3, 3], DX, M)
    _, sizes = liquid_bodies(ps, 1.5 * DX)
    assert len(sizes) == 2 and set(sizes.tolist()) == {27}

    ps2 = ParticleSystem()
    ps2.add_block([0.0, 0.0, 0.0], [3, 3, 3], DX, M)
    ps2.add_block([0.03, 0.0, 0.0], [3, 3, 3], DX, M)
    _, sizes2 = liquid_bodies(ps2, 1.5 * DX)
    assert len(sizes2) == 1


def test_detached_drop_is_counted_and_attached_one_is_not():
    ps = ParticleSystem()
    ps.add_block([0.0, 0.0, 0.0], [3, 3, 3], DX, M, phase=SOLID)
    ps.add_block([0.01, 0.031, 0.01], [2, 2, 2], DX, M, phase=LIQUID)   # touching the solid
    ps.add_block([0.2, 0.2, 0.2], [2, 2, 2], DX, M, phase=LIQUID)       # far away
    s = summarise_bodies(ps, 1.5 * DX)
    assert s["bodies"] == 2
    assert s["detached"] == 1
    assert np.isclose(s["largest_detached_kg"], 8 * M)


def test_pool_mass_counts_only_liquid_on_the_floor():
    from simulation.droplets import pool_mass
    ps = ParticleSystem()
    ps.add_block([0.1, 0.0, 0.1], [2, 1, 2], DX, M, phase=LIQUID)     # on the floor
    ps.add_block([0.1, 0.1, 0.1], [2, 1, 2], DX, M, phase=LIQUID)     # in the air
    ps.add_block([0.2, 0.0, 0.2], [2, 1, 2], DX, M, phase=SOLID)      # solid on the floor
    assert np.isclose(pool_mass(ps, 0.0, DX), 4 * M)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
