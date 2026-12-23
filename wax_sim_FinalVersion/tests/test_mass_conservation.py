"""Particle mass and count are conserved by the integrator and boundary handling."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation import BoxBoundary, ParticleSystem, SPHSolver, StepStats, step_frame  # noqa: E402

DX = 0.01
H = 2.0 * DX
RHO0 = 800.0


def _setup():
    ps = ParticleSystem()
    ps.add_block([0.1, 0.05, 0.1], [6, 6, 6], DX, RHO0 * DX ** 3)
    solver = SPHSolver(H, RHO0, 15.0, [0.0, -9.81, 0.0], 0.25, 5e-4)
    boundary = BoxBoundary([0, 0, 0], [0.3, 0.3, 0.3], 0.5 * DX, 0.0, 0.3)
    return ps, solver, boundary


def test_total_mass_and_count_unchanged():
    ps, solver, boundary = _setup()
    m0 = ps.total_mass()
    n0 = ps.n
    mass_array = ps.mass.copy()
    stats = StepStats()
    for _ in range(60):
        step_frame(ps, solver, boundary, 1.0 / 60.0, 10.0, stats)
    assert ps.n == n0
    assert ps.total_mass() == m0
    assert np.array_equal(ps.mass, mass_array)


def test_masses_are_positive_and_finite():
    ps, solver, boundary = _setup()
    assert np.all(ps.mass > 0) and np.all(np.isfinite(ps.mass))


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
