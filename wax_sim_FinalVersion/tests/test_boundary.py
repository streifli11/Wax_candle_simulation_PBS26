"""Particles must stay inside the domain and must not pass through the floor."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation import BoxBoundary, ParticleSystem, SPHSolver, StepStats, step_frame  # noqa: E402

DX = 0.01
H = 2.0 * DX
RHO0 = 800.0


def test_fast_particles_stay_inside_box():
    rng = np.random.default_rng(3)
    ps = ParticleSystem()
    ps.add_particles(rng.random((216, 3)) * 0.06 + 0.02, RHO0 * DX ** 3,
                     velocity=rng.normal(0, 8.0, (216, 3)))
    boundary = BoxBoundary([0, 0, 0], [0.1, 0.1, 0.1], 0.5 * DX, 0.0, 0.3)
    solver = SPHSolver(H, RHO0, 15.0, [0.0, -9.81, 0.0])
    boundary.apply(ps)
    stats = StepStats()
    for _ in range(30):
        step_frame(ps, solver, boundary, 1.0 / 60.0, 10.0, stats)
        assert boundary.inside(ps)
    assert ps.is_finite()


def test_floor_contact_never_penetrates():
    ps = ParticleSystem()
    ps.add_block([0.1, 0.05, 0.1], [6, 6, 6], DX, RHO0 * DX ** 3)
    boundary = BoxBoundary([0, 0, 0], [0.3, 0.3, 0.3], 0.5 * DX, 0.0, 0.3)
    solver = SPHSolver(H, RHO0, 15.0, [0.0, -9.81, 0.0])
    stats = StepStats()
    for _ in range(90):
        step_frame(ps, solver, boundary, 1.0 / 60.0, 10.0, stats)
        assert ps.pos[:, 1].min() >= 0.5 * DX - 1e-12


def test_box_too_small_is_rejected():
    try:
        BoxBoundary([0, 0, 0], [0.01, 0.01, 0.01], 0.01)
    except ValueError:
        return
    raise AssertionError("expected ValueError for undersized domain")


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
