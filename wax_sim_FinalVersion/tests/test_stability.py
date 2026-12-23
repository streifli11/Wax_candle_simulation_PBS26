"""Numerical stability: finiteness, bounded speeds and time-step convergence."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation import BoxBoundary, ParticleSystem, SPHSolver, StepStats, step_frame  # noqa: E402

DX = 0.01
H = 2.0 * DX
RHO0 = 800.0


def _run(max_dt, seconds):
    ps = ParticleSystem()
    ps.add_block([0.1, 0.05, 0.1], [6, 6, 6], DX, RHO0 * DX ** 3)
    solver = SPHSolver(H, RHO0, 15.0, [0.0, -9.81, 0.0], 0.25, max_dt)
    boundary = BoxBoundary([0, 0, 0], [0.3, 0.3, 0.3], 0.5 * DX, 0.0, 0.3)
    stats = StepStats()
    for _ in range(int(round(seconds * 60))):
        step_frame(ps, solver, boundary, 1.0 / 60.0, 10.0, stats)
    return ps, stats


def test_no_nan_and_no_velocity_clamping_in_settling_run():
    ps, stats = _run(5e-4, 1.0)
    assert ps.is_finite()
    assert stats.velocity_clamps == 0
    assert np.isfinite(ps.density).all()


def test_halving_time_step_does_not_change_settled_state():
    ps_a, _ = _run(5e-4, 1.0)
    ps_b, _ = _run(2.5e-4, 1.0)
    com_a = ps_a.center_of_mass()
    com_b = ps_b.center_of_mass()
    diff = np.linalg.norm(com_a - com_b)
    assert diff < 0.5 * DX, f"centre of mass differs by {diff * 1000:.2f} mm"


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
