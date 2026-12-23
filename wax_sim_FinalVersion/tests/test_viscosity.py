"""
Viscosity tests (milestone 2, constant dynamic viscosity).

Shear-wave test: a transverse velocity v_x = A sin(k y) in a free block decays
as exp(-ν k² t), with ν = μ/ρ0. We measure the decay by projecting the velocity
onto the sine mode, which is less sensitive to edge particles than max |v|.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation import BoxBoundary, ParticleSystem, SPHSolver, StepStats, step_frame  # noqa: E402

DX = 0.01
H = 2.0 * DX
RHO0 = 800.0
MASS = RHO0 * DX ** 3


def _shear_decay_rate(mu, wavelength=0.24, nx=8, ny=24, nz=8, seconds=0.5, amp=0.05):
    ps = ParticleSystem()
    ps.add_block([0.1, 0.1, 0.1], [nx, ny, nz], DX, MASS)
    y = ps.pos[:, 1] - 0.1
    k = 2.0 * np.pi / wavelength
    basis = np.sin(k * y)
    ps.vel[:, 0] = amp * basis

    solver = SPHSolver(H, RHO0, 15.0, [0.0, 0.0, 0.0], 0.25, 5e-4,
                       artificial_viscosity_alpha=0.1, dynamic_viscosity=mu)
    boundary = BoxBoundary([-1.0, -1.0, -1.0], [2.0, 2.0, 2.0], 0.5 * DX, 0.0, 0.0)
    stats = StepStats()

    def mode_amplitude():
        return float((ps.vel[:, 0] * basis).sum() / (basis ** 2).sum())

    times, amps = [], []
    for _ in range(int(round(seconds * 60))):
        step_frame(ps, solver, boundary, 1.0 / 60.0, 10.0, stats)
        times.append(ps.time)
        amps.append(mode_amplitude())
    slope = np.polyfit(np.array(times), np.log(np.abs(np.array(amps))), 1)[0]
    predicted = (mu / RHO0) * k * k
    return -slope, predicted, stats.velocity_clamps


def test_viscous_term_conserves_momentum():
    """Pair-antisymmetric viscous forces: Σ m_i a_i = 0 with pressure off, gravity off."""
    rng = np.random.default_rng(5)
    ps = ParticleSystem()
    ps.add_particles(rng.random((300, 3)) * 0.05, MASS, velocity=rng.normal(0, 1.0, (300, 3)))
    solver = SPHSolver(H, RHO0, 15.0, [0.0, 0.0, 0.0], artificial_viscosity_alpha=0.0,
                       dynamic_viscosity=2.0)
    acc = solver.compute_accelerations(ps)
    net = (ps.mass[:, None] * acc).sum(axis=0)
    gross = np.abs(ps.mass[:, None] * acc).sum()
    assert np.linalg.norm(net) / gross < 1e-10


def test_no_viscosity_gives_no_shear_decay():
    rate, _, clamps = _shear_decay_rate(0.0, seconds=0.5)
    assert abs(rate) < 0.2, f"control decay {rate:.3f}/s should be ~0"
    assert clamps == 0


def test_decay_increases_with_viscosity():
    rate_lo, _, _ = _shear_decay_rate(1.0, seconds=0.5)
    rate_hi, _, _ = _shear_decay_rate(2.0, seconds=0.5)
    assert rate_hi > rate_lo > 0.0, (rate_lo, rate_hi)


def test_decay_rate_within_factor_two_of_analytic():
    """
    Documented tolerance: with h = 2·dx the measured damping of a 24-particle-per-
    wavelength shear mode is about 0.6-0.7 of the analytic νk² (SPH discretisation of the
    Laplacian). The test accepts a factor of two, see VALIDATION.md.
    """
    rate, predicted, clamps = _shear_decay_rate(2.0, seconds=0.5)
    ratio = rate / predicted
    assert 0.5 < ratio < 2.0, f"measured {rate:.3f}/s vs predicted {predicted:.3f}/s (ratio {ratio:.2f})"
    assert clamps == 0


def test_viscous_time_step_bound():
    ps = ParticleSystem()
    ps.add_particles([[0.0, 0.0, 0.0]], MASS)
    solver = SPHSolver(H, RHO0, 15.0, [0.0, 0.0, 0.0], max_dt=1.0, dynamic_viscosity=10.0)
    dt = solver.stable_dt(ps)
    assert dt <= 0.125 * H ** 2 / (10.0 / RHO0) + 1e-15


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
