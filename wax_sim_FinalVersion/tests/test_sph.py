"""SPH solver tests: density, force symmetry, energy dissipation, stable time step."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation import BoxBoundary, ParticleSystem, SPHSolver, StepStats, step_frame  # noqa: E402

DX = 0.01
H = 2.0 * DX
RHO0 = 800.0
MASS = RHO0 * DX ** 3


def _interior_mask(ps_pos, n_side, margin_cells):
    idx = np.round(ps_pos / DX - 0.5).astype(int)
    lo = margin_cells
    hi = n_side - 1 - margin_cells
    return np.all((idx >= lo) & (idx <= hi), axis=1)


def test_lattice_density_matches_rest_density():
    """A regular lattice at rest spacing should give density ≈ rho0 in its interior."""
    ps = ParticleSystem()
    ps.add_block([0.0, 0.0, 0.0], [10, 10, 10], DX, MASS)
    solver = SPHSolver(H, RHO0, 15.0, [0.0, 0.0, 0.0])
    solver.compute_accelerations(ps)
    interior = _interior_mask(ps.pos, 10, margin_cells=2)
    ratio = ps.density[interior].mean() / RHO0
    assert abs(ratio - 1.0) < 0.02, ratio


def test_pressure_forces_obey_newtons_third_law():
    """Σ m_i a_i^internal = 0 for a compressed random cluster (no gravity)."""
    rng = np.random.default_rng(1)
    ps = ParticleSystem()
    ps.add_particles(rng.random((400, 3)) * 0.04 + 0.05, MASS)
    solver = SPHSolver(H, RHO0, 15.0, [0.0, 0.0, 0.0])
    acc = solver.compute_accelerations(ps)
    net = (ps.mass[:, None] * acc).sum(axis=0)
    gross = np.abs(ps.mass[:, None] * acc).sum()
    assert np.linalg.norm(net) / gross < 1e-12


def test_compressed_cluster_pushes_particles_outward():
    ps = ParticleSystem()
    ps.add_block([0.1, 0.1, 0.1], [6, 6, 6], 0.7 * DX, MASS)
    solver = SPHSolver(H, RHO0, 15.0, [0.0, 0.0, 0.0])
    acc = solver.compute_accelerations(ps)
    assert ps.density.mean() > RHO0
    centre = ps.pos.mean(axis=0)
    radial = np.einsum("ij,ij->i", acc, ps.pos - centre)
    assert (radial > 0).mean() > 0.9


def test_energy_is_dissipated_not_created_on_floor_impact():
    """
    Falling block hits a floor. Total mechanical energy must not rise above its
    initial value (artificial viscosity dissipates impact energy).
    Without the viscosity term this scenario gained roughly 2 J (see VALIDATION.md).
    """
    ps = ParticleSystem()
    ps.add_block([0.1, 0.05, 0.1], [6, 6, 6], DX, MASS)
    solver = SPHSolver(H, RHO0, 15.0, [0.0, -9.81, 0.0], 0.25, 5e-4, artificial_viscosity_alpha=0.1)
    boundary = BoxBoundary([0, 0, 0], [0.3, 0.3, 0.3], 0.5 * DX, 0.0, 0.0)

    def energy():
        return ps.kinetic_energy() + float((ps.mass * 9.81 * ps.pos[:, 1]).sum())

    e0 = energy()
    stats = StepStats()
    worst_gain = -np.inf
    for _ in range(40):
        step_frame(ps, solver, boundary, 1.0 / 60.0, 10.0, stats)
        worst_gain = max(worst_gain, energy() - e0)
    assert worst_gain < 1e-3, f"energy rose by {worst_gain:.4f} J"
    assert stats.velocity_clamps == 0


def test_stable_dt_respects_cfl_and_caps():
    ps = ParticleSystem()
    ps.add_particles([[0.0, 0.0, 0.0]], MASS, velocity=[[0.0, 0.0, 0.0]])
    solver = SPHSolver(H, RHO0, 15.0, [0.0, -9.81, 0.0], cfl=0.25, max_dt=5e-4)
    dt = solver.stable_dt(ps)
    assert 0 < dt <= 5e-4
    assert dt <= 0.25 * H / 15.0 + 1e-15
    ps.vel[0] = [0.0, 100.0, 0.0]
    assert solver.stable_dt(ps) < dt


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
