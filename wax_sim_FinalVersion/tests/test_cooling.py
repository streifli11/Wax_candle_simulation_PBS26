"""Environmental cooling: energy budget identity and approach to ambient."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation import ParticleSystem, SOLID, SPHSolver  # noqa: E402
from simulation.config_loader import load_material_config  # noqa: E402
from simulation.material import WaxMaterial  # noqa: E402
from simulation.thermal_solver import Environment, ThermalSolver  # noqa: E402

DX = 0.01
H = 2.0 * DX
MAT = WaxMaterial(load_material_config()["wax"], conductivity_scale=100.0)


def _env(h_amb=10.0, h_floor=500.0):
    return Environment(dx=DX, ambient_c=20.0, h_ambient=h_amb, floor_c=20.0, h_floor=h_floor,
                       floor_y=0.0, exposed_threshold=24)


def _hot_block(T=80.0, counts=(4, 4, 4), origin=(0.1, 0.1, 0.1)):
    ps = ParticleSystem()
    ps.add_block(list(origin), list(counts), DX, MAT.rho_s * DX ** 3 / 1.0098, phase=SOLID)
    th = ThermalSolver(MAT, H, environment=_env())
    th.initialise(ps, T)
    return ps, th


def test_energy_loss_matches_the_environment_model_exactly():
    """Σ m_i ΔH_i = dt · Σ m_i (loss_i): conduction cancels, so only the environment changes energy."""
    ps, th = _hot_block()
    solver = SPHSolver(H, MAT.rho_s, 15.0, [0.0, 0.0, 0.0])
    solver.compute_accelerations(ps)
    pairs = solver.last_pairs
    loss = th.loss_rate(ps, pairs)
    e0 = float((ps.mass * ps.enthalpy).sum())
    dt = 1e-4
    th.step(ps, pairs, dt)
    de = float((ps.mass * ps.enthalpy).sum()) - e0
    expected = dt * float((ps.mass * loss).sum())
    assert expected < 0.0
    # Enthalpies are about 3e4 J/kg, so compare absolute energy (joules), not a relative difference
    # near round-off. The conduction part cancels exactly and does not appear here.
    assert abs(de - expected) < 1e-10, (de, expected)


def test_hot_block_cools_monotonically_toward_ambient_and_never_below_it():
    """
    Natural convection (10 W/m²K) cools a 1 cm-scale wax block slowly: time constant ρ·c·dx/h ≈ 1 hour
    for one exposed face. Over 0.2 s the drop is small but must be real and monotone.
    """
    ps, th = _hot_block(T=80.0)
    solver = SPHSolver(H, MAT.rho_s, 15.0, [0.0, 0.0, 0.0])
    means = [ps.temperature.mean()]
    for _ in range(400):
        solver.compute_accelerations(ps)
        th.step(ps, solver.last_pairs, 5e-4)
        means.append(ps.temperature.mean())
    means = np.array(means)
    assert np.all(np.diff(means) <= 1e-12)
    assert means[0] - means[-1] > 1e-3
    assert ps.temperature.min() >= 20.0 - 1e-6


def test_floor_contact_cools_bottom_faster_than_top():
    ps, th = _hot_block(T=80.0, origin=(0.1, 0.0, 0.1))
    solver = SPHSolver(H, MAT.rho_s, 15.0, [0.0, 0.0, 0.0])
    for _ in range(300):
        solver.compute_accelerations(ps)
        th.step(ps, solver.last_pairs, 5e-4)
    bottom = ps.pos[:, 1] < 0.5 * DX + DX
    top = ps.pos[:, 1] > ps.pos[:, 1].max() - 0.5 * DX
    assert ps.temperature[bottom].mean() < ps.temperature[top].mean()


def test_without_environment_there_is_no_loss():
    ps = ParticleSystem()
    ps.add_block([0.1, 0.1, 0.1], [4, 4, 4], DX, MAT.rho_s * DX ** 3 / 1.0098, phase=SOLID)
    th = ThermalSolver(MAT, H)
    th.initialise(ps, 80.0)
    assert np.all(th.loss_rate(ps, (np.arange(ps.n), np.arange(ps.n), np.zeros(ps.n))) == 0.0)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
