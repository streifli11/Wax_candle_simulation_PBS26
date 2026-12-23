"""Thermal solver: energy conservation, heat-source budget, hot-to-cold flow, conduction rate."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation import ParticleSystem, SPHSolver, SOLID  # noqa: E402
from simulation.config_loader import load_material_config  # noqa: E402
from simulation.material import WaxMaterial  # noqa: E402
from simulation.thermal_solver import HeatSource, ThermalSolver  # noqa: E402

DX = 0.01
H = 2.0 * DX


def _material(scale=1.0):
    return WaxMaterial(load_material_config()["wax"], conductivity_scale=scale)


def _block(counts=(8, 8, 8), origin=(0.1, 0.1, 0.1)):
    ps = ParticleSystem()
    ps.add_block(list(origin), list(counts), DX, 920 * DX ** 3, phase=SOLID)
    return ps


def test_conduction_conserves_total_thermal_energy():
    """Σ m_i H_i is constant under conduction alone (no source, no loss): exact up to round-off."""
    mat = _material(100.0)
    ps = _block()
    th = ThermalSolver(mat, H)
    th.initialise(ps, 20.0)
    ps.temperature[ps.pos[:, 0] > 0.115] = 60.0
    ps.enthalpy = mat.enthalpy_from_temperature(ps.temperature)
    th._update_state(ps)
    solver = SPHSolver(H, 920.0, 15.0, [0.0, 0.0, 0.0])
    e0 = float((ps.mass * ps.enthalpy).sum())
    for _ in range(200):
        solver.compute_accelerations(ps)
        th.step(ps, solver.last_pairs, 2e-4)
    e1 = float((ps.mass * ps.enthalpy).sum())
    assert abs(e1 - e0) <= 1e-12 * abs(e0), (e1 - e0)


def test_heat_flows_from_hot_to_cold():
    mat = _material(100.0)
    ps = _block()
    th = ThermalSolver(mat, H)
    th.initialise(ps, 20.0)
    hot = ps.pos[:, 0] > 0.115
    ps.temperature[hot] = 60.0
    ps.enthalpy = mat.enthalpy_from_temperature(ps.temperature)
    th._update_state(ps)
    solver = SPHSolver(H, 920.0, 15.0, [0.0, 0.0, 0.0])
    spread0 = ps.temperature.max() - ps.temperature.min()
    for _ in range(300):
        solver.compute_accelerations(ps)
        th.step(ps, solver.last_pairs, 2e-4)
    spread1 = ps.temperature.max() - ps.temperature.min()
    assert spread1 < spread0
    assert ps.temperature[hot].mean() < 60.0
    assert ps.temperature[~hot].mean() > 20.0


def test_heat_source_delivers_exactly_its_power():
    """Σ m_i dH_i/dt = P for the Gaussian source, so energy added = P·t."""
    mat = _material(100.0)
    ps = _block()
    src = HeatSource(center=(0.14, 0.14, 0.14), sigma=0.02, power_w=50.0)
    th = ThermalSolver(mat, H, [src])
    th.initialise(ps, 20.0)
    solver = SPHSolver(H, 920.0, 15.0, [0.0, 0.0, 0.0])
    e0 = float((ps.mass * ps.enthalpy).sum())
    t_total = 0.0
    for _ in range(100):
        solver.compute_accelerations(ps)
        th.step(ps, solver.last_pairs, 1e-3)
        t_total += 1e-3
    added = float((ps.mass * ps.enthalpy).sum()) - e0
    assert np.isclose(added, 50.0 * t_total, rtol=1e-9)


def test_heat_source_is_nonuniform_and_local():
    mat = _material()
    ps = _block()
    src = HeatSource(center=(0.14, 0.14, 0.14), sigma=0.015, power_w=50.0)
    th = ThermalSolver(mat, H, [src])
    th.initialise(ps, 20.0)
    rate = th.source_rate(ps)
    d = np.linalg.norm(ps.pos - np.array(src.center), axis=1)
    near = rate[d < 0.02]
    far = rate[d > 0.05]
    assert near.mean() > 10 * (far.mean() if far.size else 1.0)
    assert np.all(rate[d > 3 * src.sigma] == 0.0)


def test_conduction_decay_rate_matches_alpha_k_squared_within_factor_two():
    """
    A sinusoidal temperature profile decays as exp(-α k² t), α = k_s/(ρ c_p).
    A test-only conductivity boost (×3000) makes the decay measurable in 1.5 s of simulated time.
    """
    scale = 3000.0
    mat = _material(scale)
    L = 0.12
    k = 2.0 * np.pi / L
    ps = ParticleSystem()
    ps.add_block([0.1, 0.1, 0.1], [6, 12, 6], DX, 920 * DX ** 3, phase=SOLID)
    basis = np.sin(k * (ps.pos[:, 1] - 0.1))
    th = ThermalSolver(mat, H)
    th.initialise(ps, 60.0)
    ps.temperature = 60.0 + 5.0 * basis
    ps.enthalpy = mat.enthalpy_from_temperature(ps.temperature)
    th._update_state(ps)
    solver = SPHSolver(H, 920.0, 15.0, [0.0, 0.0, 0.0], artificial_viscosity_alpha=0.0)
    dt = 2e-4
    times, amps = [], []
    for step in range(int(1.5 / dt)):
        solver.compute_accelerations(ps)
        th.step(ps, solver.last_pairs, dt)
        if step % 50 == 0:
            times.append(step * dt)
            amps.append(float((ps.temperature - 60.0) @ basis / (basis @ basis)))
    rate = -np.polyfit(np.array(times), np.log(np.abs(np.array(amps))), 1)[0]
    alpha = mat.conductivity(0.0) / (920.0 * 2200.0)
    predicted = alpha * k * k
    ratio = rate / predicted
    assert 0.5 < ratio < 2.0, f"measured {rate:.4f}/s vs predicted {predicted:.4f}/s (ratio {ratio:.2f})"


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
