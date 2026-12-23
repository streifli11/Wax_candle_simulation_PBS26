"""Phase change: enthalpy mapping, latent-heat plateau, melting onset, and viscosity vs temperature."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation import ParticleSystem, SOLID, LIQUID  # noqa: E402
from simulation.config_loader import load_material_config  # noqa: E402
from simulation.material import WaxMaterial  # noqa: E402
from simulation.thermal_solver import HeatSource, ThermalSolver  # noqa: E402
from simulation.sph_solver import SPHSolver  # noqa: E402

DX = 0.01
H = 2.0 * DX


def _mat():
    return WaxMaterial(load_material_config()["wax"])


def test_enthalpy_temperature_round_trip():
    mat = _mat()
    T = np.array([-10.0, 20.0, 50.0, 57.9, 70.0, 90.0])
    H_ = mat.enthalpy_from_temperature(T)
    T_back, f = mat.state_from_enthalpy(H_)
    assert np.allclose(T_back, T, atol=1e-9)
    assert np.all(f[T < mat.Tm] == 0.0)
    assert np.all(f[T > mat.Tm] == 1.0)


def test_latent_heat_plateau_at_melting_point():
    """Inside the mushy zone temperature is held at Tm while the liquid fraction rises from 0 to 1."""
    mat = _mat()
    H_mid = mat.h_solidus + 0.5 * mat.latent
    T, f = mat.state_from_enthalpy(np.array([H_mid]))
    assert T[0] == mat.Tm
    assert abs(f[0] - 0.5) < 1e-12
    H_span = np.linspace(mat.h_solidus, mat.h_liquidus, 50)
    T_span, f_span = mat.state_from_enthalpy(H_span)
    assert np.all(T_span == mat.Tm)
    assert np.all(np.diff(f_span) >= 0)


def test_latent_heat_amount_is_absorbed_before_temperature_rises():
    """Heating a particle past the solidus costs exactly latent heat more than sensible heat would."""
    mat = _mat()
    H_before = mat.h_solidus
    H_after = mat.h_liquidus
    T_after, f_after = mat.state_from_enthalpy(np.array([H_after]))
    assert T_after[0] == mat.Tm and f_after[0] == 1.0
    assert np.isclose(H_after - H_before, mat.latent)


def test_uniform_heating_melts_and_stays_at_melting_point_in_mushy_zone():
    mat = _mat()
    ps = ParticleSystem()
    ps.add_block([0.1, 0.1, 0.1], [4, 4, 4], DX, 920 * DX ** 3, phase=SOLID)
    th = ThermalSolver(mat, H, [HeatSource(center=(0.12, 0.12, 0.12), sigma=0.5, power_w=5000.0)])
    th.initialise(ps, 56.0)
    solver = SPHSolver(H, 920.0, 15.0, [0.0, 0.0, 0.0])
    fractions = []
    for _ in range(12000):
        solver.compute_accelerations(ps)
        th.step(ps, solver.last_pairs, 2e-4)
        if (ps.liquid_fraction > 0).any() and (ps.liquid_fraction < 1).any():
            mushy = (ps.liquid_fraction > 0) & (ps.liquid_fraction < 1)
            assert np.allclose(ps.temperature[mushy], mat.Tm), "mushy particles must sit at Tm"
        fractions.append(ps.liquid_fraction.mean())
        if ps.liquid_fraction.min() >= 1.0:
            break
    assert max(fractions) > 0.5
    assert np.all(np.diff(fractions) >= -1e-12), "liquid fraction must not decrease while heating"


def test_unheated_wax_stays_solid():
    mat = _mat()
    ps = ParticleSystem()
    ps.add_block([0.1, 0.1, 0.1], [4, 4, 4], DX, 920 * DX ** 3, phase=SOLID)
    th = ThermalSolver(mat, H)
    th.initialise(ps, 20.0)
    assert np.all(ps.phase == SOLID)
    assert np.all(ps.liquid_fraction == 0.0)


def test_viscosity_decreases_with_temperature_above_melting():
    mat = _mat()
    T = np.linspace(mat.Tm, mat.Tm + 60, 30)
    mu = mat.viscosity(T, np.ones_like(T))
    assert np.all(np.diff(mu) < 0)
    assert np.isclose(mu[0], mat.mu_ref)


def test_solid_is_much_more_viscous_than_hot_liquid_and_blend_is_smooth():
    mat = _mat()
    mu_solid = mat.viscosity(np.array([20.0]), np.array([0.0]))[0]
    mu_hot = mat.viscosity(np.array([90.0]), np.array([1.0]))[0]
    assert mu_solid > 10.0 * mu_hot
    f = np.linspace(0, 1, 21)
    mu_blend = mat.viscosity(np.full(21, mat.Tm), f)
    assert np.all(np.diff(mu_blend) <= 1e-12)


def test_liquid_viscosity_is_far_above_water_over_the_candle_temperature_range():
    """
    Effective liquid viscosity stays at least 100x water (≈1 mPa·s) up to 30 K above melting, the
    range the candle reaches. At 60 K above melting it falls to ~0.1 Pa·s, still 100x water exactly.
    """
    mat = _mat()
    T = np.linspace(mat.Tm, mat.Tm + 30, 20)
    mu = mat.viscosity(T, np.ones_like(T))
    assert np.all(mu >= 100 * 1e-3)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
