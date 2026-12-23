"""Solidification: hysteresis, latent-heat plateau on cooling, and cooled wax keeps its shape."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation import LIQUID, SOLID, BoxBoundary, ParticleSystem, SPHSolver, StepStats, step_frame  # noqa: E402
from simulation.bonds import BondSet  # noqa: E402
from simulation.config_loader import load_material_config  # noqa: E402
from simulation.material import WaxMaterial  # noqa: E402
from simulation.thermal_solver import Environment, ThermalSolver  # noqa: E402

DX = 0.01
H = 2.0 * DX
MAT = WaxMaterial(load_material_config()["wax"], conductivity_scale=100.0)
M = MAT.rho_s * DX ** 3 / 1.0098


def _env():
    """
    Test-only accelerated heat transfer (5000 W/m²K). With the physical 10 W/m²K a 4 cm wax block cools with
    a time constant near one hour, which is far too slow for a test. The physical coefficients are checked in
    test_cooling.py. Here we test the phase-change and bonding logic, not the rate of cooling.
    """
    return Environment(dx=DX, ambient_c=20.0, h_ambient=5000.0, floor_c=20.0, h_floor=5000.0,
                       floor_y=0.0, exposed_threshold=24)


def test_hysteresis_keeps_liquid_above_0_3_and_solid_below_0_5():
    ps = ParticleSystem()
    ps.add_particles([[0, 0, 0], [0, 0, 0]], M, phase=LIQUID)
    ps.phase[:] = [LIQUID, SOLID]
    th = ThermalSolver(MAT, H)
    f_target = np.array([0.4, 0.4])
    ps.enthalpy = MAT.h_solidus + f_target * MAT.latent
    newly = th._update_state(ps)
    assert ps.phase[0] == LIQUID        # liquid stays liquid at f = 0.4
    assert ps.phase[1] == SOLID         # solid stays solid at f = 0.4
    assert not newly[1] and not newly[0]
    ps.enthalpy = MAT.h_solidus + np.array([0.2, 0.2]) * MAT.latent
    newly = th._update_state(ps)
    assert ps.phase[0] == SOLID and newly[0]


def test_cooling_liquid_holds_melting_temperature_while_solidifying():
    """
    Thermal-only cooling over static positions with 0.05 s steps (stable for conduction and loss).
    Solidification must hold T = Tm while the liquid fraction falls monotonically to zero.
    """
    ps = ParticleSystem()
    ps.add_block([0.1, 0.0, 0.1], [4, 4, 4], DX, M, phase=LIQUID)
    th = ThermalSolver(MAT, H, environment=_env())
    th.initialise(ps, MAT.Tm + 1.0)
    ps.phase[:] = LIQUID
    th._update_state(ps)
    solver = SPHSolver(H, MAT.rho_s, 15.0, [0.0, 0.0, 0.0])
    solver.compute_accelerations(ps)
    pairs = solver.last_pairs
    fractions = []
    for _ in range(4000):
        th.step(ps, pairs, 0.05)
        mushy = (ps.liquid_fraction > 0) & (ps.liquid_fraction < 1)
        if mushy.any():
            assert np.allclose(ps.temperature[mushy], MAT.Tm, atol=1e-9)
        fractions.append(ps.liquid_fraction.mean())
        if ps.liquid_fraction.max() <= 0.0:
            break
    fractions = np.array(fractions)
    assert fractions[-1] == 0.0, "the block must fully solidify"
    assert np.all(np.diff(fractions) <= 1e-12), "liquid fraction must not increase while cooling"


def test_solidification_event_rebonds_and_the_cooled_shape_is_kept():
    """
    The solidification event is what matters for shape: after it, bonds hold the particles at their
    cooled configuration. We trigger solidification thermally (cooling is slow in real time), then
    run the mechanics for 1 s. The shape must stay within one particle spacing.
    """
    ps = ParticleSystem()
    ps.add_block([0.1, 0.0, 0.1], [4, 3, 4], DX, M, phase=LIQUID)
    boundary = BoxBoundary([0, 0, 0], [0.3, 0.3, 0.3], 0.5 * DX, 0.0, 0.3)
    th = ThermalSolver(MAT, H, environment=_env())
    th.initialise(ps, MAT.Tm + 20.0)
    ps.phase[:] = LIQUID
    th._update_state(ps)
    solver = SPHSolver(H, MAT.rho_s, 15.0, [0.0, -9.81, 0.0], 0.25, 2e-4, dynamic_viscosity=0.0)
    solver.compute_accelerations(ps)
    bonds = BondSet.from_positions(ps, 1.5 * DX, 300.0, 0.05)
    assert len(bonds) == 0                        # liquid at the start: no bonds

    for _ in range(4000):                         # cool thermally until solid
        newly = th.step(ps, solver.last_pairs, 0.05)
        if newly.any():
            bonds.rebond(ps, newly)
        if np.all(ps.phase == SOLID):
            break
        solver.compute_accelerations(ps)
    assert np.all(ps.phase == SOLID), "blob did not solidify"
    assert len(bonds) > 0, "solidification must create bonds"
    start = ps.pos.copy()

    stats = StepStats()
    while ps.time < 1.0:
        step_frame(ps, solver, boundary, 2e-4, 10.0, stats, [], None, bonds)
    shift = np.linalg.norm(ps.pos - start, axis=1).max()
    assert shift < DX, f"solid blob moved {shift * 1000:.2f} mm after solidifying"
    assert stats.velocity_clamps == 0


def test_fractured_solid_bonds_are_not_healed_by_unrelated_solidification():
    ps = ParticleSystem()
    ps.add_block([0.0, 0.0, 0.0], [3, 1, 1], DX, M, phase=SOLID)
    bonds = BondSet.from_positions(ps, 1.5 * DX, 300.0, 0.05)
    bonds.broken[:] = True
    changed = np.zeros(ps.n, dtype=bool)
    ps.add_particles([[0.5, 0.5, 0.5]], M, phase=LIQUID)
    changed = np.zeros(ps.n, dtype=bool)
    changed[-1] = True
    bonds.rebond(ps, changed)
    assert bonds.broken.all(), "bonds between unchanged solid particles must stay broken"


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
