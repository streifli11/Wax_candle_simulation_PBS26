"""Solid bonds: momentum conservation, restoring behaviour, deactivation on melting, stable time step."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation import ParticleSystem, SOLID, LIQUID  # noqa: E402
from simulation.bonds import BondSet  # noqa: E402

DX = 0.01
M = 920 * DX ** 3


def _cluster():
    ps = ParticleSystem()
    ps.add_block([0.1, 0.1, 0.1], [4, 4, 4], DX, M, phase=SOLID)
    bonds = BondSet.from_positions(ps, 1.5 * DX, 300.0, 0.05)
    return ps, bonds


def test_bonds_are_created_between_neighbours_only():
    ps, bonds = _cluster()
    assert len(bonds) > 0
    d = ps.pos[bonds.j] - ps.pos[bonds.i]
    dist = np.linalg.norm(d, axis=1)
    assert np.all(dist < 1.5 * DX)
    assert np.allclose(bonds.rest, dist, atol=1e-12)


def test_bond_forces_conserve_momentum():
    ps, bonds = _cluster()
    rng = np.random.default_rng(0)
    ps.pos += rng.normal(0, 0.1 * DX, ps.pos.shape)
    ps.vel = rng.normal(0, 0.05, ps.vel.shape)
    acc = bonds.acceleration(ps)
    net = (ps.mass[:, None] * acc).sum(axis=0)
    gross = np.abs(ps.mass[:, None] * acc).sum()
    assert np.linalg.norm(net) / gross < 1e-12


def test_stretched_bond_pulls_particles_together():
    ps = ParticleSystem()
    ps.add_particles([[0.0, 0.0, 0.0], [1.2 * DX, 0.0, 0.0]], M, phase=SOLID)
    bonds = BondSet([0], [1], [DX], 300.0, 0.0)
    acc = bonds.acceleration(ps)
    assert acc[0, 0] > 0 and acc[1, 0] < 0


def test_bonds_deactivate_when_particles_melt():
    ps, bonds = _cluster()
    ps.phase[:] = SOLID
    ps.phase[0] = LIQUID
    ps.pos[0] += [0.5 * DX, 0.0, 0.0]
    acc = bonds.acceleration(ps)
    touching = (bonds.i == 0) | (bonds.j == 0)
    assert not bonds.active_mask(ps)[touching].any()
    assert np.allclose(acc[0], 0.0)


def test_broken_bonds_never_reactivate():
    """A bond broken by melting must stay broken even if both particles are solid again."""
    ps, bonds = _cluster()
    ps.phase[0] = LIQUID
    bonds.acceleration(ps)
    ps.phase[0] = SOLID
    touching = (bonds.i == 0) | (bonds.j == 0)
    assert not bonds.active_mask(ps)[touching].any()
    bonds.acceleration(ps)
    assert not bonds.active_mask(ps)[touching].any()


def test_overstretched_bond_breaks():
    ps = ParticleSystem()
    ps.add_particles([[0.0, 0.0, 0.0], [1.6 * DX, 0.0, 0.0]], M, phase=SOLID)
    bonds = BondSet([0], [1], [DX], 300.0, 0.0)
    bonds.acceleration(ps)
    assert bonds.broken.all()
    assert np.allclose(bonds.acceleration(ps), 0.0)


def test_bond_time_step_is_finite_and_small_enough():
    ps, bonds = _cluster()
    dt = bonds.stable_dt(ps)
    assert 0 < dt < np.inf
    omega = np.sqrt(8 * 300.0 / M)   # generous bound on the number of bonds per particle
    assert dt < 2.0 / omega


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
