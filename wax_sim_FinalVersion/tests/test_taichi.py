"""The Taichi backend must reproduce the NumPy physics. These tests do nothing if Taichi is not installed."""
import copy
import importlib.util

import numpy as np

from simulation import StepStats, integrator
from simulation.config_loader import load_json, load_material_config
from simulation.particle_system import LIQUID, SOLID
from simulation.scene_builder import build_candle_scene, build_scene

HAVE_TAICHI = importlib.util.find_spec("taichi") is not None
FIELDS = ("pos", "vel", "density", "temperature", "enthalpy", "viscosity", "dye", "phase")


def _compare(scene, frames, frame_dt=0.002):
    from simulation import taichi_engine
    cfg = load_json("simulation.json")
    results = []
    for step in (integrator.step_frame, taichi_engine.step_frame):
        ps, solver, boundary, obstacles, thermal, bonds = copy.deepcopy(scene)
        stats = StepStats()
        for _ in range(frames):
            step(ps, solver, boundary, frame_dt, cfg["max_speed_m_s"], stats, obstacles, thermal, bonds)
        results.append((ps, bonds, stats))
    (a, a_bonds, a_stats), (b, b_bonds, b_stats) = results
    for name in FIELDS:
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-8, atol=1e-8, err_msg=name)
    assert a_stats.substeps == b_stats.substeps
    if a_bonds is not None:
        assert len(a_bonds) == len(b_bonds)
        assert np.array_equal(a_bonds.broken, b_bonds.broken)


def test_taichi_matches_numpy_falling_block():
    if not HAVE_TAICHI:
        return
    cfg = load_json("simulation.json")
    ps, solver, boundary, obstacles = build_scene(cfg, load_material_config())
    _compare((ps, solver, boundary, obstacles, None, None), frames=5)


def _candle_with_melt():
    """Candle scene in which the top layers start liquid, so liquid forces, bonds and dye are all active."""
    cfg = load_json("simulation.json")
    cfg["candle"]["heat_source"]["wander_seed"] = 1
    sc = build_candle_scene(cfg, load_material_config())
    ps, material = sc["ps"], sc["material"]
    top = ps.pos[:, 1] > 0.07
    temperature = np.where(top, material.Tm + 5.0, 20.0)
    ps.enthalpy = material.enthalpy_from_temperature(temperature)
    sc["thermal"]._update_state(ps)
    assert (ps.phase == LIQUID).any() and (ps.phase == SOLID).any()
    return sc


def test_taichi_matches_numpy_melting_candle():
    if not HAVE_TAICHI:
        return
    sc = _candle_with_melt()
    _compare(tuple(sc[k] for k in ("ps", "solver", "boundary", "obstacles", "thermal", "bonds")), frames=5)


def test_taichi_matches_numpy_refreezing_candle():
    if not HAVE_TAICHI:
        return
    sc = _candle_with_melt()
    ps, material = sc["ps"], sc["material"]
    # Liquid wax just above the freeze threshold, with strong cooling: it re-solidifies and re-bonds.
    ps.enthalpy = np.where(ps.phase == LIQUID, material.h_solidus + 0.3001 * material.latent, ps.enthalpy)
    sc["thermal"]._update_state(ps)
    for source in sc["thermal"].sources:
        source.enabled = False
    sc["thermal"].environment.h_ambient = 80.0
    liquid_before = int((ps.phase == LIQUID).sum())
    scene = tuple(sc[k] for k in ("ps", "solver", "boundary", "obstacles", "thermal", "bonds"))
    _compare(scene, frames=5)
    integrator.step_frame(ps, sc["solver"], sc["boundary"], 0.01, 10.0, None, sc["obstacles"],
                          sc["thermal"], sc["bonds"])
    assert (ps.phase == LIQUID).sum() < liquid_before      # something really did freeze


def test_taichi_surface_matches_numpy():
    if not HAVE_TAICHI:
        return
    from rendering import taichi_surface
    from rendering.surface_reconstruction import _splat, reconstruct_surface, smooth_taubin, vertex_normals
    dx = 0.01
    pos = _candle_with_melt()["ps"].pos + np.random.default_rng(3).normal(0.0, 0.1 * dx, (814, 3))
    lo = pos.min(axis=0) - 2.5 * dx
    shape = np.ceil((pos.max(axis=0) + 2.5 * dx - lo) / (0.5 * dx)).astype(int) + 1
    np.testing.assert_allclose(taichi_surface.splat(pos, lo, 0.5 * dx, shape, 1.5 * dx, dx ** 3),
                               _splat(pos, lo, 0.5 * dx, shape, 1.5 * dx, dx ** 3), rtol=0, atol=1e-12)

    mesh = reconstruct_surface(pos, dx)
    verts, faces = mesh["verts"].astype(float), mesh["faces"]
    expected = smooth_taubin(verts, faces, 6)
    smoothed, normals = taichi_surface.smooth_and_normals(verts, faces, 6, reference=mesh["normals"])
    np.testing.assert_allclose(smoothed, expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(normals, vertex_normals(expected, faces, reference=mesh["normals"]),
                               rtol=0, atol=1e-6)


def test_taichi_vertex_colours_match_numpy():
    if not HAVE_TAICHI:
        return
    from scipy.spatial import cKDTree
    from rendering import taichi_surface
    rng = np.random.default_rng(4)      # random positions, so that no two particles are equally near a vertex
    pos, colours, verts = rng.random((300, 3)) * 0.1, rng.random((300, 3)), rng.random((1000, 3)) * 0.1
    d, idx = cKDTree(pos).query(verts, k=4)
    w = 1.0 / (d ** 2 + 0.0025 ** 2)
    w /= w.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(taichi_surface.blend_colours(verts, pos, colours, 0.01),
                               np.einsum("vk,vkc->vc", w, colours[idx]), rtol=0, atol=1e-12)
