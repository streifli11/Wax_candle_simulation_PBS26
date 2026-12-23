"""Two-candle scene: dye mixing, plate, per-candle height, wandering heat source, backend helpers."""
import copy
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation import LIQUID, SOLID, DishObstacle, ParticleSystem  # noqa: E402
from simulation.config_loader import load_material_config, load_simulation_config  # noqa: E402
from simulation.dye import lattice_weight_sum, mix_dye  # noqa: E402
from simulation.neighbor_search import build_pairs  # noqa: E402
from simulation.scene_builder import build_candle_scene  # noqa: E402
from simulation.thermal_solver import HeatSource  # noqa: E402

DX = 0.01
H = 2.0 * DX
MASS = 800.0 * DX ** 3


def _cfg():
    return copy.deepcopy(load_simulation_config())


# ---------------------------------------------------------------- dye mixing
def _two_colour_block(phase=LIQUID):
    ps = ParticleSystem()
    ps.add_block([0.1, 0.1, 0.1], (6, 4, 4), DX, MASS, phase=phase)
    left = ps.pos[:, 0] < 0.13
    ps.dye[left] = [1.0, 0.0, 0.0]
    ps.dye[~left] = [0.0, 0.0, 1.0]
    ps.dye_mix_rate = 5.0
    ps.dye_norm = lattice_weight_sum(DX, H)
    return ps


def _mix(ps, seconds, dt=5e-4):
    for _ in range(int(seconds / dt)):
        i, j, r2 = build_pairs(ps.pos, H)
        mix_dye(ps, (i, j, r2), dt, H)


def test_mixing_conserves_total_dye_and_blends_liquid():
    ps = _two_colour_block()
    before = ps.dye.sum(axis=0)
    spread0 = ps.dye[:, 0].std()
    _mix(ps, 2.0)
    assert np.allclose(ps.dye.sum(axis=0), before, rtol=1e-9), "total amount of each colour must be conserved"
    assert ps.dye[:, 0].std() < 0.6 * spread0, "red must spread out through the liquid"
    assert ps.dye.min() >= 0.0 and ps.dye.max() <= 1.0


def test_solid_wax_does_not_mix():
    ps = _two_colour_block(phase=SOLID)
    before = ps.dye.copy()
    _mix(ps, 0.5)
    assert np.array_equal(ps.dye, before)


def test_mixing_rate_zero_is_off():
    ps = _two_colour_block()
    ps.dye_mix_rate = 0.0
    before = ps.dye.copy()
    i, j, r2 = build_pairs(ps.pos, H)
    mix_dye(ps, (i, j, r2), 1e-3, H)
    assert np.array_equal(ps.dye, before)


def test_a_liquid_next_to_solid_keeps_its_colour():
    ps = _two_colour_block()
    ps.phase[ps.pos[:, 0] >= 0.13] = SOLID           # the blue half is frozen
    blue = ps.dye[ps.pos[:, 0] >= 0.13].copy()
    _mix(ps, 0.5)
    assert np.array_equal(ps.dye[ps.pos[:, 0] >= 0.13], blue)


# ---------------------------------------------------------------- plate
def _dish():
    return DishObstacle(centre_xz=[0.15, 0.15], r_in=0.125, r_out=0.133, y_floor=0.006, y_rim=0.024,
                        particle_radius=0.5 * DX)


def test_particle_below_plate_floor_is_lifted_and_stopped():
    dish = _dish()
    ps = ParticleSystem()
    ps.add_particles([[0.15, 0.008, 0.15]], MASS, velocity=[[0.0, -2.0, 0.0]])
    dish.apply(ps)
    assert abs(ps.pos[0, 1] - (0.006 + 0.005)) < 1e-12
    assert ps.vel[0, 1] >= 0.0


def test_particle_in_rim_leaves_through_nearest_face_and_never_ends_inside():
    dish = _dish()
    ps = ParticleSystem()
    # inner side of the rim, outer side of the rim, and on top of the rim
    ps.add_particles([[0.15 + 0.1245, 0.015, 0.15], [0.15 + 0.1335, 0.015, 0.15], [0.15 + 0.129, 0.0235, 0.15]],
                     MASS, velocity=[[1.0, 0, 0], [-1.0, 0, 0], [0, -1.0, 0]])
    dish.apply(ps)
    r = np.hypot(ps.pos[:, 0] - 0.15, ps.pos[:, 2] - 0.15)
    assert r[0] <= 0.125 - 0.005 + 1e-12, "inner-side particle stays inside the plate"
    assert r[1] >= 0.133 + 0.005 - 1e-12, "outer-side particle stays outside"
    assert ps.pos[2, 1] >= 0.024 + 0.005 - 1e-12, "top-side particle rests on the rim"
    assert ps.vel[0, 0] <= 0 and ps.vel[1, 0] >= 0 and ps.vel[2, 1] >= 0


def test_particles_outside_the_plate_are_untouched():
    dish = _dish()
    ps = ParticleSystem()
    ps.add_particles([[0.01, 0.003, 0.01], [0.15, 0.1, 0.15]], MASS)
    before = ps.pos.copy()
    dish.apply(ps)
    assert np.array_equal(ps.pos, before)


# ---------------------------------------------------------------- scene
def test_two_candles_with_colours_heights_plate_and_sources():
    cfg = _cfg()
    sc = build_candle_scene(cfg, load_material_config())
    ps = sc["ps"]
    c = cfg["candle"]
    assert len(sc["thermal"].sources) == len(c["centres_xz_m"]) == 2
    assert any(isinstance(o, DishObstacle) for o in sc["obstacles"])
    red = ps.dye[:, 0] > 0.5
    blue = ps.dye[:, 2] > 0.5
    assert red.any() and blue.any() and not (red & blue).any()
    assert ps.pos[red, 0].max() < ps.pos[blue, 0].min(), "red candle stands left of the blue one"
    assert ps.pos[red, 1].max() > ps.pos[blue, 1].max(), "red candle is taller"
    base = c["plate"]["floor_thickness_m"]
    assert abs(ps.pos[:, 1].min() - (base + 0.5 * DX)) < 1e-9, "candles stand on the plate"
    # each heat source sits above its own candle, at the same height relative to that candle's top
    gaps = []
    for src, mask in zip(sc["thermal"].sources, (red, blue)):
        assert abs(src.center[0] - ps.pos[mask, 0].mean()) < 1e-3
        gaps.append(src.center[1] - ps.pos[mask, 1].max())
        assert abs(gaps[-1]) < 0.02
    assert abs(gaps[0] - gaps[1]) < 1e-9
    assert np.all(ps.phase == SOLID)
    assert ps.dye_mix_rate > 0.0


def test_single_candle_config_still_works():
    cfg = _cfg()
    for key in ("centres_xz_m", "heights_m", "colours_rgb"):
        cfg["candle"].pop(key, None)
    cfg["candle"]["plate"]["enabled"] = False
    cfg["candle"]["base_y_m"] = 0.0
    sc = build_candle_scene(cfg, load_material_config())
    assert len(sc["thermal"].sources) == 1
    assert not any(isinstance(o, DishObstacle) for o in sc["obstacles"])


# ---------------------------------------------------------------- wandering heat source
def test_wander_stays_within_amplitude_and_height_is_constant():
    src = HeatSource(center=(0.15, 0.1, 0.15), sigma=0.02, power_w=100.0, wander_amplitude=0.012,
                     wander_period=4.0, wander_seed=3)
    pts = np.array([src.position(t) for t in np.arange(0.0, 60.0, 0.05)])
    off = np.hypot(pts[:, 0] - 0.15, pts[:, 2] - 0.15)
    assert off.max() <= 0.012 + 1e-12
    assert off.max() > 0.006, "the source must really move"
    assert np.ptp(pts[:, 1]) == 0.0


def test_wander_is_repeatable_with_a_seed_and_differs_between_seeds():
    def path(seed):
        s = HeatSource(center=(0.0, 0.0, 0.0), sigma=0.02, power_w=1.0, wander_amplitude=0.01, wander_seed=seed)
        return np.array([s.position(t) for t in np.linspace(0, 10, 50)])
    assert np.array_equal(path(1), path(1))
    assert not np.allclose(path(1), path(2))


def test_no_wander_means_fixed_source():
    src = HeatSource(center=(0.1, 0.2, 0.3), sigma=0.02, power_w=1.0)
    assert src.position(0.0) == src.position(50.0) == (0.1, 0.2, 0.3)


def test_heat_source_power_is_exact_while_it_wanders():
    cfg = _cfg()
    sc = build_candle_scene(cfg, load_material_config())
    ps, thermal = sc["ps"], sc["thermal"]
    for t in (0.0, 1.7, 5.3):
        ps.time = t
        total = float(np.sum(ps.mass * thermal.source_rate(ps)))
        expected = sum(s.power_w for s in thermal.sources)
        assert abs(total - expected) < 1e-6 * expected


# ---------------------------------------------------------------- backend helpers
def test_to_host_is_a_noop_on_the_cpu_backend_and_host_methods_work():
    ps = ParticleSystem()
    ps.add_block([0.1, 0.1, 0.1], (3, 3, 3), DX, MASS)
    host = ps.to_host()
    assert isinstance(host.pos, np.ndarray)
    assert host.kinetic_energy() == 0.0 and host.is_finite()
    assert np.allclose(host.center_of_mass(), ps.center_of_mass())


def test_neighbour_search_accepts_host_arrays():
    pts = np.random.default_rng(0).random((50, 3)) * 0.05
    i, j, r2 = build_pairs(pts, H)
    assert isinstance(i, np.ndarray) and (r2 < H * H).all()
