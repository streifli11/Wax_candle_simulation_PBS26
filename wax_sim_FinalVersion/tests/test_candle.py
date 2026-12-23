"""
Milestone 3 candle scene (integration tests).

These are slower than the unit tests (roughly 30-60 s total), so the scenes are kept short.
"""
import copy
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation import SOLID, StepStats, step_frame  # noqa: E402
from simulation.config_loader import load_material_config, load_simulation_config  # noqa: E402
from simulation.scene_builder import build_candle_scene  # noqa: E402

DX = 0.01


def _scene(power_w=None):
    cfg = copy.deepcopy(load_simulation_config())
    if power_w is not None:
        cfg["candle"]["heat_source"]["power_w"] = power_w
    return build_candle_scene(cfg, load_material_config()), cfg


def test_unheated_candle_keeps_its_shape():
    sc, cfg = _scene(power_w=0.0)
    ps = sc["ps"]
    start = ps.pos.copy()
    stats = StepStats()
    for _ in range(60):
        step_frame(ps, sc["solver"], sc["boundary"], 1 / 60, 10.0, stats, [], sc["thermal"], sc["bonds"])
    displacement = np.linalg.norm(ps.pos - start, axis=1)
    assert displacement.max() < DX, f"largest displacement {displacement.max() * 1000:.2f} mm"
    assert stats.velocity_clamps == 0
    assert np.all(ps.phase == SOLID)


def test_heated_candle_melts_from_the_top_and_stays_stable():
    sc, cfg = _scene(power_w=4000.0)
    ps = sc["ps"]
    mass0 = ps.total_mass()
    stats = StepStats()
    for _ in range(int(3.0 * 60)):
        step_frame(ps, sc["solver"], sc["boundary"], 1 / 60, 10.0, stats, [], sc["thermal"], sc["bonds"])
    assert ps.is_finite()
    assert stats.velocity_clamps == 0
    assert ps.total_mass() == mass0
    assert ps.temperature.max() >= sc["material"].Tm - 1e-6
    top = ps.pos[:, 1] > 0.08
    bottom = ps.pos[:, 1] < 0.03
    assert ps.temperature[top].mean() > ps.temperature[bottom].mean() + 1.0, "heat must reach the top first"
    assert (ps.liquid_fraction[top] > 0).any(), "top wax must start to melt within 3 s at 4 kW"
    assert ps.liquid_fraction[bottom].max() == 0.0, "bottom of the candle must stay solid"




if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
