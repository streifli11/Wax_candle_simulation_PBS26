"""Interface statistics: counts, temperatures, and controls reported as set."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation import LIQUID, SOLID, ParticleSystem  # noqa: E402
from simulation.stats import format_stats, scene_stats  # noqa: E402


def _ps():
    ps = ParticleSystem()
    ps.add_particles([[0, 0, 0], [0.01, 0, 0], [0.02, 0, 0]], 0.5, temperature=20.0, phase=SOLID)
    ps.phase[2] = LIQUID
    ps.temperature = np.array([20.0, 30.0, 70.0])
    ps.time = 1.25
    return ps


def test_counts_and_temperatures():
    s = scene_stats(_ps())
    assert s["solid"] == 2 and s["liquid"] == 1
    assert np.isclose(s["avg_temp_c"], 40.0)
    assert s["max_temp_c"] == 70.0
    assert np.isclose(s["total_mass_kg"], 1.5)
    assert s["time_s"] == 1.25


def test_heat_reported_only_when_on():
    assert scene_stats(_ps(), 2000.0, heat_on=False)["heat_power_w"] == 0.0
    assert scene_stats(_ps(), 2000.0, heat_on=True)["heat_power_w"] == 2000.0


def test_format_contains_key_numbers():
    text = format_stats(scene_stats(_ps(), 4000.0, True, 10.0), fps=60, sim_speed=2)
    assert "avg T" in text and "solid" in text and "4000" in text and "x2" in text


def test_empty_system_is_safe():
    assert format_stats(scene_stats(ParticleSystem())) == "no particles"


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
