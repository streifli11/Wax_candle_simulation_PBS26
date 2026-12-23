"""Tests for the pure (non-GL) rendering code: camera maths, colour ramps, geometry, and scene builder."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rendering.camera import OrbitCamera  # noqa: E402
from rendering.materials import LIQUID_COLOR, SOLID_COLOR, particle_colors, temperature_ramp  # noqa: E402
from rendering.scene_geometry import box_edges, sphere_mesh  # noqa: E402
from simulation import ParticleSystem, LIQUID, SOLID  # noqa: E402
from simulation.config_loader import load_material_config, load_simulation_config  # noqa: E402
from simulation.scene_builder import build_scene  # noqa: E402


def _project(view, proj, p):
    q = proj @ view @ np.append(p, 1.0)
    return q[:3] / q[3]


def test_view_matrix_is_rigid_and_looks_at_target():
    cam = OrbitCamera(target=(0.1, 0.2, 0.3), distance=0.5, yaw=0.4, pitch=0.2)
    v = cam.view_matrix()
    rot = v[:3, :3]
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(rot), 1.0)
    # The target must project to the centre of the screen.
    ndc = _project(v, cam.projection_matrix(1.0), cam.target)
    assert np.allclose(ndc[:2], 0.0, atol=1e-12)
    # The eye is at the requested distance from the target.
    assert np.isclose(np.linalg.norm(cam.eye() - cam.target), 0.5)


def test_zoom_and_pitch_clamping():
    cam = OrbitCamera(distance=0.5, min_distance=0.1, max_distance=1.0)
    cam.zoom(10.0)
    assert cam.distance == 1.0
    cam.zoom(0.001)
    assert cam.distance == 0.1
    cam.rotate(0.0, 100.0)
    assert cam.pitch <= 1.5


def test_temperature_ramp_endpoints_and_order():
    cold = temperature_ramp(0.0)
    hot = temperature_ramp(1.0)
    assert cold[2] > cold[0]          # blue dominates when cold
    assert hot[0] > hot[2]            # red dominates when very hot
    mid = temperature_ramp(0.4)
    assert mid[0] > 0.9 and mid[1] > 0.8 and mid[2] < 0.5   # yellow at 0.4


def test_particle_colors_distinguish_phases():
    ps = ParticleSystem()
    ps.add_particles([[0, 0, 0], [0, 0, 0]], 1.0, phase=SOLID)
    ps.phase[1] = LIQUID
    cols = particle_colors(ps, "phase")
    assert np.allclose(cols[0], SOLID_COLOR, atol=1e-6)
    assert np.allclose(cols[1], LIQUID_COLOR, atol=1e-6)
    assert cols.dtype == np.float32


def test_sphere_mesh_geometry():
    v, n, t = sphere_mesh([0.1, 0.2, 0.3], 0.05, stacks=8, slices=12)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(v - [0.1, 0.2, 0.3], axis=1), 0.05, atol=1e-5)
    assert t.min() >= 0 and t.max() < len(v)
    assert t.shape[1] == 3


def test_box_edges_has_twelve_segments_on_the_box():
    e = box_edges([0, 0, 0], [1, 2, 3])
    assert e.shape == (24, 3)
    assert np.all((e >= 0) & (e <= [1, 2, 3]))


def test_scene_builder_matches_config():
    sim = load_simulation_config()
    mat = load_material_config()
    ps, solver, boundary, obstacles = build_scene(sim, mat)
    nx, ny, nz = sim["demo_block_counts"]
    assert ps.n == nx * ny * nz
    assert len(obstacles) == 1
    assert np.isclose(solver.mu, sim["dynamic_viscosity_pa_s"])
    assert boundary.inside(ps)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_surface_snapshot_draws_solid_and_liquid_separately(tmp_path=None):
    """The surface snapshot path must run for a mixed solid and liquid state and write an image."""
    import tempfile
    from rendering.snapshot import save_snapshot
    from simulation import LIQUID as _L, SOLID as _S
    ps = ParticleSystem()
    ps.add_block([0.1, 0.1, 0.1], [4, 4, 4], 0.01, 1.0, phase=_S)
    ps.add_block([0.2, 0.0, 0.2], [3, 1, 3], 0.01, 1.0, phase=_L)
    out = pathlib.Path(tempfile.mkdtemp()) / "surf.png"
    save_snapshot(ps, out, [0, 0, 0], [0.3, 0.3, 0.3], style="surface", dx=0.01)
    assert out.exists() and out.stat().st_size > 1000
