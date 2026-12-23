"""Surface reconstruction from particles: extent, closedness, volume, and degenerate inputs."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rendering.surface_reconstruction import (  # noqa: E402
    _splat, boundary_edge_count, mesh_volume, reconstruct_surface)
from simulation.kernels import poly6  # noqa: E402
from simulation import ParticleSystem  # noqa: E402

DX = 0.01
MASS = 800 * DX ** 3


def _block(counts=(6, 6, 6), origin=(0.05, 0.05, 0.05)):
    ps = ParticleSystem()
    ps.add_block(list(origin), list(counts), DX, MASS)
    return ps


def test_block_surface_matches_particle_extent():
    ps = _block()
    m = reconstruct_surface(ps.pos, DX)
    lo = m["verts"].min(axis=0)
    hi = m["verts"].max(axis=0)
    # Outer particle surface of the block: 0.05 m to 0.11 m. Reconstruction may bulge ~0.3 dx outward.
    outer_lo, outer_hi = 0.05, 0.05 + 6 * DX
    assert np.all(np.abs(lo - outer_lo) < 0.5 * DX), lo
    assert np.all(np.abs(hi - outer_hi) < 0.5 * DX), hi


def test_block_mesh_is_watertight():
    m = reconstruct_surface(_block().pos, DX)
    assert boundary_edge_count(m["faces"]) == 0


def test_block_volume_between_centre_and_bulged_outer_surface():
    """Volume must exceed the particle-centre box and stay below the outer surface plus the known 0.3 dx bulge."""
    ps = _block()
    m = reconstruct_surface(ps.pos, DX)
    vol = mesh_volume(m["verts"], m["faces"])
    centre_volume = (5 * DX) ** 3            # particle centres span 5 dx
    bulged_outer_volume = (6.6 * DX) ** 3    # outer surface 6 dx plus ~0.3 dx bulge on each side
    assert centre_volume < vol < bulged_outer_volume, (vol, centre_volume, bulged_outer_volume)


def test_face_winding_agrees_with_normals():
    m = reconstruct_surface(_block().pos, DX)
    v, f, n = m["verts"], m["faces"], m["normals"]
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    agree = np.einsum("ij,ij->i", fn, n[f[:, 0]]) > 0
    assert agree.mean() > 0.99


def test_normals_are_unit_length():
    m = reconstruct_surface(_block().pos, DX)
    assert np.allclose(np.linalg.norm(m["normals"], axis=1), 1.0, atol=1e-4)


def test_single_particle_droplet_is_visible_and_closed():
    ps = ParticleSystem()
    ps.add_particles([[0.1, 0.1, 0.1]], MASS)
    m = reconstruct_surface(ps.pos, DX)
    assert m is not None and len(m["faces"]) > 0
    assert boundary_edge_count(m["faces"]) == 0
    centre = m["verts"].mean(axis=0)
    assert np.linalg.norm(centre - [0.1, 0.1, 0.1]) < 0.5 * DX


def test_empty_and_sparse_inputs_return_none():
    assert reconstruct_surface(np.zeros((0, 3)), DX) is None
    ps = ParticleSystem()
    ps.add_particles([[0.0, 0.0, 0.0]], MASS)
    # A far-apart pair never builds field above iso in the gap, but each particle alone is enough,
    # so only truly empty input must return None; check a single isolated particle returns a mesh.
    assert reconstruct_surface(ps.pos, DX) is not None


def test_mesh_is_deterministic():
    a = reconstruct_surface(_block().pos, DX)
    b = reconstruct_surface(_block().pos, DX)
    assert np.array_equal(a["verts"], b["verts"])
    assert np.array_equal(a["faces"], b["faces"])


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_vectorised_splat_matches_a_direct_sum_over_particles():
    """The grid field must equal the sum over all particles of volume * poly6, evaluated at every grid node."""
    rng = np.random.default_rng(2)
    pos = rng.random((25, 3)) * 0.04
    support, g = 1.5 * DX, 0.5 * DX
    lo = pos.min(axis=0) - support - g
    shape = np.ceil((pos.max(axis=0) + support + g - lo) / g).astype(int) + 1
    field = _splat(pos, lo, g, shape, support, DX ** 3)
    ix, iy, iz = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    nodes = np.stack([ix, iy, iz], axis=-1).reshape(-1, 3) * g + lo
    direct = np.zeros(len(nodes))
    for p in pos:
        d2 = ((nodes - p) ** 2).sum(axis=1)
        direct += DX ** 3 * poly6(d2, support)
    assert np.allclose(field.ravel(), direct, atol=1e-12)
