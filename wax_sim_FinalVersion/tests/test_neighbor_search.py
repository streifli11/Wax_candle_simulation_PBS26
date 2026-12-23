"""Spatial hash neighbor search must agree exactly with brute force."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation.neighbor_search import brute_force_pairs, build_pairs  # noqa: E402


def _pair_set(i, j):
    return set(zip(i.tolist(), j.tolist()))


def test_pairs_match_bruteforce_random_points():
    rng = np.random.default_rng(42)
    pos = rng.random((300, 3))
    h = 0.1
    i1, j1, r2_1 = build_pairs(pos, h)
    i2, j2, r2_2 = brute_force_pairs(pos, h)
    assert _pair_set(i1, j1) == _pair_set(i2, j2)
    # squared distances should also agree
    order1 = np.lexsort((j1, i1))
    order2 = np.lexsort((j2, i2))
    assert np.allclose(r2_1[order1], r2_2[order2])


def test_pairs_include_self_pairs():
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    i, j, _ = build_pairs(pos, 0.1)
    assert set(zip(i.tolist(), j.tolist())) == {(0, 0), (1, 1)}


def test_pairs_are_symmetric():
    rng = np.random.default_rng(7)
    pos = rng.random((200, 3)) * 0.3
    i, j, _ = build_pairs(pos, 0.05)
    s = _pair_set(i, j)
    assert all((b, a) in s for (a, b) in s)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
