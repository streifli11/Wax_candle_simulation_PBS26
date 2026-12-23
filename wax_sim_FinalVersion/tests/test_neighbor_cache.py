"""The Verlet neighbour cache must return exactly the pairs of a fresh search, even after motion."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation.neighbor_search import NeighborCache, brute_force_pairs  # noqa: E402


def _set(i, j):
    return set(zip(i.tolist(), j.tolist()))


def test_cache_matches_bruteforce_through_random_motion():
    rng = np.random.default_rng(3)
    h = 0.02
    pos = rng.random((400, 3)) * 0.1
    cache = NeighborCache(h, skin_factor=0.5)
    for step in range(60):
        pos = pos + rng.normal(0, 0.0015, pos.shape)   # some steps exceed the skin, forcing rebuilds
        i, j, r2 = cache.pairs(pos)
        bi, bj, _ = brute_force_pairs(pos, h)
        assert _set(i, j) == _set(bi, bj), f"mismatch at step {step}"
    assert cache.rebuilds > 1


def test_cache_reuses_list_for_small_motion():
    rng = np.random.default_rng(4)
    pos = rng.random((200, 3)) * 0.1
    cache = NeighborCache(0.02, skin_factor=0.5)
    cache.pairs(pos)
    for _ in range(10):
        cache.pairs(pos + 1e-6)
    assert cache.rebuilds == 1


def test_cache_rebuilds_when_particle_count_changes():
    rng = np.random.default_rng(5)
    cache = NeighborCache(0.02)
    cache.pairs(rng.random((50, 3)) * 0.1)
    cache.pairs(rng.random((60, 3)) * 0.1)
    assert cache.rebuilds == 2


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
