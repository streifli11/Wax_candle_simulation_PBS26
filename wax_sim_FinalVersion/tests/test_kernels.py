"""Unit tests for SPH kernels: normalization, gradient consistency, Laplacian consistency."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulation.kernels import poly6, spiky_grad, spiky_w, visc_laplacian, visc_w  # noqa: E402


def test_poly6_is_normalized():
    h = 1.0
    r = np.linspace(0.0, h, 200001)
    trapz = getattr(np, "trapezoid", None) or np.trapz  # NumPy 2.x / 1.x
    integral = trapz(4.0 * np.pi * r ** 2 * poly6(r * r, h), r)
    assert abs(integral - 1.0) < 1e-6, integral


def test_poly6_zero_outside_support():
    h = 0.02
    r2 = np.array([h * h, (1.5 * h) ** 2, (2 * h) ** 2])
    assert np.all(poly6(r2, h) == 0.0)


def test_spiky_gradient_matches_numerical_derivative():
    h = 0.02
    r = np.linspace(0.1 * h, 0.9 * h, 25)
    eps = 1e-7 * h
    numeric = (spiky_w(r + eps, h) - spiky_w(r - eps, h)) / (2 * eps)
    rvec = np.zeros((len(r), 3))
    rvec[:, 0] = r
    analytic = spiky_grad(rvec, r, h)[:, 0]
    rel = np.max(np.abs(analytic - numeric)) / np.max(np.abs(numeric))
    assert rel < 1e-6, rel


def test_spiky_gradient_points_from_j_to_i_for_repulsion():
    # For rvec = x_i - x_j the gradient should point from i towards j (negative
    # along rvec), so that -m_j * p * grad gives a repulsive acceleration on i.
    h = 0.02
    rvec = np.array([[0.5 * h, 0.0, 0.0]])
    g = spiky_grad(rvec, np.array([0.5 * h]), h)
    assert g[0, 0] < 0.0


def test_visc_laplacian_matches_numerical_laplacian():
    # ∇²W = W'' + (2/r) W' for a radial function in 3D.
    h = 0.02
    r = np.linspace(0.2 * h, 0.9 * h, 15)
    eps = 1e-3 * h
    w = lambda x: visc_w(x, h)
    w1 = (w(r + eps) - w(r - eps)) / (2 * eps)
    w2 = (w(r + eps) - 2 * w(r) + w(r - eps)) / eps ** 2
    numeric = w2 + 2.0 / r * w1
    analytic = visc_laplacian(r, h)
    rel = np.max(np.abs(analytic - numeric)) / np.max(np.abs(numeric))
    assert rel < 1e-3, rel


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
