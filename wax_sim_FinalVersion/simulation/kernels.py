"""
SPH smoothing kernels in 3D (Müller et al. 2003 formulations).

All functions take the squared or plain distance r and smoothing length h.
Outside the support radius h every kernel returns zero.

    poly6          W_poly6(r)   used for density          (smooth, cheap)
    spiky          W_spiky(r)   gradient used for pressure (non-vanishing gradient)
    visc_laplacian ∇²W_visc(r)  used for viscosity        (positive everywhere)
"""
import numpy as np

from .backend import xp


def _mod(a):
    """Array module for `a`: the backend's (CuPy) for device arrays, NumPy for host arrays.
    The renderer calls these kernels on host copies of the particles."""
    return xp if hasattr(a, "get") else np

PI = np.pi


def poly6(r2, h):
    """Poly6 kernel W(r) = 315 / (64 π h^9) * (h² - r²)³ for r < h, given r²."""
    diff = h * h - r2
    coeff = 315.0 / (64.0 * PI * h ** 9)
    return _mod(diff).where(diff > 0.0, coeff * diff ** 3, 0.0)


def spiky_w(r, h):
    """Spiky kernel W(r) = 15 / (π h^6) * (h - r)³ for r < h. Used in tests."""
    return _mod(r).where(r < h, 15.0 / (PI * h ** 6) * (h - r) ** 3, 0.0)


def spiky_grad(rvec, r, h):
    """
    Gradient of the spiky kernel evaluated at displacement rvec (shape (P,3)),
    with magnitude r (shape (P,)).

        ∇W_spiky(rvec) = -45 / (π h^6) * (h - r)² * rvec / r     for 0 < r < h

    The result points from j towards i for rvec = x_i - x_j, so
    -m_j * (...) * ∇W produces a repulsive pressure force.
    """
    m = _mod(r)
    coeff = m.where(r < h, -45.0 / (PI * h ** 6) * (h - r) ** 2, 0.0)
    safe_r = m.where(r > 1e-12, r, 1.0)
    return (coeff / safe_r)[:, None] * rvec


def visc_w(r, h):
    """
    Viscosity kernel W(r) = 15 / (2π h³) * (-r³/(2h³) + r²/h² + h/(2r) - 1).
    Only used to verify the Laplacian in tests (requires r > 0).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        w = (15.0 / (2.0 * PI * h ** 3)) * (
            -r ** 3 / (2.0 * h ** 3) + r ** 2 / h ** 2 + h / (2.0 * r) - 1.0
        )
    return _mod(r).where(r < h, w, 0.0)


def visc_laplacian(r, h):
    """∇²W_visc(r) = 45 / (π h^6) * (h - r) for r < h."""
    return _mod(r).where(r < h, 45.0 / (PI * h ** 6) * (h - r), 0.0)
