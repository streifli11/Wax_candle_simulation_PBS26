"""Colour mapping for particles: phase view and temperature view.

Temperature ramp (as requested in the brief): blue (cold) → yellow (warm) → orange (hot) → red (very hot).
Phase view: solid wax cream, liquid wax amber. Temperature is not simulated yet, so the temperature
view is only meaningful from milestone 3 onwards.
"""
import numpy as np

from simulation.particle_system import LIQUID, SOLID

SOLID_COLOR = np.array([0.93, 0.87, 0.70])
LIQUID_COLOR = np.array([0.96, 0.62, 0.22])

_RAMP_T = np.array([0.0, 0.4, 0.7, 1.0])
_RAMP_RGB = np.array([
    [0.15, 0.35, 0.95],   # blue    (cold)
    [0.98, 0.90, 0.20],   # yellow  (warm)
    [0.98, 0.50, 0.10],   # orange  (hot)
    [0.85, 0.10, 0.08],   # red     (very hot)
])


def temperature_ramp(t_norm):
    """Map normalised temperature in [0, 1] to RGB in [0, 1]. Accepts arrays."""
    t = np.clip(np.asarray(t_norm, dtype=float), 0.0, 1.0)
    r = np.interp(t, _RAMP_T, _RAMP_RGB[:, 0])
    g = np.interp(t, _RAMP_T, _RAMP_RGB[:, 1])
    b = np.interp(t, _RAMP_T, _RAMP_RGB[:, 2])
    return np.stack([r, g, b], axis=-1)


def particle_colors(ps, mode="phase", t_min=20.0, t_max=90.0):
    """Per-particle RGB array of shape (N, 3), float32."""
    if mode == "temperature":
        span = max(t_max - t_min, 1e-9)
        return temperature_ramp((ps.temperature - t_min) / span).astype(np.float32)
    if mode == "dye":
        # Dyed wax: liquid shows the pure colour, solid is slightly washed towards cream (opaque wax).
        solid = (ps.phase != LIQUID)[:, None]
        return np.where(solid, 0.78 * ps.dye + 0.22 * SOLID_COLOR, ps.dye).astype(np.float32)
    colors = np.where((ps.phase == LIQUID)[:, None], LIQUID_COLOR, SOLID_COLOR)
    if not np.isin(ps.phase, (SOLID, LIQUID)).all():
        raise ValueError("unknown phase value")
    return colors.astype(np.float32)
