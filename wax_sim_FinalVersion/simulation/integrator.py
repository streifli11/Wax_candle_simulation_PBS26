"""
Time integration.

Semi-implicit (symplectic) Euler:
    a   = solver.compute_accelerations(ps)
    v  += a * dt
    v   = clamp(v)            (numerical safeguard, counted and reported)
    x  += v * dt
    boundary.apply(ps)

Frames are split into substeps. The substep size is recomputed from the
current stability bound each time, so fast motion automatically gets
smaller steps.
"""
from . import backend
from .backend import xp

from .dye import mix_dye


class StepStats:
    def __init__(self):
        self.substeps = 0
        self.velocity_clamps = 0

    def __repr__(self):
        return f"StepStats(substeps={self.substeps}, velocity_clamps={self.velocity_clamps})"


def advance(ps, solver, boundary, dt, max_speed, stats=None, obstacles=(),
            thermal=None, bonds=None):
    acc = solver.compute_accelerations(ps)
    if bonds is not None:
        acc = acc + bonds.acceleration(ps)
        ps.acc = acc
    if thermal is not None:
        newly_solid = thermal.step(ps, solver.last_pairs, dt)
        if bonds is not None and newly_solid is not None and newly_solid.any():
            bonds.rebond(ps, newly_solid)
    if ps.dye_mix_rate > 0.0 and solver.last_pairs is not None:
        mix_dye(ps, solver.last_pairs, dt, solver.h)
    ps.vel += ps.acc * dt

    speed = xp.sqrt(xp.einsum("ij,ij->i", ps.vel, ps.vel))
    over = speed > max_speed
    if over.any():
        ps.vel[over] *= (max_speed / speed[over])[:, None]
        if stats is not None:
            stats.velocity_clamps += int(over.sum())

    ps.pos += ps.vel * dt
    boundary.apply(ps)
    for obstacle in obstacles:
        obstacle.apply(ps)

    if not ps.is_finite():
        raise FloatingPointError(
            f"Non-finite particle state at t={ps.time:.5f}s; reduce time step or check parameters."
        )
    ps.time += dt
    if stats is not None:
        stats.substeps += 1


def step_frame(ps, solver, boundary, frame_dt, max_speed=10.0, stats=None, obstacles=(),
               thermal=None, bonds=None):
    """Advance the system by frame_dt using as many stable substeps as needed."""
    if backend.name == "taichi":
        from . import taichi_engine      # compiled version of the whole loop below
        return taichi_engine.step_frame(ps, solver, boundary, frame_dt, max_speed, stats, obstacles,
                                        thermal, bonds)
    remaining = float(frame_dt)
    while remaining > 1e-12:
        dt = min(solver.stable_dt(ps), remaining)
        if bonds is not None:
            dt = min(dt, bonds.stable_dt(ps))
        advance(ps, solver, boundary, dt, max_speed, stats, obstacles, thermal, bonds)
        remaining -= dt
    return stats
