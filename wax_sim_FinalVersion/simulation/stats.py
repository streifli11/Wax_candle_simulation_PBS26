"""Real-time statistics shown in the viewer overlay. Pure NumPy, unit tested."""
from .particle_system import LIQUID, SOLID


def scene_stats(ps, heat_power_w=0.0, heat_on=False, h_ambient=None):
    """Summary numbers for the interface: temperatures, phase counts, mass and controls."""
    if ps.n == 0:
        return {"time_s": ps.time, "particles": 0}
    return {
        "time_s": float(ps.time),
        "particles": int(ps.n),
        "avg_temp_c": float(ps.temperature.mean()),
        "max_temp_c": float(ps.temperature.max()),
        "solid": int((ps.phase == SOLID).sum()),
        "liquid": int((ps.phase == LIQUID).sum()),
        "total_mass_kg": float(ps.total_mass()),
        "heat_power_w": float(heat_power_w if heat_on else 0.0),
        "h_ambient_w_m2k": None if h_ambient is None else float(h_ambient),
    }


def format_stats(s, fps=None, sim_speed=None):
    if s.get("particles", 0) == 0:
        return "no particles"
    lines = [
        f"t = {s['time_s']:7.2f} s    FPS {fps:4.0f}" if fps is not None else f"t = {s['time_s']:7.2f} s",
        f"avg T {s['avg_temp_c']:6.1f} C    max T {s['max_temp_c']:6.1f} C",
        f"solid {s['solid']:4d}    liquid {s['liquid']:4d}    mass {s['total_mass_kg'] * 1000:7.1f} g",
    ]
    ctrl = f"heat {s['heat_power_w']:6.0f} W"
    if s.get("h_ambient_w_m2k") is not None:
        ctrl += f"    cooling h {s['h_ambient_w_m2k']:5.1f} W/m2K"
    if sim_speed is not None:
        ctrl += f"    speed x{sim_speed}"
    lines.append(ctrl)
    return "\n".join(lines)
