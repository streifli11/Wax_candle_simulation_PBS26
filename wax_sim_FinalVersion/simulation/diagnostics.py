"""Summary statistics of the particle state for console output and tests."""
import numpy as np


def summarize(ps, boundary=None):
    stats = {
        "time_s": ps.time,
        "particles": ps.n,
        "total_mass_kg": ps.total_mass(),
        "kinetic_energy_J": ps.kinetic_energy(),
        "center_of_mass_m": ps.center_of_mass().tolist(),
        "max_height_m": float(ps.pos[:, 1].max()) if ps.n else 0.0,
    }
    if ps.n:
        speed = np.sqrt(np.einsum("ij,ij->i", ps.vel, ps.vel))
        stats["max_speed_m_s"] = float(speed.max())
        stats["mean_density_kg_m3"] = float(ps.density.mean())
        stats["min_density_kg_m3"] = float(ps.density.min())
        stats["max_density_kg_m3"] = float(ps.density.max())
    if boundary is not None:
        stats["inside_domain"] = boundary.inside(ps)
    return stats


def format_summary(stats):
    lines = [
        f"t={stats['time_s']:.3f}s  N={stats['particles']}  "
        f"M={stats['total_mass_kg']:.6f}kg  KE={stats['kinetic_energy_J']:.4e}J",
    ]
    if "max_speed_m_s" in stats:
        lines.append(
            f"  vmax={stats['max_speed_m_s']:.3f}m/s  "
            f"rho[min,mean,max]=[{stats['min_density_kg_m3']:.1f}, "
            f"{stats['mean_density_kg_m3']:.1f}, {stats['max_density_kg_m3']:.1f}]  "
            f"COM_y={stats['center_of_mass_m'][1]:.4f}m"
        )
    return "\n".join(lines)
