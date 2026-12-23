"""
Headless snapshot with matplotlib. Used to check the scene visually without a GL window
and to produce PNG images for the report. Less smooth than the GL viewer, but works anywhere.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .camera import OrbitCamera  # noqa: E402
from .materials import particle_colors  # noqa: E402
from .scene_geometry import sphere_mesh  # noqa: E402
from .surface_reconstruction import reconstruct_surface  # noqa: E402
from simulation.particle_system import LIQUID  # noqa: E402
from .materials import LIQUID_COLOR, SOLID_COLOR  # noqa: E402

SOLID_RGB = tuple(SOLID_COLOR)
LIQUID_RGB = tuple(LIQUID_COLOR)


def save_snapshot(ps, out_path, domain_lo, domain_hi, obstacles=(), mode="phase",
                  camera=None, title=None, size_px=(900, 800), style="points", dx=None):
    camera = camera or OrbitCamera()
    cols = particle_colors(ps, mode)
    fig = plt.figure(figsize=(size_px[0] / 100, size_px[1] / 100), dpi=100)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")
    # matplotlib uses z as up; our world uses y as up. Plot (x, z, y) so the picture is upright.
    if style == "surface":
        if dx is None:
            raise ValueError("style='surface' needs the particle spacing dx")
        # Solid and liquid wax are reconstructed separately, so each gets its own colour.
        for mask, colour in [(ps.phase != LIQUID, SOLID_RGB), (ps.phase == LIQUID, LIQUID_RGB)]:
            if not mask.any():
                continue
            mesh = reconstruct_surface(ps.pos[mask], dx)
            if mesh is None:
                continue
            v, f = mesh["verts"], mesh["faces"]
            ax.plot_trisurf(v[:, 0], v[:, 2], v[:, 1], triangles=f, color=colour,
                            alpha=1.0, linewidth=0, shade=True)
    else:
        ax.scatter(ps.pos[:, 0], ps.pos[:, 2], ps.pos[:, 1], c=cols, s=60, depthshade=True,
                   edgecolors="none")
    for obs in obstacles:
        v, _, tris = sphere_mesh(obs.center, obs.radius, stacks=16, slices=24)
        ax.plot_trisurf(v[:, 0], v[:, 2], v[:, 1], triangles=tris, color=(0.85, 0.82, 0.75),
                        alpha=0.95, linewidth=0, shade=True)
    lo = np.asarray(domain_lo, dtype=float)
    hi = np.asarray(domain_hi, dtype=float)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[2], hi[2])
    ax.set_zlim(lo[1], hi[1])
    ax.set_box_aspect((hi[0] - lo[0], hi[2] - lo[2], hi[1] - lo[1]))
    ax.view_init(elev=np.degrees(camera.pitch), azim=np.degrees(camera.yaw) - 90.0)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_zlabel("y (m)")
    if title:
        ax.set_title(title)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return out_path
