"""
Headless entry point: runs the falling-block or candle scene, prints diagnostics, and optionally
exports the state (.npz) or a matplotlib snapshot (.png).

Usage (from the project root):
    python main.py                       # 3 s demo, prints diagnostics
    python main.py --seconds 5 --export outputs/state.npz
    python main.py --seconds 2 --snapshot outputs/frame.png
    python main.py --scene candle --seconds 10 --snapshot outputs/candle.png
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

# The compute backend (NumPy on the CPU, CuPy on a GPU) is fixed when the simulation package is first
# imported, so --backend is read here, before that import.
for _k, _a in enumerate(sys.argv):
    if _a == "--backend" and _k + 1 < len(sys.argv):
        os.environ["WAX_BACKEND"] = sys.argv[_k + 1]
    elif _a.startswith("--backend="):
        os.environ["WAX_BACKEND"] = _a.split("=", 1)[1]

from simulation import (
    StepStats,
    format_summary,
    summarize,
    step_frame,
)
from simulation import backend
from simulation.config_loader import load_json, load_material_config
from simulation.droplets import pool_mass, summarise_bodies
from simulation.scene_builder import build_candle_scene, build_scene


def candle_report(ps, material, link_radius, dx):
    ps = ps.to_host()       # diagnostics run on the CPU
    liquid = ps.liquid_fraction >= 0.5
    mushy = (ps.liquid_fraction > 0.0) & (ps.liquid_fraction < 1.0)
    drops = summarise_bodies(ps, link_radius)
    pool = pool_mass(ps, 0.0, dx)
    return (f"t={ps.time:6.2f}s  Tmax={ps.temperature.max():6.2f}C  "
            f"liquid={int(liquid.sum())}  mushy={int(mushy.sum())}  solid={int((~liquid).sum())}  "
            f"pool on floor={pool * 1000:.2f} g  "
            f"detached drops={drops['detached']} (largest {drops['largest_detached_kg'] * 1000:.2f} g)")


def run_candle(args, sim_cfg, sc):
    ps = sc["ps"]
    frame_dt = sim_cfg["frame_dt_s"]
    n_frames = int(round(args.seconds / frame_dt))
    print_every_frames = max(1, int(round(args.print_every / frame_dt)))
    stats = StepStats()
    print(f"Candle scene: {len(sc['thermal'].sources)} candle(s), {ps.n} particles, {len(sc['bonds'])} bonds, "
          f"heat source {sim_cfg['candle']['heat_source']['power_w']} W, "
          f"conductivity scale {sim_cfg['candle']['conductivity_scale']}")
    t0 = time.time()
    for frame in range(1, n_frames + 1):
        step_frame(ps, sc["solver"], sc["boundary"], frame_dt, sim_cfg["max_speed_m_s"], stats,
                   sc["obstacles"], sc["thermal"], sc["bonds"])
        if frame % print_every_frames == 0 or frame == n_frames:
            print(candle_report(ps, sc["material"], 1.5 * sim_cfg["particle_spacing_m"],
                                sim_cfg["particle_spacing_m"]))
    print(f"Finished in {time.time() - t0:.1f} s wall time ({stats.substeps} substeps, "
          f"{stats.velocity_clamps} velocity clamps).")
    if args.snapshot:
        from rendering.snapshot import save_snapshot
        out = save_snapshot(ps.to_host(), args.snapshot, sim_cfg["domain_min_m"], sim_cfg["domain_max_m"],
                            obstacles=[], title=f"candle t = {ps.time:.2f} s", mode="dye",
                            style="surface" if args.surface else "points", dx=sim_cfg["particle_spacing_m"])
        print(f"Saved snapshot to {out}")
    if args.export:
        out = Path(args.export)
        out.parent.mkdir(parents=True, exist_ok=True)
        host = ps.to_host()
        np.savez(out, pos=host.pos, phase=host.phase, temperature=host.temperature, dye=host.dye,
                 liquid_fraction=host.liquid_fraction, mass=host.mass, time=host.time)
        print(f"Exported state to {out}")


def main():
    parser = argparse.ArgumentParser(description="Headless SPH wax simulation")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--print-every", type=float, default=0.5, help="console interval in s")
    parser.add_argument("--export", type=str, default=None, help="optional .npz output path")
    parser.add_argument("--snapshot", type=str, default=None, help="optional PNG path for a matplotlib snapshot")
    parser.add_argument("--surface", action="store_true", help="snapshot shows the reconstructed liquid surface")
    parser.add_argument("--scene", choices=["falling", "candle"], default="falling",
                        help="falling: liquid block (milestones 1-2); candle: heated solid wax (milestone 3)")
    parser.add_argument("--power", type=float, default=None, help="candle heat source power in W (overrides config)")
    parser.add_argument("--backend", choices=["auto", "numpy", "cupy", "taichi", "taichi-gpu"], default="auto",
                        help="compute backend: auto (GPU via CuPy if available), numpy (CPU), cupy (GPU), taichi (compiled CPU) or taichi-gpu (compiled, NVIDIA GPU)")
    parser.add_argument("--config", type=str, default="simulation.json",
                        help="simulation config file in config/, e.g. simulation_offline.json for the 1 mm physics run")
    parser.add_argument("--heat-off-after", type=float, default=None,
                        help="switch the candle heat source off after this many simulated seconds (cooling phase)")
    args = parser.parse_args()
    print(f"Backend: {backend.describe()}")

    sim_cfg = load_json(args.config)
    mat_cfg = load_material_config()
    if args.scene == "candle":
        if args.power is not None:
            sim_cfg["candle"]["heat_source"]["power_w"] = args.power
        if args.heat_off_after is not None:
            sim_cfg["candle"]["heat_source"]["off_after_s"] = args.heat_off_after
        sc = build_candle_scene(sim_cfg, mat_cfg)
        return run_candle(args, sim_cfg, sc)
    ps, solver, boundary, obstacles = build_scene(sim_cfg, mat_cfg)

    frame_dt = sim_cfg["frame_dt_s"]
    n_frames = int(round(args.seconds / frame_dt))
    print_every_frames = max(1, int(round(args.print_every / frame_dt)))
    stats = StepStats()

    print(f"Scene: {ps.n} particles, h={solver.h:.4f} m, rho0={solver.rho0} kg/m^3, "
          f"c={solver.c} m/s, domain {sim_cfg['domain_min_m']}..{sim_cfg['domain_max_m']}")
    t0 = time.time()
    print(format_summary(summarize(ps.to_host(), boundary)))
    for frame in range(1, n_frames + 1):
        step_frame(ps, solver, boundary, frame_dt, sim_cfg["max_speed_m_s"], stats, obstacles)
        if frame % print_every_frames == 0 or frame == n_frames:
            print(format_summary(summarize(ps.to_host(), boundary)))

    wall = time.time() - t0
    print(f"Finished {n_frames} frames in {wall:.1f} s wall time "
          f"({stats.substeps} substeps, {stats.velocity_clamps} velocity clamps).")

    if args.snapshot:
        from rendering.snapshot import save_snapshot
        out = save_snapshot(ps.to_host(), args.snapshot, sim_cfg["domain_min_m"], sim_cfg["domain_max_m"],
                            obstacles=obstacles, title=f"t = {ps.time:.2f} s",
                            style="surface" if args.surface else "points", dx=sim_cfg["particle_spacing_m"])
        print(f"Saved snapshot to {out}")
    
    #export for Blender
    if args.export:
        out = Path(args.export)
        out.parent.mkdir(parents=True, exist_ok=True)
        host = ps.to_host()
        np.savez(out, pos=host.pos, vel=host.vel, mass=host.mass,
                 density=host.density, pressure=host.pressure, time=host.time)
        print(f"Exported state to {out}")


if __name__ == "__main__":
    main()
