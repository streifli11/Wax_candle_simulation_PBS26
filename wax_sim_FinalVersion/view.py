"""Open the interactive 3D viewer:  python view.py   (requires moderngl and pyglet)."""
import argparse
import os
import sys

# The compute backend is fixed when the simulation package is first imported, so --backend is read here.
for _k, _a in enumerate(sys.argv):
    if _a == "--backend" and _k + 1 < len(sys.argv):
        os.environ["WAX_BACKEND"] = sys.argv[_k + 1]
    elif _a.startswith("--backend="):
        os.environ["WAX_BACKEND"] = _a.split("=", 1)[1]

from rendering.viewer import run_viewer  # noqa: E402
from simulation import backend  # noqa: E402
from simulation.config_loader import load_material_config, load_simulation_config  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive wax SPH viewer")
    parser.add_argument("--sim-frames-per-render", type=int, default=1,
                        help="simulation frames advanced per redraw (higher = faster sim, choppier view)")
    parser.add_argument("--scene", choices=["falling", "candle"], default="falling",
                        help="falling: liquid block with sphere; candle: heated solid wax (milestone 3)")
    parser.add_argument("--backend", choices=["auto", "numpy", "cupy", "taichi", "taichi-gpu"], default="auto",
                        help="compute backend: auto (GPU via CuPy if available), numpy (CPU), cupy (GPU), taichi (compiled CPU) or taichi-gpu (compiled, NVIDIA GPU)")
    parser.add_argument("--record", metavar="OUT.mp4", default=None,
                        help="render to an MP4 video instead of just showing the window "
                             "(needs ffmpeg: pip install imageio-ffmpeg)")
    parser.add_argument("--video-seconds", type=float, default=20.0,
                        help="length of the video in seconds (60 frames per second); with --record")
    parser.add_argument("--size", default="1280x720", help="video/window size WIDTHxHEIGHT, e.g. 1920x1080")
    parser.add_argument("--hud", action="store_true", help="keep the text overlay in the video")
    args = parser.parse_args()
    print(f"Backend: {backend.describe()}")
    size = tuple(int(v) for v in args.size.lower().split("x"))
    record = None
    if args.record:
        record = {"path": args.record, "video_seconds": args.video_seconds, "hud": args.hud}
        print(f"Recording {args.video_seconds:g} s of video to {args.record}; each video frame advances "
              f"{args.sim_frames_per_render} simulation frame(s), so {args.video_seconds * args.sim_frames_per_render:g} "
              f"simulated seconds in total.")
    run_viewer(load_simulation_config(), load_material_config(), args.sim_frames_per_render, args.scene,
               record=record, size=size)
