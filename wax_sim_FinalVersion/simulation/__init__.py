"""Physics package: SPH particle simulation (no rendering dependencies)."""
from .particle_system import ParticleSystem, SOLID, LIQUID
from .sph_solver import SPHSolver
from .collision import BoxBoundary, DishObstacle, SphereObstacle
from .integrator import advance, step_frame, StepStats
from .diagnostics import summarize, format_summary
