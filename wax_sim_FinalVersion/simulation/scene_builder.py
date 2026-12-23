"""Builds the demo scene (particles, solver, boundary, obstacles) from configuration.

Shared by the headless entry point (main.py) and the viewer, so both run identical physics.
"""
from .dye import lattice_weight_sum
from .collision import BoxBoundary, DishObstacle, SphereObstacle
from .particle_system import SOLID, ParticleSystem
from .sph_solver import SPHSolver, block_particle_mass


def build_scene(sim_cfg, mat_cfg):
    dx = sim_cfg["particle_spacing_m"]
    h = sim_cfg["smoothing_length_factor"] * dx
    rho0 = mat_cfg["wax"]["liquid_density_kg_m3"]
    particle_mass = block_particle_mass(rho0, dx)

    ps = ParticleSystem()
    ps.add_block(sim_cfg["demo_block_origin_m"], sim_cfg["demo_block_counts"], dx, particle_mass)

    solver = SPHSolver(
        h=h,
        rest_density=rho0,
        sound_speed=sim_cfg["sound_speed_m_s"],
        gravity=sim_cfg["gravity_m_s2"],
        cfl=sim_cfg["cfl"],
        max_dt=sim_cfg["max_dt_s"],
        artificial_viscosity_alpha=sim_cfg["artificial_viscosity_alpha"],
        dynamic_viscosity=sim_cfg["dynamic_viscosity_pa_s"],
        surface_tension=sim_cfg["surface_tension_n_m"],
        cohesion_factor=sim_cfg["cohesion_factor"],
    )
    boundary = BoxBoundary(
        lo=sim_cfg["domain_min_m"],
        hi=sim_cfg["domain_max_m"],
        radius=0.5 * dx,
        restitution=sim_cfg["wall_restitution"],
        friction=sim_cfg["wall_friction"],
    )
    obstacles = []
    obs = sim_cfg["obstacle_sphere"]
    if obs["enabled"]:
        obstacles.append(SphereObstacle(
            center=obs["center_m"], radius=obs["radius_m"], particle_radius=0.5 * dx,
            restitution=obs["restitution"], friction=obs["friction"]))
    return ps, solver, boundary, obstacles


def build_candle_scene(sim_cfg, mat_cfg):
    """
    Milestone 3 scene: a solid wax cylinder standing on the floor, heated by a Gaussian source
    near its top. Returns a dict with ps, solver, boundary, obstacles, thermal, bonds.
    """
    from .bonds import BondSet
    from .material import WaxMaterial
    from .thermal_solver import Environment, HeatSource, ThermalSolver

    c = sim_cfg["candle"]
    dx = sim_cfg["particle_spacing_m"]
    h = sim_cfg["smoothing_length_factor"] * dx
    material = WaxMaterial(
        mat_cfg["wax"],
        conductivity_scale=c["conductivity_scale"],
        mu_solid=c["solid_viscosity_pa_s"],
        mu_liquid_at_melt=c["liquid_viscosity_at_melt_pa_s"],
        mu_temp_coeff=c["viscosity_temp_coeff_per_k"],
    )
    # One or more candles standing side by side. "centres_xz_m" lists every candle; if it is absent the
    # scene is the original single candle at "centre_xz_m". Each candle gets its own heat source, shifted
    # horizontally by the candle's offset from the reference centre "centre_xz_m".
    centres = c.get("centres_xz_m") or [c["centre_xz_m"]]
    ref_x, ref_z = c["centre_xz_m"]
    ps = ParticleSystem()
    colours = c.get("colours_rgb")          # optional: one dye colour per candle
    heights = c.get("heights_m") or [c["height_m"]] * len(centres)     # optional: one height per candle
    layers = [int(round(hk / dx)) for hk in heights]                   # particle layers per candle
    ref_layers = int(round(c["height_m"] / dx))
    for k, centre in enumerate(centres):
        ps.add_cylinder(centre, c["radius_m"], c["base_y_m"], heights[k % len(heights)], dx,
                        block_particle_mass(material.rho_s, dx),
                        temperature=c["initial_temperature_c"], phase=SOLID,
                        dye=None if not colours else colours[k % len(colours)])
    ps.dye_mix_rate = float(c.get("dye_mixing_rate_per_s", 0.0))
    ps.dye_norm = lattice_weight_sum(dx, h)

    src = c["heat_source"]
    sources = []
    seed = src.get("wander_seed")
    for k, centre in enumerate(centres):
        sx, sy, sz = src["center_m"]
        # the heat source sits at the same depth below the top of its own (possibly taller) candle
        sy_k = sy + (layers[k % len(layers)] - ref_layers) * dx
        sources.append(HeatSource(center=(sx + centre[0] - ref_x, sy_k, sz + centre[1] - ref_z),
                                  sigma=src["sigma_m"], power_w=src["power_w"],
                                  off_after=src.get("off_after_s"),
                                  wander_amplitude=src.get("wander_amplitude_m", 0.0),
                                  wander_period=src.get("wander_period_s", 4.0),
                                  wander_seed=None if seed is None else int(seed) + k))
    env = c["environment"]
    environment = Environment(dx=dx, ambient_c=env["ambient_c"], h_ambient=env["h_ambient_w_m2k"],
                              floor_c=env["floor_c"], h_floor=env["h_floor_w_m2k"],
                              floor_y=c.get("plate", {}).get("floor_thickness_m", sim_cfg["domain_min_m"][1]),
                              exposed_threshold=env["exposed_neighbour_threshold"])
    thermal = ThermalSolver(material, h, sources, environment=environment)
    thermal.initialise(ps, c["initial_temperature_c"])
    bonds = BondSet.from_positions(ps, c["bond_radius_factor"] * dx,
                                   c["bond_stiffness_n_m"], c["bond_damping_n_s_m"])
    # Rest density of the solid lattice (fixed particle mass). Melting expansion is not modelled.
    solver = SPHSolver(h, material.rho_s, sim_cfg["sound_speed_m_s"], sim_cfg["gravity_m_s2"],
                       cfl=sim_cfg["cfl"], max_dt=sim_cfg["max_dt_s"],
                       artificial_viscosity_alpha=sim_cfg["artificial_viscosity_alpha"],
                       dynamic_viscosity=0.0, surface_tension=sim_cfg["surface_tension_n_m"],
                       cohesion_factor=sim_cfg["cohesion_factor"])
    boundary = BoxBoundary(lo=sim_cfg["domain_min_m"], hi=sim_cfg["domain_max_m"],
                           radius=0.5 * dx, restitution=sim_cfg["wall_restitution"],
                           friction=sim_cfg["wall_friction"])
    obstacles = []
    plate = c.get("plate")
    if plate and plate.get("enabled", True):
        r_in = plate["inner_radius_m"]
        obstacles.append(DishObstacle(
            centre_xz=plate["centre_xz_m"], r_in=r_in, r_out=r_in + plate["rim_width_m"],
            y_floor=plate["floor_thickness_m"], y_rim=plate["floor_thickness_m"] + plate["rim_height_m"],
            particle_radius=0.5 * dx, restitution=plate["restitution"], friction=plate["friction"]))
    obs = c.get("obstacle_sphere", {"enabled": False})
    if obs["enabled"]:
        obstacles.append(SphereObstacle(
            center=obs["center_m"], radius=obs["radius_m"], particle_radius=0.5 * dx,
            restitution=obs["restitution"], friction=obs["friction"]))
    return {"ps": ps, "solver": solver, "boundary": boundary, "obstacles": obstacles,
            "thermal": thermal, "bonds": bonds, "material": material}
