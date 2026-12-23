"""
Interactive OpenGL viewer (moderngl + pyglet).

STATUS: the particle view was confirmed working on Windows. The surface view (S key) uses the
same mesh shader as the sphere, and it has been checked only by syntax and by the tested
surface-reconstruction module. Please report any GL error from it.

Controls
  Left-drag  orbit camera         Scroll  zoom
  Space      pause / resume       R       reset simulation
  C          toggle colour mode   (phase <-> temperature; temperature active from milestone 3)
  S          toggle render mode   (particles <-> surface; solid and liquid wax shown in different colours)
  H          toggle heat source   (candle scene only)
  Esc        quit

Look (candle scene)
  Dark background, warm light from the flame, translucent-looking wax (wrap lighting and a
  back-lit glow), a procedural additive flame, and Taubin-smoothed wax surfaces.
"""
import numpy as np
import moderngl
import time

import pyglet
from pyglet.window import key

from rendering.camera import OrbitCamera
from rendering.materials import particle_colors
from rendering.scene_geometry import dish_mesh, sphere_mesh
from rendering.surface_reconstruction import reconstruct_surface
from simulation import backend
from simulation.particle_system import LIQUID, SOLID
from simulation.integrator import StepStats, step_frame
from simulation.stats import format_stats, scene_stats
from simulation.collision import DishObstacle
from simulation.scene_builder import build_candle_scene, build_scene

# --- look parameters (tune these by eye) -------------------------------------------------------
BG_COLOR = (0.05, 0.045, 0.045, 1.0)   # dark room, lit by the candles
TABLE_HALF_SIZE_M = 1.6            # the wooden table top extends this far from the scene centre
SPHERE_COLOR = (0.85, 0.80, 0.70)
PLATE_COLOR = (0.93, 0.93, 0.89)    # glazed porcelain
SURFACE_SMOOTH_ITERS = 6          # Taubin passes on the wax surface (0 = raw marching cubes)
FLAME_PARTICLES = 320
FLAME_HEIGHT_M = 0.03             # visual flame height in metres
FLAME_WIDTH_M = 0.008             # visual flame radius at its base
FLAME_CORE_RADIUS_M = 0.0035      # world-space sprite radius of the bright core
FLAME_GLOW_RADIUS_M = 0.02        # world-space sprite radius of the soft halo
FLAME_RGB = (1.0, 0.60, 0.25)     # colour of the light the flame casts on the wax
PARTICLE_RADIUS_FACTOR = 0.85    # drawn particle radius as a fraction of dx (was 0.65)
SHADOW_DIR = (0.25, -1.0, 0.35)  # direction the key light travels; shadows fall along it
SHADOW_ALPHA = 0.5

POINT_VERT = """
#version 330
uniform mat4 view;
uniform mat4 proj;
uniform float point_scale;   // pixels per metre at unit depth
uniform float radius;        // particle radius in metres
in vec3 in_pos;
in vec3 in_color;
out vec3 v_color;
void main() {
    vec4 vp = view * vec4(in_pos, 1.0);
    gl_Position = proj * vp;
    gl_PointSize = point_scale * radius / max(-vp.z, 1e-4);
    v_color = in_color;
}
"""

POINT_FRAG = """
#version 330
in vec3 v_color;
out vec4 f_color;
void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;
    vec3 n = normalize(vec3(c.x, -c.y, sqrt(1.0 - r2)));
    vec3 light = normalize(vec3(0.4, 0.8, 0.6));
    float diff = max(dot(n, light), 0.0);
    float spec = pow(max(dot(n, normalize(light + vec3(0.0, 0.0, 1.0))), 0.0), 60.0);
    f_color = vec4(v_color * (0.25 + 0.75 * diff) + 0.35 * spec, 1.0);
}
"""

# Mesh shader, used for the sphere and the wax surfaces. Lighting is computed in view space.
MESH_VERT = """
#version 330
uniform mat4 view;
uniform mat4 proj;
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_color;
out vec3 v_pos;
out vec3 v_normal;
out vec3 v_color;
void main() {
    vec4 vp = view * vec4(in_pos, 1.0);
    v_color = in_color;
    v_pos = vp.xyz;
    v_normal = mat3(view) * in_normal;
    gl_Position = proj * vp;
}
"""

MESH_FRAG = """
#version 330
in vec3 v_pos;
in vec3 v_normal;
in vec3 v_color;
uniform vec3 base_color;
uniform float use_vertex_color;   // 1: colour comes from the mesh (dyed wax)
uniform vec3 flame_pos;        // flame position, view space
uniform float flame_strength;  // 0 when the flame is off
uniform vec3 flame_color;
uniform float opacity;     // < 1 for the translucent liquid wax
out vec4 f_color;
void main() {
    vec3 bc = mix(base_color, v_color, use_vertex_color);
    if (!(dot(bc, bc) > 1e-4)) bc = base_color;      // never render a surface pure black (or NaN)
    vec3 n = normalize(v_normal);
    vec3 v = normalize(-v_pos);

    // Soft cool key light from upper front left. Wrap lighting keeps the terminator from going black.
    vec3 key_dir = normalize(vec3(0.4, 0.8, 0.6));
    float wrap = 0.4;
    float key_diff = clamp((dot(n, key_dir) + wrap) / (1.0 + wrap), 0.0, 1.0);
    vec3 col = bc * (0.16 + 0.42 * key_diff);   // ambient fill keeps the shadow side readable

    // Warm flame light with inverse-square falloff.
    vec3 to_f = flame_pos - v_pos;
    float d2 = max(dot(to_f, to_f), 1e-8);
    vec3 lf = to_f * inversesqrt(d2);
    float att = flame_strength / (1.0 + 1000.0 * d2);
    float flame_diff = clamp((dot(n, lf) + 0.5) / 1.5, 0.0, 1.0);
    col += bc * flame_color * flame_diff * att;

    // Translucency: flame light glows through the wax from behind and wraps around thin parts.
    float back = max(dot(-n, lf), 0.0);
    col += bc * flame_color * pow(back, 1.5) * att * 1.6;
    col += bc * flame_color * att * 0.25 * (1.0 - flame_diff);

    // Highlights: broad white sheen from the key light, tinted glints from the flame.
    vec3 h_key = normalize(key_dir + v);
    float spec_key = pow(max(dot(n, h_key), 0.0), 220.0) * 0.8;
    vec3 h_f = normalize(lf + v);
    float spec_f = pow(max(dot(n, h_f), 0.0), 150.0) * att * 1.2;
    col += vec3(spec_key) + flame_color * spec_f;

    // Faint fresnel sheen at grazing angles.
    float fres = pow(1.0 - max(dot(n, v), 0.0), 3.0);
    vec3 refl = reflect(-v, n);
    col += fres * (0.35 + 0.25 * max(refl.y, 0.0)) * bc;

    if (any(isnan(col))) col = bc * 0.5;
    f_color = vec4(col, opacity);
}
"""

FLAME_VERT = """
#version 330
uniform mat4 view;
uniform mat4 proj;
uniform float point_scale;
uniform float radius;
uniform float gain;
in vec3 in_pos;
in vec4 in_color;   // rgb, alpha
out vec4 v_color;
void main() {
    vec4 vp = view * vec4(in_pos, 1.0);
    gl_Position = proj * vp;
    gl_PointSize = point_scale * radius / max(-vp.z, 1e-4);
    v_color = vec4(in_color.rgb * gain, in_color.a);
}
"""

# Soft additive sprites. Output is premultiplied, so the blend is ONE, ONE.
# Pixels that would add (almost) no light are discarded, so a sprite can never show up as a dark disc,
# even if blending were switched off.
FLAME_FRAG = """
#version 330
in vec4 v_color;
out vec4 f_color;
void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float d = dot(c, c);
    if (d > 1.0) discard;
    float soft = pow(1.0 - d, 2.0);
    vec3 rgb = v_color.rgb * v_color.a * soft;
    if (max(rgb.r, max(rgb.g, rgb.b)) < 0.01) discard;
    f_color = vec4(rgb, 1.0);
}
"""

WOOD_VERT = """
#version 330
uniform mat4 view;
uniform mat4 proj;
in vec3 in_pos;
out vec3 w_pos;      // world position, used for the wood pattern
out vec3 v_pos;      // view-space position, used for lighting
void main() {
    w_pos = in_pos;
    vec4 vp = view * vec4(in_pos, 1.0);
    v_pos = vp.xyz;
    gl_Position = proj * vp;
}
"""

WOOD_FRAG = """
#version 330
in vec3 w_pos;
in vec3 v_pos;
uniform vec3 flame_pos;        // flame position, view space
uniform float flame_strength;  // 0 when the flame is off
uniform vec3 flame_color;
out vec4 f_color;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float fbm(vec2 p) {
    float a = 0.5, s = 0.0;
    for (int k = 0; k < 4; k++) { s += a * noise(p); p *= 2.03; a *= 0.5; }
    return s;
}

void main() {
    // Planks run along x, 0.12 m wide; each plank has its own tone and grain offset.
    float plank_w = 0.12;
    float row = floor(w_pos.z / plank_w);
    float across = fract(w_pos.z / plank_w);
    float seed = hash(vec2(row, 3.0));
    float shift = hash(vec2(row, 7.0)) * 5.0;
    float x = w_pos.x + shift;

    // Grain: long stretched rings with some waviness and fine fibres.
    float warp = fbm(vec2(x * 6.0, w_pos.z * 40.0 + seed * 10.0));
    float rings = sin((w_pos.z + 0.35 * warp * plank_w) * 260.0 + fbm(vec2(x * 3.0, row)) * 9.0);
    float fibres = fbm(vec2(x * 90.0, w_pos.z * 6.0));
    float grain = 0.5 + 0.5 * rings;

    vec3 dark = vec3(0.24, 0.12, 0.05);
    vec3 light = vec3(0.52, 0.30, 0.14);
    vec3 tone = mix(vec3(0.85, 0.80, 0.75), vec3(1.15, 1.05, 0.95), seed);
    vec3 bc = mix(dark, light, 0.35 + 0.4 * grain * (0.6 + 0.4 * fibres)) * tone;

    // Dark seams between planks and short end joints.
    float seam = smoothstep(0.0, 0.015, across) * smoothstep(0.0, 0.015, 1.0 - across);
    float joint = fract((x + seed * 3.0) / 0.9);
    seam *= smoothstep(0.0, 0.004, joint) * smoothstep(0.0, 0.004, 1.0 - joint);
    bc *= mix(0.25, 1.0, seam);

    // Lighting: soft ambient plus the warm flame light with the same falloff as the wax.
    vec3 n = vec3(0.0, 1.0, 0.0);   // the table is horizontal; world and view normals differ, so use the view-space up below
    vec3 to_f = flame_pos - v_pos;
    float d2 = max(dot(to_f, to_f), 1e-8);
    float att = flame_strength / (1.0 + 120.0 * d2);
    vec3 dx = dFdx(v_pos), dy = dFdy(v_pos);
    vec3 nv = normalize(cross(dx, dy));
    if (nv.y < 0.0) nv = -nv;       // face the viewer's side
    vec3 lf = to_f * inversesqrt(d2);
    float diff = clamp(dot(nv, lf), 0.0, 1.0);
    vec3 v = normalize(-v_pos);
    float spec = pow(max(dot(nv, normalize(lf + v)), 0.0), 40.0) * (0.3 + 0.7 * grain) * 0.35;

    vec3 col = bc * (0.22 + 0.18 * max(nv.y, 0.0));
    col += bc * flame_color * diff * att * 2.2;
    col += flame_color * spec * att * 2.0;

    // Slight vignette so the table fades into the dark room far from the scene.
    float r = length(w_pos.xz - vec2(0.15, 0.15));
    col *= 1.0 - smoothstep(0.5, 1.6, r) * 0.85;

    if (any(isnan(col))) col = bc * 0.3;
    f_color = vec4(col, 1.0);
}
"""

SHADOW_VERT = """
#version 330
uniform mat4 view;
uniform mat4 proj;
uniform mat4 to_floor;     // flattens geometry onto the floor along the light direction
uniform float point_size;
in vec3 in_pos;
void main() {
    gl_Position = proj * view * to_floor * vec4(in_pos, 1.0);
    gl_PointSize = point_size;
}
"""

SHADOW_FRAG = """
#version 330
uniform vec4 shadow_color;
out vec4 f_color;
void main() { f_color = shadow_color; }
"""

def shadow_projection_matrix(floor_y, direction=SHADOW_DIR):
    """4x4 matrix (row-major) that moves points along `direction` until they lie on y = floor_y."""
    dx, dy, dz = direction
    kx, kz = dx / -dy, dz / -dy
    return np.array([[1.0, kx, 0.0, -kx * floor_y],
                     [0.0, 0.0, 0.0, floor_y],
                     [0.0, kz, 1.0, -kz * floor_y],
                     [0.0, 0.0, 0.0, 1.0]])


class WaxViewer(pyglet.window.Window):
    def __init__(self, sim_cfg, mat_cfg, sim_frames_per_render=1, scene="falling",
                 record=None, size=(1280, 800)):
        """`record`: None, or a dict(path=..., video_seconds=..., hud=False) to write an MP4 (see start_recording)."""
        config = pyglet.gl.Config(double_buffer=True, depth_size=24,
                                  major_version=3, minor_version=3, forward_compatible=True)
        super().__init__(width=int(size[0]), height=int(size[1]), caption="Wax SPH simulation",
                         resizable=record is None, config=config)
        self._record_cfg = record
        self._ffmpeg = None
        self._rec_fbo = None
        self._rec_frames = 0
        self._capturing = False
        self.sim_cfg = sim_cfg
        self.mat_cfg = mat_cfg
        self.dx = sim_cfg["particle_spacing_m"]
        self.frame_dt = sim_cfg["frame_dt_s"]
        self.sim_frames_per_render = int(sim_frames_per_render)
        self.scene = scene
        self.thermal = None
        self.bonds = None
        self.color_mode = "dye" if scene == "candle" else "phase"
        self.render_mode = "points"     # "points" or "surface"
        self._surface_dirty = True
        self._surface_meshes = []
        self._surface_buffers = []
        self.paused = False
        self.camera = OrbitCamera()
        self._fps = 0.0
        self._fps_frames = 0
        self._fps_t0 = time.perf_counter()
        self._t0 = time.perf_counter()
        self._flame_bases = []
        self._flame_seed = np.random.default_rng(7).random((FLAME_PARTICLES, 4))

        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE | moderngl.BLEND)
        self.prog_points = self.ctx.program(vertex_shader=POINT_VERT, fragment_shader=POINT_FRAG)
        self.prog_mesh = self.ctx.program(vertex_shader=MESH_VERT, fragment_shader=MESH_FRAG)
        self.prog_flame = self.ctx.program(vertex_shader=FLAME_VERT, fragment_shader=FLAME_FRAG)

        self.prog_shadow = self.ctx.program(vertex_shader=SHADOW_VERT, fragment_shader=SHADOW_FRAG)
        self._shadow_vaos = []
        self._shadow_matrix = shadow_projection_matrix(sim_cfg["domain_min_m"][1])
        self.prog_wood = self.ctx.program(vertex_shader=WOOD_VERT, fragment_shader=WOOD_FRAG)
        self.vao_floor = self._make_floor(sim_cfg)

        self.vbo_flame_pos = self.ctx.buffer(reserve=FLAME_PARTICLES * 3 * 4)
        self.vbo_flame_col = self.ctx.buffer(reserve=FLAME_PARTICLES * 4 * 4)
        self.vao_flame = self.ctx.vertex_array(
            self.prog_flame, [(self.vbo_flame_pos, "3f", "in_pos"),
                              (self.vbo_flame_col, "4f", "in_color")])

        self.hud = pyglet.text.Label("", x=10, y=self.height - 20, anchor_y="top",
                                     font_size=10, color=(210, 210, 210, 255), multiline=True,
                                     width=760)
        self.reset()
        if record is None:
            pyglet.clock.schedule_interval(self.update_sim, self.frame_dt)
        else:
            self._start_recording()
            pyglet.clock.schedule(self.update_sim)        # as fast as possible: video time = simulated time

    def reset(self):
        if self.scene == "candle":
            sc = build_candle_scene(self.sim_cfg, self.mat_cfg)
            self.ps, self.solver, self.boundary = sc["ps"], sc["solver"], sc["boundary"]
            self.obstacles, self.thermal, self.bonds = sc["obstacles"], sc["thermal"], sc["bonds"]
        else:
            self.ps, self.solver, self.boundary, self.obstacles = build_scene(self.sim_cfg, self.mat_cfg)
            self.thermal, self.bonds = None, None
        self._build_obstacle_geometry()
        self.stats = StepStats()
        self.hps = self.ps.to_host()          # CPU copy used for drawing (the same object on the CPU backend)
        self._allocate(self.ps.n)
        self._surface_dirty = True

    def _allocate(self, n):
        self.n_particles = n
        self.vbo_pos = self.ctx.buffer(reserve=max(n, 1) * 3 * 4)
        self.vbo_col = self.ctx.buffer(reserve=max(n, 1) * 3 * 4)
        self.vao_points = self.ctx.vertex_array(
            self.prog_points, [(self.vbo_pos, "3f", "in_pos"), (self.vbo_col, "3f", "in_color")])
        self.vao_points_shadow = self.ctx.vertex_array(self.prog_shadow, [(self.vbo_pos, "3f", "in_pos")])

    def update_sim(self, _dt):
        if self.paused:
            return
        for _ in range(self.sim_frames_per_render):
            step_frame(self.ps, self.solver, self.boundary, self.frame_dt,
                       self.sim_cfg["max_speed_m_s"], self.stats, self.obstacles,
                       self.thermal, self.bonds)
        self.hps = self.ps.to_host()      # one GPU->CPU copy per redraw, not one per array access
        self._surface_dirty = True
        if self._record_cfg is not None:
            self._capture_frame()

    def _rebuild_surface(self):
        """Reconstruct solid and liquid wax surfaces separately and upload them. Only after the sim advances."""
        for buf in self._surface_buffers:
            buf.release()
        self._surface_buffers = []
        self._surface_meshes = []
        self._shadow_vaos = []
        self._surface_dirty = False
        for phase_mask, colour, opacity in [(self.hps.phase == SOLID, (0.93, 0.87, 0.70), 1.0),
                                            (self.hps.phase == LIQUID, (0.95, 0.80, 0.52), 0.8)]:
            if not phase_mask.any():
                continue
            mesh = reconstruct_surface(self.hps.pos[phase_mask], self.dx,
                                       smooth_iters=SURFACE_SMOOTH_ITERS)
            if mesh is None:
                continue
            vbo_v = self.ctx.buffer(mesh["verts"].astype("f4").tobytes())
            vbo_n = self.ctx.buffer(mesh["normals"].astype("f4").tobytes())
            ibo = self.ctx.buffer(mesh["faces"].astype("i4").tobytes())
            self._surface_buffers += [vbo_v, vbo_n, ibo]
            content = [(vbo_v, "3f", "in_pos"), (vbo_n, "3f", "in_normal")]
            use_vc = 1.0 if self.color_mode == "dye" else 0.0
            if use_vc:
                vcol = self._vertex_dye(mesh["verts"], self.hps.pos[phase_mask],
                                        particle_colors(self.hps, "dye")[phase_mask])
                vbo_c = self.ctx.buffer(vcol.astype("f4").tobytes())
                self._surface_buffers.append(vbo_c)
                content.append((vbo_c, "3f", "in_color"))
            vao = self.ctx.vertex_array(self.prog_mesh, content, ibo)
            self._surface_meshes.append((vao, colour, opacity, use_vc))
            self._shadow_vaos.append(self.ctx.vertex_array(self.prog_shadow, [(vbo_v, "3f", "in_pos")], ibo))

    def _vertex_dye(self, verts, pos, colours):
        """Colour of each surface vertex: inverse-distance blend of its 4 nearest particles."""
        if backend.name == "taichi":
            from rendering.taichi_surface import blend_colours
            return blend_colours(verts, pos, colours, self.dx)
        from scipy.spatial import cKDTree
        d, idx = cKDTree(pos).query(verts, k=min(4, len(pos)))
        d = d.reshape(len(verts), -1)
        idx = idx.reshape(len(verts), -1)
        w = 1.0 / (d ** 2 + (0.25 * self.dx) ** 2)
        w /= w.sum(axis=1, keepdims=True)
        return np.einsum("vk,vkc->vc", w, colours[idx])

    def _update_fps(self):
        """Frames drawn per second, averaged over the last second (pyglet has no get_fps)."""
        self._fps_frames += 1
        now = time.perf_counter()
        elapsed = now - self._fps_t0
        if elapsed >= 1.0:
            self._fps = self._fps_frames / elapsed
            self._fps_frames = 0
            self._fps_t0 = now
        return self._fps

    def _build_obstacle_geometry(self):
        """One mesh (with its colour) and one shadow mesh per obstacle in the current scene."""
        self._obstacle_vaos, self._obstacle_shadow_vaos = [], []
        for obs in self.obstacles:
            if isinstance(obs, DishObstacle):
                v, n, t = dish_mesh(obs.centre_xz, obs.r_in, obs.r_out, obs.y_floor, obs.y_rim)
                colour = PLATE_COLOR
            else:
                v, n, t = sphere_mesh(obs.center, obs.radius)
                colour = SPHERE_COLOR
            vbo_p = self.ctx.buffer(v.astype("f4").tobytes())
            vbo_n = self.ctx.buffer(n.astype("f4").tobytes())
            ibo = self.ctx.buffer(t.astype("i4").tobytes())
            self._obstacle_vaos.append((self.ctx.vertex_array(
                self.prog_mesh, [(vbo_p, "3f", "in_pos"), (vbo_n, "3f", "in_normal")], ibo), colour))
            self._obstacle_shadow_vaos.append(self.ctx.vertex_array(
                self.prog_shadow, [(vbo_p, "3f", "in_pos")], ibo))

    def _make_floor(self, sim_cfg):
        """The wooden table top: one large horizontal quad at the bottom of the domain."""
        y = sim_cfg["domain_min_m"][1]
        cx = 0.5 * (sim_cfg["domain_min_m"][0] + sim_cfg["domain_max_m"][0])
        cz = 0.5 * (sim_cfg["domain_min_m"][2] + sim_cfg["domain_max_m"][2])
        h = TABLE_HALF_SIZE_M
        x0, x1, z0, z1 = cx - h, cx + h, cz - h, cz + h
        quad = np.array([[x0, y, z0], [x1, y, z0], [x1, y, z1],
                         [x0, y, z0], [x1, y, z1], [x0, y, z1]], dtype="f4")
        return self.ctx.vertex_array(self.prog_wood, [(self.ctx.buffer(quad.tobytes()), "3f", "in_pos")])

    def _draw_shadows(self, view, proj, fb_h):
        """Planar shadows on the floor, cast by the candle and sphere along the light direction."""
        self.prog_shadow["view"].write(view.T.astype("f4").tobytes())
        self.prog_shadow["proj"].write(proj.T.astype("f4").tobytes())
        self.prog_shadow["to_floor"].write(self._shadow_matrix.T.astype("f4").tobytes())
        self.prog_shadow["shadow_color"].value = (0.0, 0.0, 0.0, SHADOW_ALPHA)
        self.ctx.disable(moderngl.DEPTH_TEST)   # shadows only darken the floor; the candle is drawn over them
        if self.render_mode == "surface":
            self.prog_shadow["point_size"].value = 1.0
            for vao in self._shadow_vaos:
                vao.render(moderngl.TRIANGLES)
        else:
            if self.hps.n != self.n_particles:
                self._allocate(self.hps.n)
            self.vbo_pos.write(self.hps.pos.astype("f4").tobytes())
            self.prog_shadow["point_size"].value = (
                fb_h / (2.0 * np.tan(np.radians(self.camera.fov_deg) / 2.0))
                * PARTICLE_RADIUS_FACTOR * self.dx / max(self.camera.distance, 1e-4))
            self.vao_points_shadow.render(moderngl.POINTS)
        self.prog_shadow["point_size"].value = 1.0
        for vao in self._obstacle_shadow_vaos:
            vao.render(moderngl.TRIANGLES)
        self.ctx.enable(moderngl.DEPTH_TEST)

    def _flame_bases_world(self):
        """One flame base per heat source (candle): above the top wax layer, following the wandering source."""
        pos = self.hps.pos
        bases = []
        for src in self.thermal.sources:
            cx, _, cz = src.position(self.hps.time)
            near_xz = (pos[:, 0] - cx) ** 2 + (pos[:, 2] - cz) ** 2 < (2.5 * self.dx) ** 2
            if not near_xz.any():
                near_xz = np.ones(len(pos), dtype=bool)
            top = float(pos[near_xz, 1].max())
            bases.append(np.array([cx, top + 0.5 * self.dx, cz]))
        return bases

    def _update_flame_state(self, view):
        """Set the flame light uniforms on the mesh shader. Returns True when the flame should be drawn."""
        active = [s for s in self.thermal.sources if s.enabled] if self.thermal is not None else []
        on = self.scene == "candle" and bool(active) and self.hps.n > 0
        if on:
            bases = self._flame_bases_world()
            self._flame_bases = [b for b, s in zip(bases, self.thermal.sources) if s.enabled]
            # The mesh shaders support a single flame light: place it midway between the lit candles.
            light = np.nan_to_num(np.mean(self._flame_bases, axis=0))
            fv = (view @ np.append(light, 1.0))[:3]
            strength = float(np.clip(0.3 + active[0].power_w / 4000.0, 0.3, 2.0)
                             * (1.0 + 0.5 * (len(active) - 1)))
        else:
            self._flame_bases = []
            fv, strength = np.zeros(3), 0.0
        for prog in (self.prog_mesh, self.prog_wood):
            prog["flame_pos"].value = tuple(float(x) for x in fv)
            prog["flame_strength"].value = strength
            prog["flame_color"].value = FLAME_RGB
        return on

    def _flame_points(self, base, t):
        """Procedural flame: sprites rising from the wick, narrowing and fading toward the tip."""
        s = self._flame_seed
        speed = 0.8 + 0.5 * s[:, 3]
        h = (s[:, 0] + t * speed) % 1.0                    # 0 at the wick, 1 at the tip
        theta = s[:, 1] * 2.0 * np.pi + t * (1.5 + s[:, 2]) + 0.8 * np.sin(3.0 * t + 6.0 * s[:, 1])
        width = FLAME_WIDTH_M * (1.0 - h) ** 0.7 * np.sqrt(s[:, 2])
        x = base[0] + width * np.cos(theta)
        z = base[2] + width * np.sin(theta)
        y = base[1] + h * FLAME_HEIGHT_M
        pos = np.stack([x, y, z], axis=1).astype("f4")
        core = np.clip(1.0 - 1.6 * h, 0.0, 1.0)[:, None]
        rgb = core * np.array([1.0, 0.95, 0.75]) + (1.0 - core) * np.array([1.0, 0.45, 0.10])
        alpha = ((1.0 - h) ** 1.2) * (0.6 + 0.4 * s[:, 2])
        col = np.concatenate([rgb, alpha[:, None]], axis=1).astype("f4")
        return pos, col

    def _draw_flame(self, view, proj, fb_h, t):
        self.prog_flame["view"].write(view.T.astype("f4").tobytes())
        self.prog_flame["proj"].write(proj.T.astype("f4").tobytes())
        self.prog_flame["point_scale"].value = fb_h / (2.0 * np.tan(np.radians(self.camera.fov_deg) / 2.0))
        self.ctx.enable(moderngl.BLEND)                       # the HUD text switches blending off
        self.ctx.depth_mask = False
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE      # additive: the flame only adds light
        for k, base in enumerate(self._flame_bases):          # one flame per lit candle, out of phase
            pos, col = self._flame_points(base, t + 1.7 * k)
            self.vbo_flame_pos.write(pos.tobytes())
            self.vbo_flame_col.write(col.tobytes())
            for radius, gain in [(FLAME_GLOW_RADIUS_M, 0.35), (FLAME_CORE_RADIUS_M, 1.2)]:
                self.prog_flame["radius"].value = radius
                self.prog_flame["gain"].value = gain
                self.vao_flame.render(moderngl.POINTS)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.ctx.depth_mask = True

    def on_draw(self):
        if self._capturing:
            return
        fb_w, fb_h = self.get_framebuffer_size()
        self._draw_scene(fb_w, fb_h)

    def _anim_time(self):
        """Time for the flame animation: simulated time when recording (repeatable), wall-clock otherwise."""
        if self._record_cfg is not None:
            return float(self.hps.time)
        return time.perf_counter() - self._t0

    def _draw_scene(self, fb_w, fb_h):
        self.ctx.viewport = (0, 0, fb_w, fb_h)
        # pyglet's HUD drawing switches blending off, so set the state again at the start of every frame.
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.ctx.depth_mask = True
        self.ctx.clear(*BG_COLOR)
        aspect = fb_w / max(fb_h, 1)
        view = self.camera.view_matrix()
        proj = self.camera.projection_matrix(aspect)
        t = self._anim_time()

        # (the wireframe box around the domain is no longer drawn: the scene stands on a table)

        if self.render_mode == "surface" and self._surface_dirty:
            self._rebuild_surface()
        flame_on = self._update_flame_state(view)
        self.prog_wood["view"].write(view.T.astype("f4").tobytes())
        self.prog_wood["proj"].write(proj.T.astype("f4").tobytes())
        self.vao_floor.render(moderngl.TRIANGLES)
        self._draw_shadows(view, proj, fb_h)

        self.prog_mesh["opacity"].value = 1.0

        self.prog_mesh["view"].write(view.T.astype("f4").tobytes())
        self.prog_mesh["proj"].write(proj.T.astype("f4").tobytes())
        self.prog_mesh["use_vertex_color"].value = 0.0
        for vao, colour in self._obstacle_vaos:
            self.prog_mesh["base_color"].value = colour
            vao.render(moderngl.TRIANGLES)

        if self.render_mode == "surface":
            if self._surface_dirty:
                self._rebuild_surface()
            self.prog_mesh["view"].write(view.T.astype("f4").tobytes())
            self.prog_mesh["proj"].write(proj.T.astype("f4").tobytes())
            for vao, colour, opacity, use_vc in self._surface_meshes:
                self.prog_mesh["use_vertex_color"].value = use_vc
                self.prog_mesh["base_color"].value = colour
                self.prog_mesh["opacity"].value = opacity
                self.ctx.depth_mask = opacity >= 1.0   # translucent parts do not write depth
                vao.render(moderngl.TRIANGLES)
            self.ctx.depth_mask = True
            self.prog_mesh["opacity"].value = 1.0
        else:
            if self.hps.n != self.n_particles:
                self._allocate(self.hps.n)
            self.vbo_pos.write(self.hps.pos.astype("f4").tobytes())
            self.vbo_col.write(particle_colors(self.hps, self.color_mode).astype("f4").tobytes())
            self.prog_points["view"].write(view.T.astype("f4").tobytes())
            self.prog_points["proj"].write(proj.T.astype("f4").tobytes())
            self.prog_points["point_scale"].value = fb_h / (2.0 * np.tan(np.radians(self.camera.fov_deg) / 2.0))
            self.prog_points["radius"].value = PARTICLE_RADIUS_FACTOR * self.dx
            self.vao_points.render(moderngl.POINTS)

        if flame_on:
            self._draw_flame(view, proj, fb_h, t)

        s = scene_stats(self.hps,
                        self.thermal.sources[0].power_w if self.thermal else 0.0,
                        bool(self.thermal and self.thermal.sources[0].enabled),
                        self.thermal.environment.h_ambient
                        if (self.thermal and self.thermal.environment) else None)
        self.hud.text = (
            format_stats(s, fps=self._update_fps(), sim_speed=self.sim_frames_per_render)
            + f"\n{'PAUSED' if self.paused else 'running'}   scene {self.scene}   colour {self.color_mode}   view {self.render_mode}"
            + "\nSpace pause  R reset  C colour  S view  H heat on/off  Up/Down heat  1/2 cooling  [ ] speed  Esc quit"
        )
        self.hud.y = self.height - 20
        if not (self._capturing and not self._record_cfg.get("hud", False)):
            self.ctx.disable(moderngl.DEPTH_TEST)
            self.hud.draw()
            self.ctx.enable(moderngl.DEPTH_TEST)

    # ---- video recording -------------------------------------------------------------------------
    def _start_recording(self):
        """Open the ffmpeg pipe lazily on the first frame (the frame size is known then)."""
        self._rec_total = int(round(self._record_cfg["video_seconds"] * round(1.0 / self.frame_dt)))
        self.paused = False

    def _open_ffmpeg(self, w, h):
        import shutil
        import subprocess
        exe = None
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = shutil.which("ffmpeg")
        if exe is None:
            raise RuntimeError("ffmpeg not found. Install it with  pip install imageio-ffmpeg  "
                               "(or put ffmpeg on the PATH).")
        fps = round(1.0 / self.frame_dt)
        cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-r", str(fps), "-i", "-",
               "-vf", "vflip,pad=ceil(iw/2)*2:ceil(ih/2)*2",       # OpenGL rows are bottom-up; x264 wants even sizes
               "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(self._record_cfg["path"])]
        self._ffmpeg = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def _capture_frame(self):
        """Render the current state into an off-screen framebuffer and send it to ffmpeg."""
        fb_w, fb_h = self.get_framebuffer_size()
        if self._ffmpeg is None:
            self._open_ffmpeg(fb_w, fb_h)
            self._rec_size = (fb_w, fb_h)
        if self._rec_fbo is None:
            self._rec_fbo = self.ctx.framebuffer(
                color_attachments=[self.ctx.texture(self._rec_size, 3)],
                depth_attachment=self.ctx.depth_renderbuffer(self._rec_size))
        self._capturing = True
        try:
            self._rec_fbo.use()
            self._draw_scene(*self._rec_size)
            data = self._rec_fbo.read(components=3)
        finally:
            self.ctx.screen.use()
            self._capturing = False
        self._ffmpeg.stdin.write(data)
        self._rec_frames += 1
        if self._rec_frames % 60 == 0:
            print(f"recorded {self._rec_frames}/{self._rec_total} frames "
                  f"(simulated t = {self.hps.time:.1f} s)", flush=True)
        if self._rec_frames >= self._rec_total:
            self._finish_recording()

    def _finish_recording(self):
        if self._ffmpeg is not None:
            self._ffmpeg.stdin.close()
            self._ffmpeg.wait()
            print(f"Saved {self._record_cfg['path']}  ({self._rec_frames} frames)", flush=True)
            self._ffmpeg = None
        pyglet.clock.unschedule(self.update_sim)
        self.close()

    def on_close(self):
        if self._ffmpeg is not None:                 # window closed early: keep what has been recorded
            self._finish_recording_quietly()
        super().on_close()

    def _finish_recording_quietly(self):
        try:
            self._ffmpeg.stdin.close()
            self._ffmpeg.wait()
            print(f"Recording stopped early: {self._record_cfg['path']}", flush=True)
        finally:
            self._ffmpeg = None

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        if buttons & pyglet.window.mouse.LEFT:
            self.camera.rotate(-dx * 0.01, dy * 0.01)

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        self.camera.zoom(0.9 ** scroll_y)

    def on_key_press(self, symbol, modifiers):
        if symbol == key.SPACE:
            self.paused = not self.paused
        elif symbol == key.R:
            self.reset()
        elif symbol == key.C:
            self.color_mode = {"phase": "temperature", "temperature": "dye", "dye": "phase"}[self.color_mode]
            self._surface_dirty = True
        elif symbol == key.S:
            self.render_mode = "surface" if self.render_mode == "points" else "points"
        elif symbol == key.H and self.thermal is not None:
            turn_on = not all(src.enabled for src in self.thermal.sources)
            for src in self.thermal.sources:
                src.enabled = turn_on
        elif symbol == key.UP and self.thermal is not None:
            for src in self.thermal.sources:
                src.power_w = min(src.power_w + 500.0, 10000.0)
        elif symbol == key.DOWN and self.thermal is not None:
            for src in self.thermal.sources:
                src.power_w = max(src.power_w - 500.0, 0.0)
        elif symbol == key._1 and self.thermal is not None and self.thermal.environment is not None:
            env = self.thermal.environment
            env.h_ambient = max(env.h_ambient * 0.5, 0.5)     # less cooling
        elif symbol == key._2 and self.thermal is not None and self.thermal.environment is not None:
            env = self.thermal.environment
            env.h_ambient = min(env.h_ambient * 2.0, 80.0)    # more cooling
        elif symbol == key.BRACKETRIGHT:
            self.sim_frames_per_render = min(self.sim_frames_per_render + 1, 8)
        elif symbol == key.BRACKETLEFT:
            self.sim_frames_per_render = max(self.sim_frames_per_render - 1, 1)
        elif symbol == key.ESCAPE:
            self.close()


def run_viewer(sim_cfg, mat_cfg, sim_frames_per_render=1, scene="falling", record=None, size=(1280, 800)):
    WaxViewer(sim_cfg, mat_cfg, sim_frames_per_render, scene, record=record, size=size)
    pyglet.app.run()
