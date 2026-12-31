"""
Terrain generators for MuJoCo simulation.

Provides swappable terrain factories selected by config.terrain.terrain_type.

Supported values:
    'flat'        — infinite ground plane
    'heightfield' — procedural heightfield with stair-step regions
    'box_stairs'  — sharp-edged stairs built from box primitives
    'ramp'        — inclined plane up to a plateau (and optionally down again)
    'ramp_stairs' — ramp up to a plateau, then box stairs up from it
    'course'      — ramp up and down, a curb with a drop behind it, then
                    stairs up and down, in one line; the ramp and the
                    stairs are its own (`course_*`: 20 deg, four steps of
                    12 cm), harder than the single-feature terrains
    'random'      — a seeded mix of risers, drops, ramps and short
                    staircases with level ground between them

`apply_preset(config, name)` configures one of the named demo terrains
(PRESETS); the viewer (`tribot_sim.py --terrain`) and the headless runner
share it.

The robot's forward direction at spawn is world -X, so the "forward"
terrain is built toward -X.  `terrain_profile(config)` returns the same
forward terrain as a polyline in (forward distance, height), which is the
ground truth the terrain map and the step planner are checked against.

Usage:
    from terrain import get_terrain_xml, post_load_terrain

    # Before model compilation: get XML fragments to inject
    terrain = get_terrain_xml(config)
    # terrain['asset']     — XML string for <asset> section (or None)
    # terrain['worldbody'] — XML string for <worldbody> section

    # After model compilation: fill runtime data (heightfield only)
    post_load_terrain(model, config)
"""

import math
import os
import xml.etree.ElementTree as ET

import numpy as np


# ============================================================================
# FLOOR TEXTURE / MATERIAL
# ============================================================================

_FLOOR_TEXTURE = (
    '<texture name="floor_checker" type="2d" builtin="checker" '
    'rgb1="0.55 0.6 0.7" rgb2="0.75 0.8 0.88" width="512" height="512"/>'
)
_FLOOR_MATERIAL = (
    '<material name="floor_mat" texture="floor_checker" '
    'texrepeat="2 2" texuniform="true"/>'
)


# ============================================================================
# PUBLIC API
# ============================================================================

def get_terrain_xml(config):
    """Return MJCF XML fragments for the configured terrain type.

    Returns a dict with:
        'asset'     — XML string to insert inside <asset>, or None
        'worldbody' — XML string to insert inside <worldbody>
    """
    kind = config.terrain.terrain_type

    if kind == 'flat':
        return _flat_xml(config)
    elif kind == 'heightfield':
        return _heightfield_xml(config)
    elif kind in ('box_stairs', 'ramp', 'ramp_stairs', 'course', 'random'):
        return _profile_xml(config)
    else:
        raise ValueError(f"Unknown terrain type: '{kind}'. Choose from: "
                         "flat, heightfield, box_stairs, ramp, ramp_stairs, "
                         "course, random")


def terrain_profile(config, forward=True):
    """Ground polyline of the configured terrain along the driving line.

    Returns a list of (d, z) vertices, d = distance from the world origin
    along the robot's forward direction (world -X) when `forward`, else
    along world +X; z = ground height.  Risers appear as two vertices with
    the same d.  The last vertex is extended to 10 m.
    """
    kind = config.terrain.terrain_type
    if kind in ('flat', 'heightfield'):
        return [(-10.0, 0.0), (10.0, 0.0)]
    b = _build_profile(config, forward)
    return b.vertices()


def build_scene_xml(mjcf_path, config):
    """Read base MJCF, inject terrain fragments, return complete XML string."""
    tree = ET.parse(mjcf_path)
    root = tree.getroot()

    # Resolve meshdir to absolute path (needed when loading via from_xml_string)
    compiler = root.find('compiler')
    if compiler is not None:
        meshdir = compiler.get('meshdir', '')
        if meshdir and not os.path.isabs(meshdir):
            abs_meshdir = os.path.normpath(
                os.path.join(os.path.dirname(mjcf_path), meshdir))
            compiler.set('meshdir', abs_meshdir + '/')

    terrain = get_terrain_xml(config)
    worldbody = root.find('worldbody')

    # Inject terrain asset (heightfield declaration)
    if terrain.get('asset'):
        asset = root.find('asset')
        if asset is None:
            asset = ET.SubElement(root, 'asset')
        for line in terrain['asset'].strip().split('\n'):
            line = line.strip()
            if line:
                asset.append(ET.fromstring(line))

    # Inject terrain worldbody geoms at start of worldbody
    wb_xml = terrain.get('worldbody', '')
    insert_idx = 0
    for line in wb_xml.strip().split('\n'):
        line = line.strip()
        if line:
            worldbody.insert(insert_idx, ET.fromstring(line))
            insert_idx += 1

    return ET.tostring(root, encoding='unicode')


PRESETS = ('flat', 'stairs', 'stairs_updown', 'stairs_down', 'curb',
           'ramp', 'rampstairs', 'course', 'random')


def apply_preset(config, name, height=None, slope=None):
    """Configure `config.terrain` for a named demo terrain.

    height   riser height (m) of every step, default: as configured
    slope    ramp angle (deg), default: as configured
    (on the course: of its stairs and its ramp too)

    Returns the forward distance from the world origin at which the robot
    should be spawned (non-zero only where it starts on top of something).
    """
    t = config.terrain
    if height is not None:
        t.stair_step_height = [height, height]
    if slope is not None:
        t.ramp_angle_deg = slope
    spawn_d = 0.0
    if name == 'flat':
        t.terrain_type = 'flat'
    elif name == 'stairs':
        t.terrain_type = 'box_stairs'
    elif name == 'curb':
        t.terrain_type = 'box_stairs'
        t.stair_num_steps = 1
        t.stair_top_length = 2.0
        t.stair_descend = False
    elif name == 'stairs_updown':
        t.terrain_type = 'box_stairs'
        t.stair_top_length = 0.6
        t.stair_descend = True
    elif name == 'stairs_down':
        t.terrain_type = 'box_stairs'
        t.stair_top_length = 1.0
        t.stair_descend = True
        top_end = (t.stair_start_x + t.stair_num_steps * t.stair_step_depth
                   + t.stair_top_length)
        spawn_d = top_end - 0.6
    elif name == 'ramp':
        t.terrain_type = 'ramp'
        t.ramp_descend = True
    elif name == 'rampstairs':
        t.terrain_type = 'ramp_stairs'
        t.stair_top_length = 0.6
        t.stair_descend = False
    elif name == 'course':
        t.terrain_type = 'course'
        t.stair_top_length = max(t.stair_top_length, 0.6)
        if height is not None:
            t.course_stair_height = height
        if slope is not None:
            t.course_ramp_angle_deg = slope
    elif name == 'random':
        t.terrain_type = 'random'
        if height is not None:
            t.random_max_height = height
        if slope is not None:
            t.random_max_slope_deg = slope
    else:
        raise ValueError(f"Unknown terrain preset: '{name}'. Choose from: "
                         + ", ".join(PRESETS))
    return spawn_d


def profile_height(profile, d):
    """Ground height of a terrain profile (see terrain_profile) at d."""
    z = profile[0][1]
    for (d0, z0), (d1, z1) in zip(profile[:-1], profile[1:]):
        if d1 - d0 < 1e-9:
            if d >= d0:
                z = z1
            continue
        if d0 <= d <= d1:
            return z0 + (z1 - z0) * (d - d0) / (d1 - d0)
    return z if d >= profile[-1][0] else profile[0][1]


def post_load_terrain(model, config):
    """Fill runtime terrain data after model compilation.

    Currently only needed for heightfield terrain (fills model.hfield_data).
    Call this after mujoco.MjModel.from_xml_string() but before stepping.
    """
    if config.terrain.terrain_type == 'heightfield':
        _fill_heightfield_data(model, config)


# ============================================================================
# FLAT PLANE
# ============================================================================

def _flat_xml(config):
    friction = config.terrain.ground_friction
    return {
        'asset': f'{_FLOOR_TEXTURE}\n{_FLOOR_MATERIAL}',
        'worldbody': (
            f'<geom name="floor" type="plane" size="10 10 0.1" group="3" '
            f'material="floor_mat" '
            f'friction="{friction} 0.005 0.001"/>'
        ),
    }


# ============================================================================
# HEIGHTFIELD TERRAIN
# ============================================================================

def _heightfield_xml(config):
    """Return XML fragments declaring a heightfield.

    The actual height data is filled by post_load_terrain() after compilation.
    """
    rows = cols = 256
    friction = config.terrain.ground_friction
    # size = [x_half_extent, y_half_extent, z_max, z_min_clip]
    x_half = cols * 0.05 / 2  # 256 * 0.05 / 2 = 6.4
    y_half = rows * 0.05 / 2

    return {
        'asset': (
            f'<hfield name="terrain" nrow="{rows}" ncol="{cols}" '
            f'size="{x_half} {y_half} 0.3 0.001"/>\n'
            f'{_FLOOR_TEXTURE}\n{_FLOOR_MATERIAL}'
        ),
        'worldbody': (
            f'<geom name="floor" type="hfield" hfield="terrain" group="3" '
            f'material="floor_mat" '
            f'friction="{friction} 0.005 0.001"/>'
        ),
    }


def _fill_heightfield_data(model, config):
    """Generate and fill heightfield data into the compiled model."""
    import mujoco

    rows = cols = 256
    height_data = np.zeros(rows * cols, dtype=np.float32)

    centre = cols // 2
    flat_half = 20         # cells of flat ground around spawn

    step_width_cells = 16  # cells per stair tread
    step_height = 0.015    # height increment per step (metres)

    for col in range(cols):
        for row in range(rows):
            idx = row * cols + col
            offset = col - centre

            if abs(offset) <= flat_half:
                height_data[idx] = 0.0
            elif offset > flat_half:
                stair_index = (offset - flat_half) // step_width_cells
                height_data[idx] = (stair_index + 1) * step_height
            else:
                stair_index = (abs(offset) - flat_half) // step_width_cells
                height_data[idx] = (stair_index + 1) * step_height

    # Normalize to [0, 1] range — MuJoCo hfield_data expects values in [0, 1]
    # which are then scaled by the z component of the hfield size attribute.
    max_h = float(np.max(height_data))
    if max_h > 0:
        height_data /= max_h

    hfield_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_HFIELD, 'terrain')
    model.hfield_data[:] = height_data


# ============================================================================
# PROFILE TERRAINS (box stairs, ramps)
# ============================================================================

class _Profile:
    """Cursor-based builder of a 2-D ground profile out of box geoms.

    The cursor (d, z) walks away from the origin; `flat`, `step` and `ramp`
    append features.  Flats above the floor are boxes standing on it, ramps
    are thick inclined boxes whose top face is the ground surface.
    """

    RAMP_THICKNESS = 0.06

    def __init__(self, prefix, x_sign, width, friction):
        self.prefix = prefix
        self.x_sign = x_sign
        self.half_y = width / 2.0
        self.friction = friction
        self.d = 0.0
        self.z = 0.0
        self.parts = []
        self._verts = [(0.0, 0.0)]
        self._n = 0

    def _geom(self, kind, size, pos, quat=None, shade=0):
        color = "0.55 0.55 0.60 1" if shade % 2 == 0 else "0.65 0.65 0.70 1"
        q = '' if quat is None else \
            f'quat="{quat[0]:.9f} {quat[1]:.9f} {quat[2]:.9f} {quat[3]:.9f}" '
        self.parts.append(
            f'<geom name="{kind}_{self.prefix}_{self._n}" type="box" group="3" '
            f'size="{size[0]:.6f} {size[1]:.6f} {size[2]:.6f}" '
            f'pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" {q}'
            f'friction="{self.friction} 0.005 0.001" '
            f'rgba="{color}"/>')
        self._n += 1

    def flat(self, length):
        """Level ground at the current height for `length` metres."""
        if length <= 0.0:
            return
        if self.z > 1e-9:
            cd = self.d + length / 2.0
            self._geom('stair', (length / 2.0, self.half_y, self.z / 2.0),
                       (self.x_sign * cd, 0.0, self.z / 2.0), shade=self._n)
        self.d += length
        self._verts.append((self.d, self.z))

    def step(self, height):
        """Vertical riser (height > 0) or drop (height < 0) at the cursor."""
        self.z = max(0.0, self.z + height)
        self._verts.append((self.d, self.z))

    def ramp(self, angle, length):
        """Inclined plane, `angle` rad (positive = uphill), `length` along it."""
        if length <= 0.0 or abs(angle) < 1e-9:
            return self.flat(length)
        ca, sa = math.cos(angle), math.sin(angle)
        t = self.RAMP_THICKNESS
        # Mid-point of the top face, then down half a thickness along the
        # surface normal n = (-sin, cos) in (d, z).
        dm = self.d + 0.5 * length * ca
        zm = self.z + 0.5 * length * sa
        cd = dm + 0.5 * t * sa
        cz = zm - 0.5 * t * ca
        # The box x-axis must lie along the slope.  World x = x_sign * d,
        # so the rotation about +Y is beta = -x_sign * angle.
        beta = -self.x_sign * angle
        quat = (math.cos(beta / 2.0), 0.0, math.sin(beta / 2.0), 0.0)
        self._geom('ramp', (length / 2.0, self.half_y, t / 2.0),
                   (self.x_sign * cd, 0.0, cz), quat=quat, shade=self._n)
        self.d += length * ca
        self.z = self.z + length * sa
        if self.z < 1e-9:
            self.z = 0.0
        self._verts.append((self.d, self.z))

    def vertices(self):
        v = list(self._verts)
        v.append((max(10.0, self.d + 1.0), self.z))
        return v


def _add_stairs(b, config, height):
    """Append the configured staircase (and optional descent) at the cursor."""
    t = config.terrain
    n = t.stair_num_steps
    for i in range(n):
        b.step(height)
        b.flat(t.stair_step_depth + (t.stair_top_length if i == n - 1 else 0.0))
    if t.stair_descend:
        for i in range(n):
            b.step(-height)
            if i < n - 1:
                b.flat(t.stair_step_depth)
    else:
        b.step(-b.z)          # cliff back to the floor behind the top tread


def _build_profile(config, forward=True):
    t = config.terrain
    kind = t.terrain_type
    b = _Profile('neg' if forward else 'pos', -1 if forward else +1,
                 t.stair_width, t.ground_friction)
    height = t.stair_step_height[1 if forward else 0]
    if kind == 'box_stairs':
        b.flat(t.stair_start_x)
        _add_stairs(b, config, height)
    elif kind == 'ramp':
        a = math.radians(t.ramp_angle_deg)
        b.flat(t.ramp_start_x)
        b.ramp(a, t.ramp_length)
        b.flat(t.ramp_plateau_length)
        if t.ramp_descend:
            b.ramp(-a, t.ramp_length)
        else:
            b.step(-b.z)
    elif kind == 'ramp_stairs':
        a = math.radians(t.ramp_angle_deg)
        b.flat(t.ramp_start_x)
        b.ramp(a, t.ramp_length)
        b.flat(t.ramp_plateau_length)
        _add_stairs(b, config, height)
    elif kind == 'course':
        # Ramp up and down, a curb with a drop behind it, stairs up and
        # down.  Level ground of `course_gap` separates the features (the
        # 4WD to 2WD shift before a step needs it).
        a = math.radians(t.course_ramp_angle_deg)
        n = t.course_stair_steps
        riser = t.course_stair_height
        b.flat(t.ramp_start_x)
        b.ramp(a, t.ramp_length)
        b.flat(t.ramp_plateau_length)
        b.ramp(-a, t.ramp_length)
        b.flat(t.course_gap)
        b.step(height)
        b.flat(t.course_curb_length)
        b.step(-height)
        b.flat(t.course_gap)
        for i in range(n):
            b.step(riser)
            b.flat(t.stair_step_depth
                   + (max(t.stair_top_length, 0.6) if i == n - 1 else 0.0))
        for i in range(n):
            b.step(-riser)
            if i < n - 1:
                b.flat(t.stair_step_depth)
    elif kind == 'random':
        _add_random(b, config)
    else:
        raise ValueError(kind)
    return b


def _add_random(b, config):
    """Append `random_features` features drawn with `random_seed`: a riser,
    a drop, a ramp up or down, or a short staircase up or down, each
    followed by level ground; then drops back to the floor.  Risers and
    drops are 3 cm to `random_max_height`, ramps 5 deg to
    `random_max_slope_deg`.  The same seed gives the same terrain."""
    t = config.terrain
    rng = np.random.default_rng(t.random_seed)
    h_max = max(t.random_max_height, 0.03)

    def height():
        return float(rng.uniform(0.03, h_max))

    def level():
        b.flat(float(rng.uniform(0.5, 0.8)))

    b.flat(t.stair_start_x)
    for _ in range(t.random_features):
        kind = rng.choice(['riser', 'drop', 'ramp_up', 'ramp_down',
                           'stairs_up', 'stairs_down'])
        h = height()
        a = math.radians(float(rng.uniform(5.0, max(t.random_max_slope_deg, 5.0))))
        length = float(rng.uniform(0.5, 1.0))
        n = int(rng.integers(2, 4))
        tread = float(rng.uniform(0.2, 0.3))
        # Nothing goes below the floor: what would is turned upward.
        if kind == 'drop' and b.z < h - 1e-9:
            kind = 'riser'
        if kind == 'ramp_down' and b.z < length * math.sin(a) - 1e-9:
            kind = 'ramp_up'
        if kind == 'stairs_down' and b.z < n * h - 1e-9:
            kind = 'stairs_up'
        if kind == 'riser':
            b.step(h)
        elif kind == 'drop':
            b.step(-h)
        elif kind in ('ramp_up', 'ramp_down'):
            b.ramp(a if kind == 'ramp_up' else -a, length)
        else:
            sign = 1.0 if kind == 'stairs_up' else -1.0
            for i in range(n):
                b.step(sign * h)
                if i < n - 1:
                    b.flat(tread)
        level()
    # Back to the floor in equal drops.
    n = int(math.ceil(b.z / h_max - 1e-9))
    for h in [b.z / n] * n:
        b.step(-h)
        b.flat(0.5)


def _profile_xml(config):
    """Floor plane plus the profile geoms (both directions for box stairs)."""
    friction = config.terrain.ground_friction
    parts = [
        f'<geom name="floor" type="plane" size="10 10 0.1" group="3" '
        f'material="floor_mat" '
        f'friction="{friction} 0.005 0.001"/>'
    ]
    parts += _build_profile(config, forward=True).parts
    if config.terrain.terrain_type == 'box_stairs':
        parts += _build_profile(config, forward=False).parts
    return {
        'asset': f'{_FLOOR_TEXTURE}\n{_FLOOR_MATERIAL}',
        'worldbody': '\n    '.join(parts),
    }
