"""
Sampling-based step planner (the approach of DeepMind's MuJoCo MPC).

Instead of a model reduced to one or two assumed contacts, the plan is
found by rolling the full MuJoCo scene forward many times: both wheels of
the stance, the cluster plate, soft contact and lift-off are all in the
prediction.  The planner is MuJoCo MPC's default one, predictive sampling:

  1. the plan is a spline of the two inputs [u_d, u_t] over the horizon;
  2. each replan shifts it to now, draws noisy copies, rolls every copy
     out from the current state (mujoco.rollout, multi-threaded), scores
     them with a cost and keeps the best;
  3. the plan's value at the current time is applied, and the next replan
     follows a few milliseconds of simulated time later.

Run by tools/sample_step.py, nothing inside a rollout is closed-loop and
feedback comes from replanning.  The 'sampling' controller
(control_sampling.py) plans the setpoints of a feedback law instead, which
runs inside every rollout and on the robot between plans (Servo), with
DriveCost.

The cost, ReachCost, is written the way MuJoCo MPC writes its tasks: a
goal beyond the edge and a balance term (the capture point over the
support), no path.  The horizon is short, 0.5 s, about three fall times of
the body.  (Costs built on the key poses or the path of StepPlanner's
static plan, with a 0.8 s horizon, were tried first and did not complete a
step.)

The planner commands both sides equally; SideSync adds the controller's
yaw and left/right hub corrections on top, without which the two clusters
drift apart within a few seconds.  With `mpc.sample_split` there is a
third input, u_s, a hub torque added on the left and taken on the right,
with which the two clusters can be turned opposite ways: a change of
stance that does not lean the body (`split_ramp`, PlannerModel.balance).
The move itself is a fixed ramp; the planner decides when it starts
(PredictiveSampler.plan).

What this version assumes (it is an upper bound, not yet a controller for
a real robot): the planner starts every rollout from the simulator's true
state, and its scene is the simulator's own terrain.  Its model is built
from the nominal configuration, so a simulated plant with another mass or
friction is still a wrong-model test.  It is not real time.

Inputs follow the controller's convention (see control_mpc.py): u_d total
drive torque, u_t total hub torque, both sides equal.  Angles: theta body
pitch, forward lean positive; c = hub joint angle - theta, the cluster's
absolute rotation, which falls by 120 deg over one step.
"""

from __future__ import annotations

import math
import os
import time

import mujoco
import numpy as np
from mujoco import rollout

from terrain import build_scene_xml, terrain_profile

from .mpc_plant import PITCH_SIGN

NU = 2              # inputs without `mpc.sample_split` (PlannerModel.nu)
SPLIT_STEP = math.pi / 3.0   # rad of half the left/right hub difference
                             # between two stances (each hub 60 deg)


def split_ramp(t, rest: float, t0, period: float):
    """
    The setpoint of half the left/right hub difference at times t: `rest`
    (a multiple of SPLIT_STEP) while no move is on (`t0` None), else a
    ramp from it to the next multiple above, started at t0 and `period`
    long.

    This is the move that changes stance by turning the two clusters
    opposite ways, each by 60 deg: the hub torques' reactions on the body
    cancel, so the body does not lean, and the robot rises or comes down
    where it stands.  The two clusters then differ by 120 deg more, which
    is the same stance.  It goes one way only (the other is its mirror
    image) and, once started, to its end.
    """
    t = np.asarray(t, float)
    if t0 is None:
        return np.full(t.shape, rest)
    return rest + SPLIT_STEP * np.clip((t - t0) / period, 0.0, 1.0)


# ============================================================================
# Planner model: the scene, and how to read and drive it
# ============================================================================

class PlannerModel:
    """The nominal scene as the planner rolls it out."""

    def __init__(self, config, timestep: float | None = None):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        xml = build_scene_xml(os.path.join(root, config.sim.mjcf_path), config)
        self.model = mujoco.MjModel.from_xml_string(xml)
        if timestep:
            self.model.opt.timestep = timestep
        m = self.model
        self.dt = float(m.opt.timestep)
        self.spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.nstate = mujoco.mj_stateSize(m, self.spec)

        def jnt(name):
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)

        def act(name):
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)

        # State layout: [time, qpos, qvel, act].
        q0, v0 = 1, 1 + m.nq
        trip = [jnt('c_body_to_l_triplet'), jnt('c_body_to_r_triplet')]
        self.i_x = q0 + 0
        self.i_z = q0 + 2
        self.i_quat = q0 + 3
        self.i_phi = [q0 + int(m.jnt_qposadr[j]) for j in trip]
        self.i_vx = v0 + 0
        self.i_vy = v0 + 1
        self.i_wy = v0 + 4                  # body-frame pitch rate
        self.i_phid = [v0 + int(m.jnt_dofadr[j]) for j in trip]
        # Inputs to actuators, as robot.py applies them: each side's hub
        # motor gets half the hub torque less the reaction of its drive
        # motor, each of the three belt-coupled wheels a third of the
        # drive torque (the simulator's signs).  With `sample_split` a
        # third input is added to the left hub motor and taken from the
        # right one.
        self.split = bool(config.mpc.sample_split)
        self.nu = NU + 1 if self.split else NU
        self.B = np.zeros((m.nu, self.nu))
        for name in ('motor_l_triplet', 'motor_r_triplet'):
            self.B[act(name), :NU] = [-0.5, 0.5]
        for side in 'lr':
            for k in (1, 2, 3):
                self.B[act(f'motor_{side}_wheel_{k}'), :NU] = [-0.5 / 3.0, 0.0]
        if self.split:
            self.B[act('motor_l_triplet'), NU] = 1.0
            self.B[act('motor_r_triplet'), NU] = -1.0

        def body(name):
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)

        # Geometry for the balance term, all read from the planner's own
        # (nominal) model.  Wheel centres in the cluster frame (x, z); the
        # centre of mass of the whole robot in the body frame (the clusters
        # are symmetric about the hub axis, so it does not move with them).
        self.wheel_r = float(config.robot.wheel_radius)
        self.wheel_xz = np.array([[m.body_pos[body(f'l_wheel_{k}')][0],
                                   m.body_pos[body(f'l_wheel_{k}')][2]]
                                  for k in (1, 2, 3)])
        self.body_id = body('c_body')
        d0 = mujoco.MjData(m)
        mujoco.mj_resetData(m, d0)
        d0.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(m, d0)
        off = d0.subtree_com[self.body_id] - d0.xpos[self.body_id]
        self.com_xz = np.array([off[0], off[2]])
        # Ground under the driving line: flat stretches, and the top corner
        # of every riser or drop (a wheel can rest on a corner).
        prof = terrain_profile(config)
        self.profile = [(float(a), float(b)) for a, b in prof]
        # (position, height, side of the lower ground: -1 before, +1 after)
        self.corners = np.array(
            [(a0, max(z0, z1), -1.0 if z1 > z0 else 1.0) for (a0, z0), (a1, z1)
             in zip(self.profile[:-1], self.profile[1:]) if a1 - a0 < 1e-9]
        ).reshape(-1, 3)
        # (position, height change) of every riser (+) and drop (-).
        self.edges = np.array(
            [(a0, z1 - z0) for (a0, z0), (a1, z1)
             in zip(self.profile[:-1], self.profile[1:]) if a1 - a0 < 1e-9]
        ).reshape(-1, 2)

    def controls(self, u):
        """Actuator controls for inputs u (..., self.nu)."""
        return np.asarray(u) @ self.B.T

    def features(self, states):
        """
        Planar quantities from full physics states (..., nstate):
        d (hub forward position), z (hub height), theta, c, phi (the hub
        joint angle, c + theta) and the rates d_dot, theta_dot, c_dot,
        phi_dot; psi, half the difference of the left and right hub
        angles, and psi_dot.  phi and c are the mean of the two sides: the
        left cluster is at c + psi, the right one at c - psi.

        The pitch and the forward speed are taken in the robot's own
        vertical plane, whichever way it has turned: read along world -X
        they shrink with the cosine of the heading, and a robot turned by
        1 rad balanced on a pitch read at half its size.  The position d
        stays the one along the driving line (world -X), where the
        terrain and the goal are.
        """
        s = np.asarray(states)
        w, x, y, zq = (s[..., self.i_quat + k] for k in range(4))
        # The heading: horizontal and square to the axle (the body's Y
        # axis), so it holds at any pitch.  Not turned, it is world -X.
        ax, ay = 2.0 * (x * y - w * zq), 1.0 - 2.0 * (x * x + zq * zq)
        n = np.maximum(np.hypot(ax, ay), 1e-12)
        hx, hy = -ay / n, ax / n
        # Body up-axis in the world.
        up_x = 2.0 * (x * zq + w * y)
        up_y = 2.0 * (y * zq - w * x)
        up_z = 1.0 - 2.0 * (x * x + y * y)
        theta = np.arctan2(up_x * hx + up_y * hy, up_z)
        phi = 0.5 * (s[..., self.i_phi[0]] + s[..., self.i_phi[1]])
        theta_dot = PITCH_SIGN * s[..., self.i_wy]
        phi_dot = 0.5 * (s[..., self.i_phid[0]] + s[..., self.i_phid[1]])
        d_dot = s[..., self.i_vx] * hx + s[..., self.i_vy] * hy
        psi = 0.5 * (s[..., self.i_phi[0]] - s[..., self.i_phi[1]])
        psi_dot = 0.5 * (s[..., self.i_phid[0]] - s[..., self.i_phid[1]])
        return dict(d=-s[..., self.i_x], z=s[..., self.i_z], theta=theta,
                    c=phi - theta, d_dot=d_dot,
                    theta_dot=theta_dot, c_dot=phi_dot - theta_dot,
                    phi=phi, phi_dot=phi_dot, psi=psi, psi_dot=psi_dot)

    def ground(self, d):
        """Ground height under forward positions d (terrain.profile_height,
        for arrays)."""
        d = np.asarray(d, float)
        p = self.profile
        out = np.full(d.shape, np.nan)
        z_run = np.full(d.shape, p[0][1])
        for (d0, z0), (d1, z1) in zip(p[:-1], p[1:]):
            if d1 - d0 < 1e-9:
                z_run = np.where(d >= d0, z1, z_run)
                continue
            hit = np.isnan(out) & (d >= d0) & (d <= d1)
            out = np.where(hit, z0 + (z1 - z0) * (d - d0) / (d1 - d0), out)
        tail = np.where(d >= p[-1][0], z_run, p[0][1])
        return np.where(np.isnan(out), tail, out)

    def stepped(self, d):
        """The part of the ground height at d that comes from risers and
        drops: the sum of the edges behind d.  ground - stepped is the
        sloped part, which has no jumps."""
        d = np.asarray(d, float)
        out = np.zeros(d.shape)
        for a0, dz in self.edges:
            out = out + np.where(d >= a0, dz, 0.0)
        return out

    def room(self, d: float) -> float:
        """Length of the level at forward position d: the distance
        between the edges (risers and drops) on either side of it."""
        e = self.edges[:, 0]
        behind, ahead = e[e <= d], e[e > d]
        if not behind.size or not ahead.size:
            return math.inf
        return float(ahead.min() - behind.max())

    def balance(self, f, fall_time: float, rest4: bool = False):
        """
        What the balance term needs, from features f:

        com, com_dot   centre of mass of the robot, forward position and
                       speed;
        wheels         (..., 3, 2) wheel centres of a cluster (d, z);
        lo, hi         the support: the span of the points where wheels of
                       the cluster touch the ground (one point on a single
                       wheel; the nearest wheel when none touches);
        off            how far the capture point, com + fall_time * com_dot,
                       lies outside the support (signed, 0 inside).

        With `rest4` (resting on two wheel pairs is asked for) the
        support also counts the wheel that would land next, the lowest
        one off the ground: a robot on one pair is then not held there,
        and tipping onto the second pair costs nothing.

        With `sample_split` the two clusters may stand differently, and
        the support is the one in the robot's midplane, where its centre
        of mass is: the mean of the two sides' spans (the slice at the
        middle of the area between the wheels on the ground).  Half way
        through a change of stance by turning the clusters opposite ways
        the left one stands on its front wheel and the right one on its
        rear wheel, and the support is the point between them, under the
        hub.  `wheels` are then the left cluster's.
        """
        th, c = f['theta'], f['c']
        # Body frame to world: a rotation by -theta about the axle.
        # Forward is world -X.
        ox, oz = self.com_xz
        com = f['d'] - (ox * np.cos(th) - oz * np.sin(th))
        com_up = ox * np.sin(th) + oz * np.cos(th)
        com_dot = f['d_dot'] + com_up * f['theta_dot']
        if self.split:
            wheels, lo, hi = self._span(f, c + f['psi'], rest4)
            _, lo_r, hi_r = self._span(f, c - f['psi'], rest4)
            lo, hi = 0.5 * (lo + lo_r), 0.5 * (hi + hi_r)
        else:
            wheels, lo, hi = self._span(f, c, rest4)
        cap = com + fall_time * com_dot
        off = cap - np.clip(cap, lo, hi)
        return dict(com=com, com_dot=com_dot, wheels=wheels,
                    lo=lo, hi=hi, off=off)

    def _span(self, f, c, rest4: bool):
        """Wheel centres (..., 3, 2) of a cluster turned by c (cluster
        frame to world), and the span lo, hi of the points where its
        wheels touch the ground (`balance`)."""
        wx, wz = self.wheel_xz[:, 0], self.wheel_xz[:, 1]
        cc, sc = np.cos(c)[..., None], np.sin(c)[..., None]
        wd = f['d'][..., None] - (wx * cc + wz * sc)
        wh = f['z'][..., None] + (-wx * sc + wz * cc)
        # Contact points: the ground under a wheel, or a corner it rests on.
        reach = self.wheel_r + 0.005
        gap = wh - self.ground(wd) - self.wheel_r
        touch = gap <= 0.005
        px = wd
        for dc, zc, side in self.corners:
            on = np.hypot(wd - dc, wh - zc) <= reach
            on &= (wd - dc) * side > 0.0             # else it is on the flat
            px = np.where(on & ~touch, dc, px)
            touch = touch | on
        none = ~touch.any(axis=-1, keepdims=True)
        nearest = gap <= gap.min(axis=-1, keepdims=True) + 1e-12
        touch = np.where(none, nearest, touch)
        if rest4:
            up = np.where(touch, np.inf, gap)
            touch = touch | (up <= up.min(axis=-1, keepdims=True))
        lo = np.where(touch, px, np.inf).min(axis=-1)
        hi = np.where(touch, px, -np.inf).max(axis=-1)
        return np.stack([wd, wh], -1), lo, hi


def torque_limits(config):
    """Largest inputs [u_d, u_t] a planner may ask for: both sides'
    torque, less what is kept for the yaw loop and the left/right hub
    correction (SideSync).  (The third input of `sample_split`, u_s, is
    not planned: Servo gives it, within one side's hub torque.)"""
    m = config.mpc
    return np.array([2.0 * config.motor.max_torque * (1.0 - m.yaw_reserve),
                     2.0 * m.triplet_torque_max * (1.0 - m.leg_reserve)])


class SideSync:
    """
    Keeps the two sides together under a planner that commands them
    equally: the controller's own yaw PI (differential drive torque) and
    left/right hub PD (control_mpc.py), as actuator controls to add to
    PlannerModel.controls.
    """

    def __init__(self, pm: PlannerModel, config):
        m = pm.model

        def act(name):
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)

        self.pm = pm
        self.kp_yaw = config.control.yaw_damping_k
        self.ki_yaw = config.mpc.yaw_ki
        self.kp_leg = config.mpc.leg_kp
        self.kd_leg = config.mpc.leg_kd
        self.lim = 0.5 * config.motor.max_torque / max(self.ki_yaw, 1e-9)
        self.i_wz = 1 + m.nq + 5
        # A unit of yaw correction: taken from the left drive motor, given
        # to the right one (each with its hub reaction, as robot.py applies
        # a drive torque); a unit of hub correction: left plus, right minus.
        self.yaw_vec = np.zeros(m.nu)
        self.leg_vec = np.zeros(m.nu)
        for side, sgn in (('l', 1.0), ('r', -1.0)):
            self.yaw_vec[act(f'motor_{side}_triplet')] = sgn
            for k in (1, 2, 3):
                self.yaw_vec[act(f'motor_{side}_wheel_{k}')] = sgn / 3.0
            self.leg_vec[act(f'motor_{side}_triplet')] = sgn
        self._int = 0.0
        self.apart = 0.0               # largest left/right hub difference seen

    def reset(self):
        self._int = 0.0
        self.apart = 0.0

    def corrections(self, state, T: float, yaw_rate_setpoint: float = 0.0):
        """(yaw, leg): the drive torque to take from the left side and give
        to the right, and the hub torque to add left and take right."""
        pm = self.pm
        err = -float(state[self.i_wz]) - yaw_rate_setpoint
        self._int = float(np.clip(self._int + err * T, -self.lim, self.lim))
        yaw = self.kp_yaw * err + self.ki_yaw * self._int
        diff = 0.5 * (state[pm.i_phi[0]] - state[pm.i_phi[1]])
        rate = 0.5 * (state[pm.i_phid[0]] - state[pm.i_phid[1]])
        self.apart = max(self.apart, abs(2.0 * float(diff)))
        leg = -self.kp_leg * diff - self.kd_leg * rate
        return float(yaw), float(leg)

    def controls(self, state, T: float):
        yaw, leg = self.corrections(state, T)
        return yaw * self.yaw_vec + leg * self.leg_vec


# ============================================================================
# Cost: a goal and a balance term
# ============================================================================

class SampledCost:
    """What the costs share: the weights, the smooth absolute value, the
    terms that do not depend on the goal, and the score of a rollout (the
    mean of its running cost, its last step once more, input smoothness,
    and a penalty for a fall).
    A subclass gives `terms(states, u)`."""

    def __init__(self, pm: PlannerModel, config):
        m = config.mpc
        self.pm = pm
        self.stand = config.robot.wheel_radius + config.robot.triplet_radius
        # Resting on two wheel pairs the hub is half a cluster radius lower.
        self.drop_4wd = 0.5 * config.robot.triplet_radius
        self.fall_time = m.sample_fall_time
        self.p = m.sample_smooth
        self.w_goal = m.sample_w_goal
        self.w_height = m.sample_w_height
        self.w_balance = m.sample_w_balance
        self.w_upright = m.sample_w_upright
        self.p_upright = m.sample_upright_smooth
        self.w_vel = m.sample_w_vel
        self.w_spin = m.sample_w_spin
        self.goal_com = m.sample_goal_com
        self.w_u = np.array(list(m.sample_w_u)
                            + ([m.sample_w_u_split] if pm.split else []))
        self.w_du = m.sample_w_du
        self.w_terminal = 0.0          # DriveCost sets it
        self.w_stance = 0.0            # extra weight of the hub height at a
                                       # rollout's end (the sampling
                                       # controller sets it while a change
                                       # of stance is pending on open floor)
        self.tilt_limit = m.sample_tilt_limit
        self.u_prev = None             # torques being applied (the sampling
                                       # controller sets it, if asked to)

    def _abs(self, x, p=None):
        p = self.p if p is None else p
        return np.sqrt(x * x + p * p) - p

    def _posture(self, f, b, u):
        """The terms every task has: balance, body tilt, cluster spin and
        torque."""
        # Body tilt: quadratic, or (`sample_upright_smooth`) a smooth
        # absolute value, steep near upright and no steeper in a climb.
        tilt = self._abs(f['theta'], self.p_upright) if self.p_upright > 0.0 \
            else f['theta'] ** 2
        return dict(balance=self.w_balance * self._abs(b['off']),
                    upright=self.w_upright * tilt,
                    spin=self.w_spin * f['c_dot'] ** 2,
                    effort=(u ** 2) @ self.w_u)

    def __call__(self, states, u):
        t, f = self.terms(states, u)
        run = sum(t.values())
        du = np.diff(u, axis=1)
        smooth = self.w_du * ((du ** 2) @ self.w_u).mean(axis=1) / self.pm.dt
        if self.u_prev is not None:
            # A plan's first torques also count as a change, from the
            # torques being applied: without this nothing ties one plan to
            # the last, and the torques jump at every replan.
            first = (u[:, 0] - self.u_prev) ** 2
            smooth = smooth + self.w_du * (first @ self.w_u) \
                / (u.shape[1] * self.pm.dt)
        fallen = (np.abs(f['theta']) > self.tilt_limit).any(axis=1)
        # Where a rollout ends counts once more, `w_terminal` times: the
        # horizon is short, and a plan that ends badly placed is worse
        # than its mean says.
        total = run.mean(axis=1) + self.w_terminal * run[:, -1] + smooth
        if self.w_stance:
            # A stance still wrong when the rollout ends will go on
            # costing; the tilt and the speed a change of stance ends with
            # will not, the feedback takes them out.  Counted alike, a
            # change of stance from rest costs twice what staying does.
            total = total + self.w_stance * t['height'][:, -1]
        return total + 1e3 * fallen


class ReachCost(SampledCost):
    """
    Cost of a step, or of a staircase, with no path in it (as MuJoCo MPC
    writes its tasks): a goal and a balance term, and the sampler finds the
    motion.

      goal      the centre of mass over a point beyond the edge, the hub at
                a standing height above that level;
      balance   the capture point (centre of mass, extrapolated by the fall
                time) over the support (PlannerModel.balance);
      and small costs on body tilt, speed, cluster spin and torque.

    Distances are costed with a smooth absolute value, sqrt(x^2 + p^2) - p:
    far from the goal the pull stays the same instead of growing.

    The goal is on the first level ahead that is long enough to rest on two
    wheel pairs (`sample_tread_long`), `sample_goal_past` beyond its edge.
    Shorter treads on the way get no goal: the robot goes through a
    staircase without stopping.  (Goals on the treads, standing on one
    wheel pair, were tried: the robot parks astride a step instead.)
    """

    name = 'REACH'

    def __init__(self, pm: PlannerModel, config, state0):
        super().__init__(pm, config)
        m = config.mpc
        d0 = float(pm.features(state0)['d'])
        # The edges ahead: every riser or drop not yet behind the hub.
        edges = [(a0, z1) for (a0, z0), (a1, z1)
                 in zip(pm.profile[:-1], pm.profile[1:])
                 if a1 - a0 < 1e-9 and a0 > d0 - 0.05]
        for k, (a0, z1) in enumerate(edges):
            room = edges[k + 1][0] - a0 if k + 1 < len(edges) else math.inf
            if room >= m.sample_tread_long:
                break
        else:
            raise ValueError('no level ahead of the robot is long enough '
                             'to rest on')
        self.steps = k + 1             # edges to cross on the way
        self.d_edge, self.level = a0, z1
        self.d_goal = a0 + m.sample_goal_past
        self.z_2wd = z1 + self.stand
        self.z_goal = self.z_2wd - (self.drop_4wd if m.sample_goal_4wd else 0.0)
        self._rest = 0.0

    @property
    def done(self) -> bool:
        return self._rest >= 0.2

    def stance(self, f):
        """'2WD' or '4WD' when the hub is at a standing height above the
        goal's level, else None."""
        if abs(f['z'] - self.z_2wd) < 0.015:
            return '2WD'
        if abs(f['z'] - (self.z_2wd - self.drop_4wd)) < 0.015:
            return '4WD'
        return None

    def advance(self, state, T: float):
        """Count the time the robot has been at rest at the goal."""
        f = self.pm.features(state)
        at_rest = (self.stance(f) is not None and abs(f['d'] - self.d_goal) < 0.25
                   and abs(f['theta']) < 0.12 and abs(f['d_dot']) < 0.08
                   and abs(f['theta_dot']) < 0.4)
        self._rest = self._rest + T if at_rest else 0.0

    def terms(self, states, u):
        """The cost terms of each rollout step, by name (for traces)."""
        f = self.pm.features(states)
        b = self.pm.balance(f, self.fall_time)
        ahead = b['com'] if self.goal_com else f['d']
        return dict(goal=self.w_goal * self._abs(ahead - self.d_goal),
                    height=self.w_height * self._abs(f['z'] - self.z_goal),
                    vel=self.w_vel * b['com_dot'] ** 2,
                    **self._posture(f, b, u)), f


class DriveCost(SampledCost):
    """
    Cost of driving, on any terrain the planner model holds: the same
    terms as ReachCost, with a goal that whoever commands the robot keeps
    moving (`set`), instead of one fixed beyond an edge.

      goal      the centre of mass at a target point, which moves at
                `v_ref` over the horizon;
      height    the hub at the standing height of the stance asked for
                (on one wheel pair or resting on two) above the level the
                target is on.  Risers and drops count from the target's
                position, slopes from the robot's own: with the target
                beyond a riser the hub is pulled up to the next level
                before the robot is there, and a ramp pulls nothing;
      vel       the centre of mass at the target's speed;
      and balance, body tilt, cluster spin and torque as in ReachCost.

    The landscape at any instant is a bowl around the target; what would
    be a wall in it (a riser too tall, the end of a top tread) is kept out
    by not letting the target go there (`limits`).
    """

    name = 'DRIVE'

    def __init__(self, pm: PlannerModel, config):
        super().__init__(pm, config)
        self.w_terminal = float(config.mpc.sample_w_terminal)
        self.rest4 = bool(config.mpc.sample_rest4)
        self.target = 0.0
        self.v_ref = 0.0
        self.four_wd = True
        self.limits = (-math.inf, math.inf)

    def set(self, target: float, v_ref: float, four_wd: bool,
            limits=(-math.inf, math.inf)):
        self.target, self.v_ref = float(target), float(v_ref)
        self.four_wd = bool(four_wd)
        self.limits = limits

    def residuals(self, states, tau):
        """The state terms as residuals (..., 6), for states (..., nstate)
        reached `tau` seconds into a rollout: the cost of a state is the
        sum of w * norm(r) over `norms()` (controllers/ilqg.py takes its
        derivatives from this; `terms` is what a rollout is scored
        with)."""
        pm = self.pm
        f = pm.features(states)
        b = pm.balance(f, self.fall_time, self.four_wd and self.rest4)
        goal = np.clip(self.target + self.v_ref * np.asarray(tau), *self.limits)
        ahead = b['com'] if self.goal_com else f['d']
        z_ref = (pm.ground(f['d']) - pm.stepped(f['d']) + pm.stepped(goal)
                 + self.stand - (self.drop_4wd if self.four_wd else 0.0))
        return np.stack([ahead - goal, f['z'] - z_ref,
                         b['com_dot'] - self.v_ref, b['off'], f['theta'],
                         f['c_dot']], axis=-1)

    def norms(self):
        """(weight, p) of each residual: p None for a square, else the
        smooth absolute value that turns linear at p."""
        up = self.p_upright if self.p_upright > 0.0 else None
        return [(self.w_goal, self.p), (self.w_height, self.p),
                (self.w_vel, None), (self.w_balance, self.p),
                (self.w_upright, up), (self.w_spin, None)]

    def terms(self, states, u):
        pm = self.pm
        f = pm.features(states)
        b = pm.balance(f, self.fall_time, self.four_wd and self.rest4)
        tau = (np.arange(states.shape[-2]) + 1.0) * pm.dt
        goal = np.clip(self.target + self.v_ref * tau, *self.limits)
        ahead = b['com'] if self.goal_com else f['d']
        z_ref = (pm.ground(f['d']) - pm.stepped(f['d']) + pm.stepped(goal)
                 + self.stand - (self.drop_4wd if self.four_wd else 0.0))
        return dict(goal=self.w_goal * self._abs(ahead - goal),
                    height=self.w_height * self._abs(f['z'] - z_ref),
                    vel=self.w_vel * (b['com_dot'] - self.v_ref) ** 2,
                    **self._posture(f, b, u)), f


# ============================================================================
# Feedback inside a plan
# ============================================================================

class Servo:
    """
    The feedback that runs inside every rollout and, the same, on the
    robot between two plans.  With it the sampler plans

      a = [u_ff, phi_ref]   a drive torque and a hub angle,

    and the torques are

      u_d = u_ff + k_b * off      off: how far the capture point lies
                                  outside the support (PlannerModel.balance)
      u_t = kp * (phi_ref - phi) - kd * phi_dot

    and with `sample_split`, where there is a third setpoint psi_ref
    (half the left/right hub difference, from `split_ramp`),

      u_s = kp_s * (psi_ref - psi) - kd_s * psi_dot

    cut so that neither side's hub torque, u_t / 2 + u_s or u_t / 2 - u_s,
    passes `triplet_torque_max`.  Its rate gain is low: standing on one
    wheel pair the two clusters turn against each other with only their
    own inertia, and with torques held for 10 ms a gain of 1 Nm s/rad
    makes them chatter at the torque limit (0.3 does not).

    The balance term is zero whenever the capture point is over the span
    between the wheels on the ground (resting on two wheel pairs, astride
    a step), and on one wheel pair, where the support is a point, it is
    the usual balancing law (k_b * l on the lean, k_b * T * l on its
    rate, k_b * T_v on the speed of the base).  The one thing it is told
    is `rest4`: while resting on two pairs is asked for, the support
    reaches to the wheel that would land next, so the law does not hold
    the robot up on one pair.
    Its capture point extrapolates the base's own speed by a shorter time
    (`sample_fb_lead_v`) than the body's rotation: with the full fall time
    on both, the wheels chase their own speed and the robot falls within
    half a second.  The hub term is a position servo, as MuJoCo MPC's
    robots have on their joints: the cluster holds its angle between
    plans instead of following torque noise.

    The torques are held for `period`; a rollout is cut into pieces of
    that length (PredictiveSampler), so a plan predicts what the robot
    will do with the same feedback.
    """

    def __init__(self, pm: PlannerModel, config, u_max):
        m = config.mpc
        self.pm = pm
        self.k_b = float(m.sample_fb_balance)
        self.kp = float(m.sample_fb_hub_kp)
        self.kd = float(m.sample_fb_hub_kd)
        self.fall_time = float(m.sample_fall_time)
        self.lead_v = float(m.sample_fb_lead_v)
        self.steps = max(1, int(round(m.sample_fb_period / pm.dt)))
        self.period = self.steps * pm.dt
        self.u_max = np.asarray(u_max, float)
        self.kp_s = float(m.sample_fb_split_kp)
        self.kd_s = float(m.sample_fb_split_kd)
        self.side_max = float(m.triplet_torque_max)
        self.rest4 = False             # the support of PlannerModel.balance

    def torques(self, states, a):
        """Inputs (..., pm.nu) for states (..., nstate) and setpoints a
        (..., pm.nu)."""
        f = self.pm.features(states)
        b = self.pm.balance(f, self.fall_time, self.rest4)
        cap = (b['com'] + self.fall_time * (b['com_dot'] - f['d_dot'])
               + self.lead_v * f['d_dot'])
        off = cap - np.clip(cap, b['lo'], b['hi'])
        u = np.stack([a[..., 0] + self.k_b * off,
                      self.kp * (a[..., 1] - f['phi']) - self.kd * f['phi_dot']],
                     axis=-1)
        u = np.clip(u, -self.u_max, self.u_max)
        if not self.pm.split:
            return u
        u_s = self.split_torque(f, a[..., 2], u[..., 1])
        return np.concatenate([u, u_s[..., None]], axis=-1)

    def split_torque(self, f, psi_ref, u_t):
        """u_s for features f, the setpoint psi_ref and the hub torque
        u_t it shares each side's motor with."""
        room = self.side_max - 0.5 * np.abs(u_t)
        return np.clip(self.kp_s * (psi_ref - f['psi'])
                       - self.kd_s * f['psi_dot'], -room, room)


SRC_PLAN, SRC_LAW = 0, 4    # who drives, with `mpc.sample_nominal = 'on'`
                            # (1 to 3 are the iLQG polish's, ilqg.py)


class NominalLaw:
    """
    The linear law the MPC (control_mpc.py) reduces to on level ground
    while none of its limits is active: the same planar model
    (mpc_plant.PlanarPlant), the same weights (`q_diag`, `r_diag`, and
    the penalty `rd_diag` on the change of the inputs), solved once for
    an endless horizon.  With the MPC's state

      z = [s, s_dot, theta, theta_dot, lam, lam_dot]

    (s the grounded wheel's position, lam the leg angle from it to the
    hub; resting on two wheel pairs the leg is locked and the last two
    are left out) the inputs change by

      u - u_last = -K_z (z - z_ref) - K_u (u_last - u_eq)

    every `sample_fb_period`.  It is deterministic and smooth, which the
    sampler's plans are not; it knows nothing of edges or of a change of
    stance.  One gain for each stance, picked by where the clusters
    stand (`four_wd`).
    """

    def __init__(self, pm: PlannerModel, config, u_max, period: float):
        from scipy import linalg as la
        from .mpc_plant import (ContactMode, PlanarPlant, PlantParams,
                                discretize)
        m = config.mpc
        self.pm = pm
        self.u_max = np.asarray(u_max, float)[:2]
        self.R_c = float(config.robot.triplet_radius)
        params = PlantParams.from_config(config)
        plant = PlanarPlant(params)
        # The MPC's weights are per stage of `dt_pred`; per period of this
        # law the penalty on a change of input grows with the square of
        # the ratio (the same rate of change is a smaller step).
        ratio = float(m.dt_pred) / period
        Q = np.diag(np.asarray(m.q_diag, float))
        R = np.diag(np.asarray(m.r_diag, float))
        Rd = np.diag(np.asarray(m.rd_diag, float)) * ratio ** 2
        self.lam_ref = float(plant.equilibrium_leg_angle(0.0))
        self.tip = float(m.tipping_safety) * params.tipping_torque
        self.kappa = params.z_w4 / params.r
        self.K, self.u_eq = {}, {}
        for four, mode, idx, lam0 in (
                (True, ContactMode.FOUR_WD, [0, 1, 2, 3], 0.0),
                (False, ContactMode.SINGLE_CONTACT, list(range(6)),
                 self.lam_ref)):
            A, B, c = plant.linearize(mode, lam0, 0.0)
            Ad, Bd, cd = discretize(A, B, c, period)
            n = len(idx)
            A_r, B_r = Ad[np.ix_(idx, idx)], Bd[idx, :]
            # The input that holds the reference still.
            z_ref = np.zeros(6)
            z_ref[4] = lam0
            rows = [i for i in (1, 3, 5) if i in idx]
            rhs = (z_ref - Ad @ z_ref - cd)[rows]
            u_eq, *_ = np.linalg.lstsq(Bd[rows, :], rhs, rcond=None)
            # State [z, u_last], input the change of u.
            Aa = np.block([[A_r, B_r], [np.zeros((2, n)), np.eye(2)]])
            Ba = np.vstack([B_r, np.eye(2)])
            Qa = np.block([[Q[np.ix_(idx, idx)], np.zeros((n, 2))],
                           [np.zeros((2, n)), R]])
            Sa = np.vstack([np.zeros((n, 2)), R])
            Ra = R + Rd
            P = la.solve_discrete_are(Aa, Ba, Qa, Ra, s=Sa)
            K = np.linalg.solve(Ra + Ba.T @ P @ Ba, Ba.T @ P @ Aa + Sa.T)
            Kz = np.zeros((2, 6))
            Kz[:, idx] = K[:, :n]
            self.K[four] = (Kz, K[:, n:])
            self.u_eq[four] = u_eq
        self.goal = 0.0                # where s is asked to be now
        self.v = 0.0                   # and how fast that moves

    def leg(self, f):
        """The leg angle and its rate from features f: the mean of the two
        sides', each from its own cluster (after a split move the two
        stand 120 deg apart, which is the same stance).  Sides read more
        than 90 deg apart straddle the wrap at the tie of two wheel
        pairs, a few degrees apart; their mean is taken round it, as the
        MPC does."""
        third = 2.0 * math.pi / 3.0

        def wrap(x):
            return (x + math.pi / 3.0) % third - math.pi / 3.0
        lam_l = -wrap(f['c'] + f['psi'] + math.pi / 3.0)
        lam_r = -wrap(f['c'] - f['psi'] + math.pi / 3.0)
        lam = np.where(np.abs(lam_l - lam_r) > 0.5 * math.pi,
                       lam_l + 0.5 * wrap(lam_r - lam_l),
                       0.5 * (lam_l + lam_r))
        return lam, -f['c_dot']

    def stance(self, state) -> bool:
        """True where the clusters stand nearer to resting on two wheel
        pairs than to standing on one."""
        lam, _ = self.leg(self.pm.features(state))
        return abs(float(lam)) > math.pi / 6.0

    def torques(self, states, u_last, four_wd: bool, tau=0.0):
        """Inputs (..., 2) for states (..., nstate), the inputs applied
        before (..., 2), `tau` seconds after the reference was set."""
        f = self.pm.features(states)
        if four_wd:
            lam = lam_dot = np.zeros_like(f['d'])
            lam_ref = 0.0
        else:
            lam, lam_dot = self.leg(f)
            lam_ref = self.lam_ref
        s = f['d'] - self.R_c * np.sin(lam)
        s_dot = f['d_dot'] - self.R_c * np.cos(lam) * lam_dot
        z = np.stack([s - (self.goal + self.v * tau), s_dot - self.v,
                      f['theta'], f['theta_dot'], lam - lam_ref, lam_dot],
                     axis=-1)
        Kz, Ku = self.K[four_wd]
        u_eq = self.u_eq[four_wd]
        u_last = np.asarray(u_last, float)[..., :2]
        u = u_last - z @ Kz.T - (u_last - u_eq) @ Ku.T
        u = np.clip(u, -self.u_max, self.u_max)
        if four_wd:
            # What the two ground contacts can react (the MPC's tipping row).
            lim = self.tip - self.kappa * np.abs(u[..., 0])
            u[..., 1] = np.clip(u[..., 1], -np.maximum(lim, 0.0),
                                np.maximum(lim, 0.0))
        return u


# ============================================================================
# Predictive sampling
# ============================================================================

class PredictiveSampler:
    """Spline plan improved by sampled rollouts of the planner model.

    Without `feedback` the plan is the two torques [u_d, u_t] and a
    rollout is open-loop.  With it the plan is the setpoints of Servo and
    every rollout runs that feedback (`self.servo`).  The third setpoint
    of `sample_split` is not part of the plan: `plan` is given it for the
    horizon, and with it the one candidate that starts a split move."""

    def __init__(self, pm: PlannerModel, config, seed: int | None = None,
                 feedback: bool = False):
        m = config.mpc
        self.pm = pm
        self.nu = pm.nu
        if pm.split and not feedback:
            raise ValueError('mpc.sample_split needs mpc.sample_feedback')
        self.N = int(m.sample_count)
        # Closed-loop rollouts stay meaningful longer than open-loop ones.
        self.horizon = float(m.sample_fb_horizon if feedback
                             else m.sample_horizon)
        self.K = int(m.sample_knots)
        self.n = int(round(self.horizon / pm.dt))
        self.tau = np.linspace(0.0, self.horizon, self.K)      # knot times
        self.t_steps = np.arange(self.n) * pm.dt
        self.sigma = np.array(m.sample_noise, float)
        self.u_max = torque_limits(config)
        u_d = self.u_max[0]
        self.servo = Servo(pm, config, self.u_max) if feedback else None
        self.primitives = bool(m.sample_primitives) and feedback
        self.offer = True              # the fixed candidates (the controller
                                       # withdraws them between stance changes)
        self.anchored = False          # the swings are one move, anchored when
                                       # first offered (the controller asks
                                       # for it; see `_anchored`)
        self._anchor = None            # (time, hub angle) it started from
        self.hub_swing = float(m.sample_prim_hub)
        self.windup = float(m.sample_prim_windup)
        # With the feedback the candidates are drawn at several widths and
        # some on one setpoint only: at full width on both, no candidate
        # can make a small correction without also disturbing the rest.
        ladder = list(m.sample_fb_ladder) if feedback else []
        self.ladder = self.mask = None
        if ladder:
            i = np.arange(self.N)
            self.ladder = np.array(ladder, float)[i % len(ladder)]
            which = (i // len(ladder)) % 3       # both, drive only, hub only
            self.mask = np.stack([which != 2, which != 1], axis=1).astype(float)
        self.scale = 1.0               # on the noise (see the controller)
        # `mpc.sample_nominal = 'on'` (set by the controller): one
        # candidate is NominalLaw for the whole horizon, and it drives
        # unless the best plan is cheaper by more than the margin.
        self.law = None
        self.law_margin = float(m.sample_nominal_margin)
        self.law_floor = float(m.sample_nominal_floor)
        self.law_ok = True             # the law may drive (the controller
                                       # withholds it during a split move)
        self.law_four = True           # the stance its gain is for
        self.u_now = np.zeros(2)       # the inputs applied at the replan
        self._law_row = None           # its row in the rollouts under way
        if feedback:
            # The plan is [u_ff, phi_ref]: the hub angle has no bound.
            self.sigma = np.array(m.sample_fb_noise, float)
            self.a_max = np.array([u_d, np.inf])
        else:
            self.a_max = self.u_max
        threads = m.sample_threads or (
            1 if os.environ.get('OMP_NUM_THREADS') == '1'
            else max(1, (os.cpu_count() or 2) - 1))
        self.datas = [mujoco.MjData(pm.model) for _ in range(threads)]
        self.pool = rollout.Rollout(nthread=threads if threads > 1 else 0)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.P = np.zeros((self.K, NU))    # knot values of the plan
        self.want_split = False            # the last plan's best starts a
                                           # split move
        self.t0 = 0.0                      # time of the plan's first knot
        self.on_law = False                # the law drives, not the plan
        self.law_cost = float('nan')       # its rollout's cost
        self.plan_cost = float('nan')      # and the best plan's
        self.best_cost = float('nan')
        self.last_ms = 0.0
        self.plans = 0
        self.total_ms = 0.0
        self._anchor = None

    def close(self):
        self.pool.close()

    def get_state(self) -> dict:
        """What a replan depends on besides its arguments: the carried
        plan and the noise generator (tools/label_noise.py asks for the
        same plan several times)."""
        return dict(P=self.P.copy(), t0=self.t0, plans=self.plans,
                    best_cost=self.best_cost, scale=self.scale,
                    on_law=self.on_law,
                    rng=self.rng.bit_generator.state)

    def set_state(self, st: dict) -> None:
        self.P = st['P'].copy()
        self.t0, self.plans = st['t0'], st['plans']
        self.best_cost, self.scale = st['best_cost'], st['scale']
        self.on_law = st.get('on_law', False)
        self.rng.bit_generator.state = st['rng']

    def _spline(self, P, t):
        """Plan P (..., K, NU) at times t (linear, held past the last knot)."""
        t = np.clip(np.atleast_1d(t), 0.0, self.horizon)
        k = np.clip(np.searchsorted(self.tau, t, side='right') - 1, 0, self.K - 2)
        a = ((t - self.tau[k]) / (self.tau[k + 1] - self.tau[k]))[:, None]
        return P[..., k, :] * (1.0 - a) + P[..., k + 1, :] * a

    def action(self, t: float):
        """The plan at time t: torques, or with feedback the setpoints."""
        return self._spline(self.P, t - self.t0)[0]

    def rollouts(self, state, cand):
        """Roll the candidate plans cand (N, K, NU) out from `state`;
        returns the states (N, n, nstate) and the torques applied
        (N, n, NU)."""
        return self.roll(state, self._spline(cand, self.t_steps))

    def roll(self, state, a, adjust=None):
        """Roll plans given per simulator step, a (N, n, NU), out from
        `state`.  With the feedback, `adjust(j, x, u_last)` may change
        the setpoints of the piece that starts at step j from the states x
        (N, nstate) reached and the torques (N, NU) of the piece before
        (None at the start) (controllers/ilqg.py: its line search); the
        setpoints used are then also returned, one row per piece."""
        pm = self.pm
        x0 = np.tile(state, (len(a), 1))
        if self.servo is None:
            states, _ = self.pool.rollout(pm.model, self.datas, x0,
                                          pm.controls(a))
            return states, a
        # Closed loop: the feedback acts at the start of every piece, on
        # the state the rollout has reached, and its torques are held.
        states = np.empty((len(a), self.n, pm.nstate))
        u = np.empty((len(a), self.n, self.nu))
        used = []
        uj = None
        for j in range(0, self.n, self.servo.steps):
            k = min(self.servo.steps, self.n - j)
            aj = a[:, j]
            if adjust is not None:
                aj = np.clip(aj + adjust(j, x0, uj), -self.a_max, self.a_max)
                used.append(aj)
            u_last = uj
            uj = self.servo.torques(x0, aj)
            if self._law_row is not None:
                # This row is the linear law, not the plan's feedback.
                r = self._law_row
                ul = self.law.torques(
                    x0[r], self.u_now if u_last is None else u_last[r, :2],
                    self.law_four, tau=j * pm.dt)
                uj[r, :2] = ul
                if pm.split:
                    uj[r, 2] = self.servo.split_torque(
                        pm.features(x0[r]), aj[r, 2], ul[1])
            piece, _ = self.pool.rollout(
                pm.model, self.datas, x0,
                np.repeat(pm.controls(uj)[:, None, :], k, axis=1))
            states[:, j:j + k] = piece
            u[:, j:j + k] = uj[:, None, :]
            x0 = piece[:, -1]
        if adjust is not None:
            return states, u, np.stack(used, axis=1)
        return states, u

    def _fixed(self, state):
        """Plans tried at a replan whatever the noise draws (K, NU each;
        with the feedback only).  Gaussian noise around the last plan
        seldom proposes the large coordinated move that takes the robot
        out of a stance it is comfortable in; these do:

          let go     no drive torque, the hub held where it is: plain
                     balancing;
          swing      the move that changes stance on level ground: the
                     hub turned back by `sample_prim_windup` at the first
                     knot, on by `sample_prim_hub` at the second, and
                     held, each way, the drive torque of the plan kept.
                     Resting on two wheel pairs the first part leans the
                     body over one pair, and the swing then turns the
                     cluster up under it;
          push       the plan with more drive torque, each way.

        (With `sample_split` there is one more, which `plan` adds: the
        plan itself with a split move started now.)
        """
        phi = float(self.pm.features(state)['phi'])
        out = [np.tile([0.0, phi], (self.K, 1))]
        for sgn in (-1.0, 1.0):
            turn = np.full(self.K, sgn * self.hub_swing)
            turn[0], turn[1] = 0.0, -sgn * self.windup
            out.append(np.stack([self.P[:, 0], phi + turn], axis=1))
        for sgn in (-1.0, 1.0):
            out.append(self.P + [sgn * 0.3 * self.u_max[0], 0.0])
        return np.array(out)

    def _anchored(self, t: float, state):
        """The two swings of `_fixed` as one move each, started when first
        offered: (2, n) hub setpoints for every step of a rollout from
        time t, and the same at the knots (2, K).

        `_fixed` starts a swing from the hub angle of the moment at every
        replan.  Its wind-up takes half the horizon, so a swing started
        anew every 10 ms never gets past the wind-up: the body leans
        further and further and the cluster does not turn.  Here the move
        is fixed when it is first offered and later replans are offered
        the rest of it, step by step (a 3-knot spline cannot hold a
        wind-up that is partly done).  When its time is up and the stance
        is still wrong, it starts again."""
        if self._anchor is None or t - self._anchor[0] > self.horizon + 0.2:
            self._anchor = (t, float(self.pm.features(state)['phi']))
        t0, phi0 = self._anchor
        when = [0.0, self.tau[1], self.tau[2]]

        def move(tt, sgn):
            return phi0 + sgn * np.interp(
                tt, when, [0.0, -self.windup, self.hub_swing])
        steps = np.array([move(self.t_steps + (t - t0), sgn)
                          for sgn in (-1.0, 1.0)])
        knots = np.array([move(self.tau + (t - t0), sgn)
                          for sgn in (-1.0, 1.0)])
        return steps, knots

    def plan(self, t: float, state, cost, iterations: int = 1,
             split=None) -> float:
        """Replan from `state` at time t; returns the best rollout's cost.

        With `sample_split`, `split` is (now, start): the third setpoint
        at every step of the horizon as it stands (`split_ramp`), and the
        same with a split move started at t, or None when one is not on
        offer.  One candidate, the plan itself, is rolled out with
        `start`; `self.want_split` says whether it came out best.  The
        sampler does not start the move: whoever drives does, and the
        next plan is then given it in `now`."""
        tic = time.perf_counter()
        state = np.asarray(state, float)
        if self.pm.split and split is None:
            raise ValueError('with mpc.sample_split a plan needs the split '
                             'setpoints (`split`); set it false to run the '
                             'sampler alone')
        if self.servo is not None and self.plans == 0:
            # Start holding the hub where it is.
            self.P[:, 1] = float(self.pm.features(state)['phi'])
        # Shift the plan so that its first knot is now.
        self.P = self._spline(self.P, self.tau + (t - self.t0))
        self.t0 = t
        for _ in range(iterations):
            noise = self.rng.standard_normal((self.N, self.K, NU)) \
                * (self.sigma * self.scale)
            if self.ladder is not None:
                noise *= self.ladder[:, None, None] * self.mask[:, None, :]
            else:
                noise[1::4] *= 2.0                       # some wide ones
            noise[0] = 0.0                               # the plan itself
            cand = self.P + noise
            swings = None
            if self.primitives and self.offer:
                fixed = self._fixed(state)
                cand[1:1 + len(fixed)] = fixed
                if self.anchored:
                    swings, knots = self._anchored(t, state)
                    cand[2:4, :, 1] = knots       # the swings' two rows
            else:
                self._anchor = None
            go = None
            if split is not None and split[1] is not None:
                go = self.N - 1                   # the plan itself, started
                cand[go] = self.P
            row = None
            if self.law is not None:
                row = self.N - 2                  # the linear law
                cand[row] = self.P                # (its setpoints are not used)
            cand = np.clip(cand, -self.a_max, self.a_max)
            a = self._spline(cand, self.t_steps)
            if swings is not None:
                a[2:4, :, 1] = swings
            if split is not None:
                third = np.tile(split[0], (self.N, 1))
                if go is not None:
                    third[go] = split[1]
                a = np.concatenate([a, third[..., None]], axis=-1)
            self._law_row = row
            try:
                states, u = self.roll(state, a)
            finally:
                self._law_row = None
            costs = cost(states, u)
            if row is not None:
                self.law_cost = float(costs[row])
                costs = costs.copy()
                costs[row] = np.inf               # the plan is the best plan
            best = int(np.argmin(costs))
            self.P = cand[best]
            self.best_cost = self.plan_cost = float(costs[best])
            self.want_split = go is not None and best == go
            if row is not None:
                # The law drives unless the plan is cheaper by more than
                # the margin; it takes over again at half of that.
                gain = self.law_cost - self.plan_cost
                need = max(self.law_margin * self.law_cost, self.law_floor)
                if not self.law_ok or not np.isfinite(self.law_cost):
                    self.on_law = False
                elif self.on_law:
                    self.on_law = gain <= need
                else:
                    self.on_law = gain <= 0.5 * need
                if self.on_law:
                    self.best_cost = self.law_cost
                    self.want_split = False
                self.src = SRC_LAW if self.on_law else SRC_PLAN
        self.last_ms = (time.perf_counter() - tic) * 1e3
        self.total_ms += self.last_ms
        self.plans += 1
        return self.best_cost
