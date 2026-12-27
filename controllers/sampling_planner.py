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

Nothing inside a rollout is closed-loop; feedback comes from replanning.

Two kinds of cost are here.  ReachCost is written the way MuJoCo MPC
writes its tasks: a goal beyond the edge and a balance term (the capture
point over the support), no path; it is run with a short horizon (0.3 s,
about two fall times of the body).  StepCost and TrackCost are the earlier
attempts, built on the key poses or the path of StepPlanner's static plan
with a 0.8 s horizon; they did not complete a step.

The planner commands both sides equally; SideSync adds the controller's
yaw and left/right hub corrections on top, without which the two clusters
drift apart within a few seconds.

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
from dataclasses import dataclass

import mujoco
import numpy as np
from mujoco import rollout

from terrain import build_scene_xml, terrain_profile

from .mpc_plant import PITCH_SIGN, _2PI_3, _PI_3

NU = 2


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
        self.i_wy = v0 + 4                  # body-frame pitch rate
        self.i_phid = [v0 + int(m.jnt_dofadr[j]) for j in trip]
        # Inputs to actuators, as robot.py applies them: each side's hub
        # motor gets half the hub torque less the reaction of its drive
        # motor, each of the three belt-coupled wheels a third of the
        # drive torque (the simulator's signs).
        self.B = np.zeros((m.nu, NU))
        for name in ('motor_l_triplet', 'motor_r_triplet'):
            self.B[act(name)] = [-0.5, 0.5]
        for side in 'lr':
            for k in (1, 2, 3):
                self.B[act(f'motor_{side}_wheel_{k}')] = [-0.5 / 3.0, 0.0]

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

    def controls(self, u):
        """Actuator controls (..., nu) for inputs u (..., 2)."""
        return np.asarray(u) @ self.B.T

    def features(self, states):
        """
        Planar quantities from full physics states (..., nstate):
        d (hub forward position), z (hub height), theta, c, and the rates
        d_dot, theta_dot, c_dot.
        """
        s = np.asarray(states)
        w, x, y, zq = (s[..., self.i_quat + k] for k in range(4))
        # Body up-axis in the world; forward is world -X.
        up_x = 2.0 * (x * zq + w * y)
        up_z = 1.0 - 2.0 * (x * x + y * y)
        theta = np.arctan2(-up_x, up_z)
        phi = 0.5 * (s[..., self.i_phi[0]] + s[..., self.i_phi[1]])
        theta_dot = PITCH_SIGN * s[..., self.i_wy]
        phi_dot = 0.5 * (s[..., self.i_phid[0]] + s[..., self.i_phid[1]])
        return dict(d=-s[..., self.i_x], z=s[..., self.i_z], theta=theta,
                    c=phi - theta, d_dot=-s[..., self.i_vx],
                    theta_dot=theta_dot, c_dot=phi_dot - theta_dot)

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

    def balance(self, f, fall_time: float):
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
        """
        th, c = f['theta'], f['c']
        # Body frame to world: a rotation by -theta about the axle; cluster
        # frame to world: by c.  Forward is world -X.
        ox, oz = self.com_xz
        com = f['d'] - (ox * np.cos(th) - oz * np.sin(th))
        com_up = ox * np.sin(th) + oz * np.cos(th)
        com_dot = f['d_dot'] + com_up * f['theta_dot']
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
        lo = np.where(touch, px, np.inf).min(axis=-1)
        hi = np.where(touch, px, -np.inf).max(axis=-1)
        cap = com + fall_time * com_dot
        off = cap - np.clip(cap, lo, hi)
        return dict(com=com, com_dot=com_dot, wheels=np.stack([wd, wh], -1),
                    lo=lo, hi=hi, off=off)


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

    def controls(self, state, T: float):
        pm = self.pm
        yaw_rate = -float(state[self.i_wz])
        self._int = float(np.clip(self._int + yaw_rate * T, -self.lim, self.lim))
        yaw = self.kp_yaw * yaw_rate + self.ki_yaw * self._int
        diff = 0.5 * (state[pm.i_phi[0]] - state[pm.i_phi[1]])
        rate = 0.5 * (state[pm.i_phid[0]] - state[pm.i_phid[1]])
        self.apart = max(self.apart, abs(2.0 * float(diff)))
        leg = -self.kp_leg * diff - self.kd_leg * rate
        return yaw * self.yaw_vec + leg * self.leg_vec


# ============================================================================
# Cost: the key poses of a step, reached in order
# ============================================================================

@dataclass
class Waypoint:
    name: str
    theta: float           # body pitch
    c: float               # cluster rotation
    d: float               # hub forward position
    z: float               # hub height


class StepCost:
    """
    Cost of a step up a riser (h > 0) or down a drop (h < 0).

    'waypoint': the key poses of the statically balanced plan, in order,
    with no timetable: TOUCH (the new wheel B resting on the far level),
    LOADED (the body leaned until the weight is on B), DONE (upright over
    B).  'touch': TOUCH then DONE.  'goal': DONE only, the planner finds
    its own way there.
    """

    def __init__(self, pm: PlannerModel, config, h: float, theta_touch: float,
                 theta_loaded: float, lam_touch: float, wheel_dx: float,
                 state0, kind: str = 'waypoint'):
        m = config.mpc
        self.pm = pm
        self.kind = kind
        R = config.robot.triplet_radius
        f0 = pm.features(state0)
        lam0 = -((f0['c'] + _PI_3 + _PI_3) % _2PI_3 - _PI_3)   # stance leg angle
        d_a = float(f0['d']) - R * math.sin(lam0)               # stance wheel A
        z_a = float(f0['z']) - R * math.cos(lam0)
        c0 = float(f0['c']) + lam0                              # c with A under the hub
        touch = Waypoint('TOUCH', theta_touch, c0 - lam_touch,
                         d_a + R * math.sin(lam_touch),
                         z_a + R * math.cos(lam_touch))
        loaded = Waypoint('LOADED', theta_loaded, touch.c, touch.d, touch.z)
        done = Waypoint('DONE', 0.0, c0 - _2PI_3, d_a + wheel_dx, z_a + h + R)
        self.waypoints = {'waypoint': [touch, loaded, done],
                          'touch': [touch, done], 'goal': [done]}[kind]
        self.index = 0
        self.w_theta = m.sample_w_theta
        self.w_c = m.sample_w_c
        self.w_pos = m.sample_w_pos
        self.w_rate = m.sample_w_rate
        self.w_u = np.array(m.sample_w_u)
        self.w_du = m.sample_w_du
        self.tilt_limit = m.sample_tilt_limit
        self._rest = 0.0

    @property
    def target(self) -> Waypoint:
        return self.waypoints[self.index]

    @property
    def name(self) -> str:
        return self.target.name

    @property
    def done(self) -> bool:
        return self._rest >= 0.2

    def advance(self, state, T: float):
        """Move to the next key pose once the robot is at the current one."""
        f = self.pm.features(state)
        w = self.target
        here = abs(f['d'] - w.d) < 0.02 and abs(f['z'] - w.z) < 0.012
        if w.name == 'TOUCH':
            # B resting on the far level: the cluster at the touch angle
            # with the hub where that puts it, and no longer turning.
            if here and abs(f['c'] - w.c) < 0.06 and abs(f['c_dot']) < 0.5:
                self.index += 1
        elif w.name == 'LOADED':
            # Leaned far enough that B carries the weight, B still down.
            # The pose itself is on the edge of the rear wheel lifting, so
            # it is not waited for exactly.
            if abs(f['z'] - w.z) < 0.015 and abs(f['c'] - w.c) < 0.08 \
                    and f['theta'] > w.theta - 0.12:
                self.index += 1
        else:
            at_rest = (abs(f['c'] - w.c) < 0.12 and abs(f['theta']) < 0.12
                       and abs(f['z'] - w.z) < 0.015
                       and abs(f['d_dot']) < 0.08 and abs(f['theta_dot']) < 0.4)
            self._rest = self._rest + T if at_rest else 0.0

    def __call__(self, states, u):
        """Cost of each rollout: states (N, n, nstate), inputs (N, n, 2)."""
        f = self.pm.features(states)
        w = self.target
        run = (self.w_theta * (f['theta'] - w.theta) ** 2
               + self.w_c * (f['c'] - w.c) ** 2
               + self.w_pos * ((f['d'] - w.d) ** 2 + (f['z'] - w.z) ** 2)
               + (u ** 2) @ self.w_u)
        # Smooth inputs: what the noise adds from one step to the next.
        du = np.diff(u, axis=1)
        smooth = self.w_du * ((du ** 2) @ self.w_u).mean(axis=1) / self.pm.dt
        # Leaving the horizon in motion is paid for at its end.
        end = self.w_rate * (f['d_dot'][:, -1] ** 2
                             + 0.05 * f['theta_dot'][:, -1] ** 2
                             + 0.05 * f['c_dot'][:, -1] ** 2)
        fallen = (np.abs(f['theta']) > self.tilt_limit).any(axis=1)
        return run.mean(axis=1) + smooth + end + 1e3 * fallen


class TrackCost:
    """
    Cost of following the statically balanced step plan (StepPlanner) on
    the full scene: the plan's path in body pitch, cluster rotation and hub
    position, with the plan's own torques as the inputs to stay near.  The
    sampler is then a tracking controller whose prediction has the real
    contacts in it.

    The path is indexed by a clock that stops at the end of each phase
    until the robot is there (wheel landed; weight on it), and a rollout
    never looks past the end of the phase it starts in.
    """

    NAMES = ('SWEEP', 'TRANSFER', 'RISE')

    def __init__(self, pm: PlannerModel, config, plan, state0):
        m = config.mpc
        self.pm = pm
        R = config.robot.triplet_radius
        geo = plan.geometry
        f0 = pm.features(state0)
        lam0 = -((f0['c'] + _PI_3 + _PI_3) % _2PI_3 - _PI_3)
        d_a = float(f0['d']) - R * math.sin(lam0)       # stance wheel A
        z_a = float(f0['z']) - R * math.cos(lam0)
        c0 = float(f0['c']) + lam0
        d_b, z_b = d_a + geo.wheel_dx, z_a + geo.h      # landed wheel B
        t, th, c, d, z, u = [], [], [], [], [], []
        self.t_end = []
        t_base = 0.0
        for k, ph in enumerate(plan.phases):
            lam = ph.z[:, 4]
            if k == 0:                                  # on A
                ck, dk, zk = (c0 - lam, d_a + R * np.sin(lam),
                              z_a + R * np.cos(lam))
            elif k == 1:                                # A and B, locked
                lam_a = lam[0] + _2PI_3
                ck = np.full_like(lam, c0 - lam_a)
                dk = np.full_like(lam, d_a + R * math.sin(lam_a))
                zk = np.full_like(lam, z_a + R * math.cos(lam_a))
            else:                                       # on B
                ck, dk, zk = (c0 - _2PI_3 - lam, d_b + R * np.sin(lam),
                              z_b + R * np.cos(lam))
            t.append(t_base + ph.t)
            th.append(ph.z[:, 2]); c.append(ck); d.append(dk); z.append(zk)
            u.append(ph.u)
            t_base += ph.duration
            self.t_end.append(t_base)
        self.t = np.concatenate(t)
        self.ref = np.column_stack([np.concatenate(th), np.concatenate(c),
                                    np.concatenate(d), np.concatenate(z)])
        self.u_ff = np.vstack(u)
        self.theta_loaded = float(plan.phases[1].theta_end)
        self.index = 0                 # phase
        self.clock = 0.0
        self.w = np.array([m.sample_w_theta, m.sample_w_c,
                           m.sample_w_pos, m.sample_w_pos])
        self.w_rate = m.sample_w_rate
        self.w_u = np.array(m.sample_w_u)
        self.w_du = m.sample_w_du
        self.tilt_limit = m.sample_tilt_limit
        self.lag_tol = m.sample_lag_tolerance
        self._rest = 0.0

    @property
    def name(self) -> str:
        return self.NAMES[self.index]

    @property
    def done(self) -> bool:
        return self._rest >= 0.2

    def _at(self, tau):
        """Reference [theta, c, d, z] and inputs at plan times tau."""
        tau = np.minimum(tau, self.t_end[self.index])
        ref = np.stack([np.interp(tau, self.t, self.ref[:, k])
                        for k in range(4)], axis=-1)
        uff = np.stack([np.interp(tau, self.t, self.u_ff[:, k])
                        for k in range(NU)], axis=-1)
        return ref, uff

    def feedforward(self, times):
        """The plan's inputs at `times` ahead of now (for the first guess)."""
        return self._at(self.clock + np.asarray(times))[1]

    def advance(self, state, T: float):
        f = self.pm.features(state)
        end = self.t_end[self.index]
        # The clock waits while the robot lags the path by more than the
        # tolerance (in the coordinate that leads the phase: the cluster
        # rotation, or the body pitch during the transfer).
        k = 0 if self.index == 1 else 1
        meas = f['theta'] if k == 0 else f['c']
        now = self._at(np.array(self.clock))[0][k]
        goal = self._at(np.array(end))[0][k]
        direction = 1.0 if goal >= now else -1.0
        if direction * (meas - now) >= -self.lag_tol:
            self.clock = min(self.clock + T, end)
        if self.clock < end:
            return
        ref = self._at(np.array(end))[0]
        on_path = abs(f['c'] - ref[1]) < 0.08 and abs(f['z'] - ref[3]) < 0.015
        if self.index == 0:
            if on_path and abs(f['c_dot']) < 0.5:
                self.index = 1
        elif self.index == 1:
            if on_path and f['theta'] > self.theta_loaded - 0.06 \
                    and abs(f['theta_dot']) < 0.5:
                self.index = 2
        else:
            at_rest = (on_path and abs(f['theta']) < 0.12
                       and abs(f['d_dot']) < 0.08 and abs(f['theta_dot']) < 0.4)
            self._rest = self._rest + T if at_rest else 0.0

    def __call__(self, states, u):
        f = self.pm.features(states)
        n = states.shape[1]
        ref, uff = self._at(self.clock + (np.arange(n) + 1) * self.pm.dt)
        err = np.stack([f['theta'], f['c'], f['d'], f['z']], axis=-1) - ref
        run = (err ** 2) @ self.w + ((u - uff) ** 2) @ self.w_u
        du = np.diff(u - uff, axis=1)
        smooth = self.w_du * ((du ** 2) @ self.w_u).mean(axis=1) / self.pm.dt
        end = self.w_rate * (f['d_dot'][:, -1] ** 2
                             + 0.05 * f['theta_dot'][:, -1] ** 2
                             + 0.05 * f['c_dot'][:, -1] ** 2)
        fallen = (np.abs(f['theta']) > self.tilt_limit).any(axis=1)
        return run.mean(axis=1) + smooth + end + 1e3 * fallen


@dataclass
class Goal:
    """One place for the hub to get to (ReachCost)."""
    name: str
    edge: float            # the riser or drop it lies beyond
    level: float           # ground height there
    d: float               # hub forward position
    z: float               # hub height
    z_2wd: float           # hub height standing there on one wheel pair
    tol: float             # how near d counts as there
    final: bool            # the last one: the robot is to come to rest
    steps: int = 1         # edges to cross on the way to it


class ReachCost:
    """
    Cost of a step with no path in it (as MuJoCo MPC writes its tasks): a
    goal and a balance term, and the sampler finds the motion.

      goal      the centre of mass over a point beyond the edge, the hub at
                a standing height above that level;
      balance   the capture point (centre of mass, extrapolated by the fall
                time) over the support (PlannerModel.balance);
      and small costs on body tilt, speed, cluster spin and torque.

    Distances are costed with a smooth absolute value, sqrt(x^2 + p^2) - p:
    far from the goal the pull stays the same instead of growing.

    Every edge ahead of the robot gets a goal, and the goal moves on when
    the robot is at it.  On a level long enough to rest on two wheel pairs
    the goal is `sample_goal_past` beyond the edge and is the last one.  On
    a shorter tread it is the middle of the tread on ONE wheel pair (2WD;
    two do not fit), held for `sample_tread_pause` seconds before the next;
    with `sample_tread_goals` off the treads get no goal and the robot is
    left to go through the staircase to the long level beyond it.
    """

    def __init__(self, pm: PlannerModel, config, state0):
        m = config.mpc
        self.pm = pm
        f0 = pm.features(state0)
        d0 = float(f0['d'])
        stand = config.robot.wheel_radius + config.robot.triplet_radius
        # Resting on two wheel pairs the hub is half a cluster radius lower.
        self.drop_4wd = 0.5 * config.robot.triplet_radius
        # The edges ahead: every riser or drop not yet behind the hub.
        edges = [(a0, z1) for (a0, z0), (a1, z1)
                 in zip(pm.profile[:-1], pm.profile[1:])
                 if a1 - a0 < 1e-9 and a0 > d0 - 0.05]
        if not edges:
            raise ValueError('no riser or drop ahead of the robot')
        self.goals = []
        skipped = 0
        for k, (a0, z1) in enumerate(edges):
            room = edges[k + 1][0] - a0 if k + 1 < len(edges) else math.inf
            if room >= m.sample_tread_long:
                z = z1 + stand - (self.drop_4wd if m.sample_goal_4wd else 0.0)
                self.goals.append(Goal('TOP', a0, z1, a0 + m.sample_goal_past,
                                       z, z1 + stand, 0.25, True, 1 + skipped))
                break
            if not m.sample_tread_goals:
                skipped += 1
                continue
            self.goals.append(Goal(f'TREAD{k + 1}', a0, z1, a0 + 0.5 * room,
                                   z1 + stand, z1 + stand,
                                   max(0.03, 0.5 * room - 0.04), False))
        if not self.goals:
            raise ValueError('no level ahead is long enough to rest on')
        self.goals[-1].final = True
        if len(self.goals) == 1:
            self.goals[0].name = 'REACH'
        self.pause = m.sample_tread_pause
        self.index = 0
        self.fall_time = m.sample_fall_time
        self.p = m.sample_smooth
        self.w_goal = m.sample_w_goal
        self.w_height = m.sample_w_height
        self.w_balance = m.sample_w_balance
        self.w_upright = m.sample_w_upright
        self.w_vel = m.sample_w_vel
        self.w_spin = m.sample_w_spin
        self.goal_com = m.sample_goal_com
        self.w_u = np.array(m.sample_w_u)
        self.w_du = m.sample_w_du
        self.tilt_limit = m.sample_tilt_limit
        self._rest = 0.0

    @property
    def goal(self) -> Goal:
        return self.goals[self.index]

    @property
    def name(self) -> str:
        return self.goal.name

    @property
    def d_goal(self) -> float:
        return self.goal.d

    @property
    def z_goal(self) -> float:
        return self.goal.z

    @property
    def done(self) -> bool:
        return self.goal.final and self._rest >= 0.2

    def _abs(self, x):
        return np.sqrt(x * x + self.p * self.p) - self.p

    def stance(self, f, goal: Goal | None = None):
        """'2WD' or '4WD' when the hub is at a standing height above the
        goal's level, else None."""
        g = goal or self.goal
        if abs(f['z'] - g.z_2wd) < 0.015:
            return '2WD'
        if abs(f['z'] - (g.z_2wd - self.drop_4wd)) < 0.015:
            return '4WD'
        return None

    def advance(self, state, T: float):
        f = self.pm.features(state)
        g = self.goal
        calm = (abs(f['theta']) < 0.12 and abs(f['d_dot']) < 0.08
                and abs(f['theta_dot']) < 0.4)
        if g.final:
            there = self.stance(f) is not None and abs(f['d'] - g.d) < g.tol
            self._rest = self._rest + T if there and calm else 0.0
            return
        # A tread: there on one wheel pair, and (with a pause) at rest.
        there = self.stance(f) == '2WD' and abs(f['d'] - g.d) < g.tol
        if self.pause <= 0.0:
            ok = there
        else:
            self._rest = self._rest + T if there and calm else 0.0
            ok = self._rest >= self.pause
        if ok:
            self.index += 1
            self._rest = 0.0

    def terms(self, states, u):
        """The cost terms of each rollout step, by name (for traces)."""
        f = self.pm.features(states)
        b = self.pm.balance(f, self.fall_time)
        ahead = b['com'] if self.goal_com else f['d']
        return dict(goal=self.w_goal * self._abs(ahead - self.d_goal),
                    height=self.w_height * self._abs(f['z'] - self.z_goal),
                    balance=self.w_balance * self._abs(b['off']),
                    upright=self.w_upright * f['theta'] ** 2,
                    vel=self.w_vel * b['com_dot'] ** 2,
                    spin=self.w_spin * f['c_dot'] ** 2,
                    effort=(u ** 2) @ self.w_u), f

    def __call__(self, states, u):
        t, f = self.terms(states, u)
        run = sum(t.values())
        du = np.diff(u, axis=1)
        smooth = self.w_du * ((du ** 2) @ self.w_u).mean(axis=1) / self.pm.dt
        fallen = (np.abs(f['theta']) > self.tilt_limit).any(axis=1)
        return run.mean(axis=1) + smooth + 1e3 * fallen


# ============================================================================
# Predictive sampling
# ============================================================================

class PredictiveSampler:
    """Spline plan improved by sampled rollouts of the planner model."""

    def __init__(self, pm: PlannerModel, config, seed: int | None = None):
        m = config.mpc
        self.pm = pm
        self.N = int(m.sample_count)
        self.horizon = float(m.sample_horizon)
        self.K = int(m.sample_knots)
        self.n = int(round(self.horizon / pm.dt))
        self.tau = np.linspace(0.0, self.horizon, self.K)      # knot times
        self.t_steps = np.arange(self.n) * pm.dt
        self.sigma = np.array(m.sample_noise, float)
        u_d = 2.0 * config.motor.max_torque * (1.0 - m.yaw_reserve)
        u_t = 2.0 * m.triplet_torque_max * (1.0 - m.leg_reserve)
        self.u_max = np.array([u_d, u_t])
        threads = m.sample_threads or (
            1 if os.environ.get('OMP_NUM_THREADS') == '1'
            else max(1, (os.cpu_count() or 2) - 1))
        self.datas = [mujoco.MjData(pm.model) for _ in range(threads)]
        self.pool = rollout.Rollout(nthread=threads if threads > 1 else 0)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.P = np.zeros((self.K, NU))    # knot values of the plan
        self.t0 = 0.0                      # time of the plan's first knot
        self.best_cost = float('nan')
        self.last_ms = 0.0
        self.plans = 0
        self.total_ms = 0.0

    def close(self):
        self.pool.close()

    def _spline(self, P, t):
        """Plan P (..., K, NU) at times t (linear, held past the last knot)."""
        t = np.clip(np.atleast_1d(t), 0.0, self.horizon)
        k = np.clip(np.searchsorted(self.tau, t, side='right') - 1, 0, self.K - 2)
        a = ((t - self.tau[k]) / (self.tau[k + 1] - self.tau[k]))[:, None]
        return P[..., k, :] * (1.0 - a) + P[..., k + 1, :] * a

    def action(self, t: float):
        return self._spline(self.P, t - self.t0)[0]

    def plan(self, t: float, state, cost, iterations: int = 1) -> float:
        """Replan from `state` at time t; returns the best rollout's cost."""
        tic = time.perf_counter()
        # Shift the plan so that its first knot is now.
        self.P = self._spline(self.P, self.tau + (t - self.t0))
        self.t0 = t
        state = np.asarray(state, float)
        for _ in range(iterations):
            noise = self.rng.standard_normal((self.N, self.K, NU)) * self.sigma
            noise[0] = 0.0                               # the plan itself
            noise[1::4] *= 2.0                           # some wide ones
            cand = np.clip(self.P + noise, -self.u_max, self.u_max)
            u = self._spline(cand, self.t_steps)         # (N, n, NU)
            states, _ = self.pool.rollout(
                self.pm.model, self.datas, np.tile(state, (self.N, 1)),
                self.pm.controls(u))
            costs = cost(states, u)
            best = int(np.argmin(costs))
            self.P = cand[best]
            self.best_cost = float(costs[best])
        self.last_ms = (time.perf_counter() - tic) * 1e3
        self.total_ms += self.last_ms
        self.plans += 1
        return self.best_cost
