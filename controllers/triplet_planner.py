"""
Event layer for the MPC controller: hub-angle references, drive-mode
transitions, the emergency flip and the stair-step executor.

The MPC owns the *symmetric* part of the triplet motion (the leg angle
that balances the robot).  This planner owns everything discrete:

  * per-side hub joint references (unwrapped, continuous);
  * 4WD <-> 2WD transitions, executed as an *asymmetric* rotation (left
    hub backward, right hub forward) so that one front and one rear wheel
    stay on the ground and the support line passes under the hub axis at
    every instant — no lean is needed and the pitch model is undisturbed;
  * the emergency flip: when the divergent component of motion (DCM)
    exceeds what the drive motor can arrest, both hubs rotate 120 deg in
    the fall direction to plant a fresh wheel ahead of the fall
    (docs/DCM_AUTHORITY_FLIP_TRIGGER.md);
  * stair steps: a riser ahead is climbed in 2WD by replaying the
    pre-computed trajectory for its height (controllers/step_library.py):
    the executor times the replay, hands the MPC the trajectory's state
    and input references and its time-varying linear model, tracks which
    wheel is the contact and re-times the replay on the real touchdown.

References follow minimum-jerk (quintic) profiles, which have zero
velocity and acceleration at both ends.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from robot_state import DriveMode

from .mpc_plant import NX, NU, ContactMode, discretize, wrap120
from .step_library import (
    MODE_ROLL_IN, StepLibrary, StepTrajectory, next_wheel_offset,
)

_PI_3 = math.pi / 3.0
_2PI_3 = 2.0 * math.pi / 3.0


def _quintic(t: float, T: float):
    """Minimum-jerk profile s(t), s_dot(t) on [0, T]."""
    if t <= 0.0:
        return 0.0, 0.0
    if t >= T:
        return 1.0, 0.0
    tau = t / T
    s = 10.0 * tau ** 3 - 15.0 * tau ** 4 + 6.0 * tau ** 5
    sd = (30.0 * tau ** 2 - 60.0 * tau ** 3 + 30.0 * tau ** 4) / T
    return s, sd


class _Ramp:
    """Quintic ramp of a scalar between two values."""

    def __init__(self):
        self.active = False
        self.t0 = 0.0
        self.T = 1.0
        self.a = 0.0
        self.b = 0.0
        self.value = 0.0
        self.rate = 0.0

    def start(self, t, a, b, T):
        self.t0, self.a, self.b, self.T = t, a, b, max(T, 1e-3)
        self.active = True
        self.value, self.rate = a, 0.0

    def update(self, t):
        if not self.active:
            self.rate = 0.0
            return self.value, self.rate
        s, sd = _quintic(t - self.t0, self.T)
        self.value = self.a + (self.b - self.a) * s
        self.rate = (self.b - self.a) * sd
        if t - self.t0 >= self.T:
            self.active = False
            self.value, self.rate = self.b, 0.0
        return self.value, self.rate

    def set(self, v):
        self.active = False
        self.value, self.rate = v, 0.0


class FlipPhase:
    NORMAL = 0
    ARMED = 1
    FLIPPING = 2
    SETTLING = 3


class StepPhase:
    """Stair step: approach the standoff, replay the library trajectory."""
    NONE = 0
    APPROACH = 1      # riser ahead: taper the speed to a stop at the standoff
    SWEEP = 2         # on W0, cluster rotating until W1 touches the tread
    PULL = 3          # on W1, hub pulled up and over it
    SETTLE = 4        # landed: hold the final stance briefly


@dataclass
class StepReference:
    """What the MPC tracks during a step (built by the executor per tick)."""
    Ad: np.ndarray            # (N, NX, NX) per-stage discrete model
    Bd: np.ndarray            # (N, NX, NU)
    cd: np.ndarray            # (N, NX)
    z_ref: np.ndarray         # (N+1, NX) in the controller's odometry frame
    u_ref: np.ndarray         # (N, NU)
    lam_meas: float           # leg angle to the contact wheel (rad)
    theta_max: float          # soft pitch limit for the QP (rad)
    tip_lo: np.ndarray        # (N,) two-contact moment bounds per stage
    tip_hi: np.ndarray        # (+-inf on single-contact stages)
    kappa: np.ndarray         # (N,) drive lever in that constraint


@dataclass
class PlannerOutput:
    phi_ref_L: float          # unwrapped hub joint reference, left (rad)
    phi_ref_R: float          # right (rad)
    phi_rate_L: float
    phi_rate_R: float
    transitioning: bool       # asymmetric mode transition in progress
    flipping: bool            # flip in progress (hub torque owned by planner)
    settling: bool            # just landed after a flip
    freeze_position: bool     # do not chase the old position reference
    reset_position: bool      # true on the tick the position ref must latch
    phase: int
    dcm: float
    dcm_margin: float
    t_capture: float
    step_phase: int = StepPhase.NONE
    step: StepReference | None = None     # active step: MPC tracks this
    v_cap: float = float('inf')           # velocity command cap (approach / hold)
    s_target: float | None = None         # approach: park the wheel here (odometry)
    step_touchdown_assumed: bool = False  # touchdown taken on the clock, not sensed


class StepExecutor:
    """
    Replays a library trajectory for the riser ahead.

    Geometry it relies on (from the probe): `terrain_dist` is the distance
    from the hub to the riser wall along the driving direction and
    `terrain_height` the riser height; the contact wheel sits R sin(lam)
    behind the hub, so its distance to the wall is  dist + R sin(lam).
    """

    def __init__(self, config, plant, library: StepLibrary | None):
        m = config.mpc
        self.plant = plant
        self.library = library
        self.enabled = m.step_enabled and library is not None
        self.min_h = m.step_min_height
        self.approach_speed = m.step_approach_speed
        self.brake_decel = m.step_brake_decel
        self.T_rest = m.step_rest_time
        self.T_settle = m.step_settle_time
        self.impact_rate = m.step_impact_rate
        self.touchdown_wait = m.step_touchdown_wait
        self.drop_hold = m.drop_hold
        self.hold_margin = m.hold_margin
        self.N = int(m.horizon)
        self.dt = float(m.dt_pred)
        self.R = plant.p.R
        self.reset()

    def reset(self):
        self.phase = StepPhase.NONE
        self.traj: StepTrajectory | None = None
        self._models = None
        self._t0 = 0.0
        self._t_shift = 0.0
        self._rest_since = 0.0
        self._lam_track = 0.0
        self._n_switch = 0
        self._s_offset = 0.0
        self._lam_dot_hist = [0.0]
        self._settle_t0 = 0.0
        self.touchdown_assumed = False
        self.v_cap = float('inf')
        self.hub_snap = 0.0           # hub reference shift to apply on completion
        self._park = 0.0
        self._park_t = 0.0
        self._wall = 0.0

    # ------------------------------------------------------------------

    @property
    def active(self) -> bool:
        return self.phase in (StepPhase.SWEEP, StepPhase.PULL, StepPhase.SETTLE)

    def _load(self, tr: StepTrajectory):
        """Discretise the trajectory's node models at the MPC step."""
        K = len(tr.t)
        Ad = np.zeros((K, NX, NX))
        Bd = np.zeros((K, NX, NU))
        cd = np.zeros((K, NX))
        for k in range(K):
            Ad[k], Bd[k], cd[k] = discretize(tr.A[k], tr.B[k], tr.c[k], self.dt)
        self._models = (Ad, Bd, cd)
        self.traj = tr

    def _node_before(self, t_lib: float, phase_b: bool) -> int:
        tr = self.traj
        if phase_b:
            k = int(np.searchsorted(tr.t[tr.k_td:], t_lib, side='right')) - 1
            return tr.k_td + max(0, min(k, len(tr.t) - tr.k_td - 1))
        k = int(np.searchsorted(tr.t[:tr.k_td], t_lib, side='right')) - 1
        return max(0, min(k, tr.k_td - 1))

    def _interp(self, t_lib: float, phase_b: bool):
        """(z, u) of the trajectory at t_lib within one phase (held at the ends)."""
        tr = self.traj
        lo, hi = (tr.k_td, len(tr.t) - 1) if phase_b else (0, tr.k_td - 1)
        t = tr.t[lo:hi + 1]
        tt = min(max(t_lib, t[0]), t[-1])
        z = np.array([np.interp(tt, t, tr.z[lo:hi + 1, i]) for i in range(NX)])
        u = np.array([np.interp(tt, t, tr.u[lo:hi + 1, i]) for i in range(NU)])
        return z, u

    def reference(self, t_lib: float) -> StepReference:
        """Horizon model and references from the replay clock."""
        tr = self.traj
        Ad_n, Bd_n, cd_n = self._models
        N, dt = self.N, self.dt
        on_b = self._n_switch > 0
        Ad = np.zeros((N, NX, NX))
        Bd = np.zeros((N, NX, NU))
        cd = np.zeros((N, NX))
        z_ref = np.zeros((N + 1, NX))
        u_ref = np.zeros((N, NU))
        tip_lo = np.full(N, -np.inf)
        tip_hi = np.full(N, np.inf)
        kappa = np.zeros(N)
        # Two-contact stance after the touchdown: the hub moment must keep
        # both wheels loaded.  The lower bound is where the rear wheel
        # lifts, which the plan reaches on purpose at the end of the
        # roll-in, so it is not derated; the upper bound (landed wheel
        # lifting) is.
        beta = self.plant.p.stance_angle(tr.h)
        lo_ob, hi_ob, kap_ob = self.plant.p.tipping_bounds(ContactMode.OBLIQUE, beta)
        for k in range(N + 1):
            tk = t_lib + k * dt
            phase_b = on_b or tk >= tr.t_td
            z, u = self._interp(tk, phase_b)
            z[0] += self._s_offset
            if phase_b and not on_b:
                # not yet landed: the pull-phase positions are relative to
                # the landing spot, one touchdown reach ahead of W0
                z[0] += tr.z[tr.k_td - 1, 0] - tr.z[tr.k_td, 0]
            z_ref[k] = z
            if k < N:
                u_ref[k] = u
                if (not phase_b) and tk + dt >= tr.t_td:
                    # The stage that crosses the touchdown: the impact map
                    # (zero duration).  In the library frame the position
                    # jumps to the landing wheel; the odometry does not, so
                    # the jump is taken out of the constant term.
                    Ad[k] = tr.J
                    cd[k] = tr.j.copy()
                    cd[k, 0] -= tr.z[tr.k_td, 0] - tr.z[tr.k_td - 1, 0]
                else:
                    # The dynamics do not depend on s, so the library-frame
                    # model holds unchanged in the odometry frame.
                    n = self._node_before(tk, phase_b)
                    Ad[k], Bd[k], cd[k] = Ad_n[n], Bd_n[n], cd_n[n]
                    if tr.mode[n] == MODE_ROLL_IN:
                        tip_lo[k], tip_hi[k], kappa[k] = lo_ob, 0.7 * hi_ob, kap_ob
        lam_meas = self._lam_track - self._n_switch * _2PI_3
        theta_max = float(np.max(np.abs(tr.z[:, 2]))) + 0.15
        return StepReference(Ad, Bd, cd, z_ref, u_ref, lam_meas, theta_max,
                             tip_lo, tip_hi, kappa)

    # ------------------------------------------------------------------

    def update(self, t, theta, theta_dot, lam_raw, lam_dot, position,
               v_cmd, v_meas, terrain_dist, terrain_height, mode,
               steady_2wd, steady_4wd, request_mode):
        """
        Advance the executor.  Returns (step_reference or None, v_cap,
        s_target, freeze_position, reset_position).
        """
        self.v_cap = float('inf')
        self.touchdown_assumed = False
        reset_position = False
        driving_fwd = v_cmd > 0.05
        obstacle = abs(terrain_height) > self.min_h and math.isfinite(terrain_dist)
        h = terrain_height
        tr_avail = (self.library.lookup(h) if (self.enabled and obstacle
                                                and h > 0.0) else None)
        # contact wheel centre is R sin(lam) behind the hub
        wheel_x = -(terrain_dist + self.R * math.sin(lam_raw))

        if self.phase in (StepPhase.NONE, StepPhase.APPROACH):
            if not obstacle or (h < 0.0 and not self.drop_hold):
                self.phase = StepPhase.NONE
                return None, self.v_cap, None, False, False
            if tr_avail is None:
                # Nothing we can step over (a drop, or a riser outside the
                # library): park the wheel's leading edge a margin short.
                s_target, gap = self._park_at(t, position, wheel_x, terrain_dist,
                                              lam_raw, -self.plant.p.r - self.hold_margin)
                self.phase = StepPhase.APPROACH
                self.v_cap = 0.0
                return None, self.v_cap, s_target, False, False
            # A climbable riser: get into 2WD early and park at the standoff.
            if mode == DriveMode.FOUR_WD and steady_4wd and driving_fwd:
                request_mode(DriveMode.TWO_WD, t)
            s_target, gap = self._park_at(t, position, wheel_x, terrain_dist,
                                          lam_raw, tr_avail.standoff)
            self.v_cap = 0.0
            self.phase = StepPhase.APPROACH
            at_rest = (abs(lam_dot) < 0.5 and abs(theta_dot) < 0.6
                       and abs(v_meas) < 0.05 and abs(gap) <= 0.02)
            if not at_rest:
                self._rest_since = t
            if (steady_2wd and driving_fwd and at_rest
                    and t - self._rest_since >= self.T_rest):
                self._start(t, tr_avail, lam_raw, position, wheel_x)
            return None, self.v_cap, s_target, False, False

        # --- replaying ---
        self.v_cap = 0.0
        self._lam_track += wrap120(lam_raw - self._lam_track)
        t_lib = t - self._t0 + self._t_shift
        tr = self.traj
        if self.phase == StepPhase.SWEEP:
            self._lam_dot_hist.append(lam_dot)
            if len(self._lam_dot_hist) > 5:
                self._lam_dot_hist.pop(0)
            lam_td = tr.z[tr.k_td - 1, 4]
            reached = self._lam_track >= lam_td - math.radians(2.0)
            impact = (t_lib > tr.t_td - 0.15
                      and self._lam_dot_hist[0] - lam_dot > self.impact_rate)
            late = t_lib > tr.t_td + self.touchdown_wait
            if reached or impact or late:
                self.touchdown_assumed = late and not (reached or impact)
                self._n_switch = 1
                self._t_shift += tr.t_td - t_lib
                t_lib = tr.t_td
                # Where did W1 actually land?  W0 rolled on the floor
                # through the sweep, so the odometry gives its position
                # in the library frame, and the measured leg angle the
                # reach to W1.  The odometry keeps counting from here on
                # W1, so the frame offset is set so that the MPC's s reads
                # the actual landing spot now (a short landing then makes
                # the MPC drive the wheel in to the planned spot).
                x_w0 = position - self._s_offset
                dx, _ = next_wheel_offset(self.R, self._lam_track)
                self._s_offset = position - (x_w0 + dx)
                self.phase = StepPhase.PULL
            elif t_lib > tr.t_td - 1e-9:
                t_lib = tr.t_td - 1e-6            # wait for the touchdown
        if self.phase == StepPhase.PULL and t_lib >= tr.duration:
            self.phase = StepPhase.SETTLE
            self._settle_t0 = t
            self.hub_snap = -_2PI_3               # cluster rolled one wheel on
        if self.phase == StepPhase.SETTLE and t - self._settle_t0 >= self.T_settle:
            self.phase = StepPhase.NONE
            self.traj = None
            self._rest_since = t
            return None, float('inf'), None, False, True
        ref = self.reference(min(t_lib, tr.duration))
        return ref, self.v_cap, None, True, reset_position

    def _park_at(self, t, position, wheel_x, terrain_dist, lam_raw, offset):
        """
        Position target (odometry frame) that parks the contact wheel
        `offset` from the wall / edge ahead, and the remaining gap.

        The target moves toward the spot no faster than the approach
        speed tapered by the braking distance, so the stop has no
        overshoot and the MPC's position loop does the rest.  The probe's
        range is quantised (1 cm ray spacing), so the wall is located in
        the odometry frame and low-pass filtered rather than re-read as
        an offset from the moving robot.
        """
        wall_odo = position + terrain_dist + self.R * math.sin(lam_raw)
        if self.phase == StepPhase.NONE:
            self._park = position
            self._park_t = t
            self._wall = wall_odo
        dt = max(t - self._park_t, 0.0)
        self._park_t = t
        self._wall += 0.1 * (wall_odo - self._wall)
        spot = self._wall + offset
        gap = spot - position
        # taper with the braking distance, but never crawl: a quarter of
        # the approach speed until the target is at the spot
        v_park = min(self.approach_speed,
                     max(0.25 * self.approach_speed,
                         math.sqrt(2.0 * self.brake_decel * abs(gap))))
        self._park += float(np.clip(spot - self._park, -v_park * dt, v_park * dt))
        return self._park, gap

    def _start(self, t, tr, lam_raw, position, wheel_x):
        self._load(tr)
        self._t0 = t
        self._t_shift = 0.0
        self._n_switch = 0
        self._lam_track = lam_raw
        self._lam_dot_hist = [0.0]
        # odometry frame: the wheel is at wheel_x (from the probe) now
        self._s_offset = position - wheel_x
        self.phase = StepPhase.SWEEP


class TripletPlanner:
    """Drive-mode transitions, DCM flip trigger and the step executor."""

    def __init__(self, config, plant):
        m = config.mpc
        self.plant = plant
        self.T_transition = m.transition_time
        self.T_flip = m.flip_time
        self.T_settle = m.flip_settle_time
        self.cooldown = m.flip_cooldown
        self.authority = m.flip_authority
        self.theta_crash = m.flip_theta_crash
        self.min_fall_rate = math.radians(m.flip_min_fall_rate_deg_s)
        self.t_margin = m.flip_time_margin
        self.enabled = m.flip_enabled
        self.theta_trigger = m.flip_theta_trigger
        self.drive_torque_total = 2.0 * config.motor.max_torque

        library = None
        if m.step_enabled:
            path = m.step_library
            if not os.path.isabs(path):
                root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                path = os.path.join(root, path)
            if os.path.exists(path):
                library = StepLibrary.load(path)
                ok = [h for h, tr in library.entries.items() if tr.feasible]
                print(f"  step library: {len(ok)} feasible heights "
                      f"{min(ok) if ok else 0:.2f}..{max(ok) if ok else 0:.2f} m")
            else:
                print(f"  step library not found ({path}): stair steps disabled")
        self.step = StepExecutor(config, plant, library)

        # Effective pendulum used for the DCM: whole robot about the contact.
        m_pole, self.L, _ = plant.composite_pendulum()
        self.mgl = m_pole * plant.p.g * self.L
        self.omega0 = math.sqrt(max(1e-6, plant.unstable_rate_body()))

        self._ramp_L = _Ramp()
        self._ramp_R = _Ramp()
        self._initialised = False
        self.mode = DriveMode.FOUR_WD
        self.phase = FlipPhase.NORMAL
        self._flip_dir = 0.0
        self._phase_t0 = 0.0
        self._cooldown_until = 0.0
        self._reset_pending = False
        self.dcm = 0.0
        self.dcm_margin = 0.0
        self.t_capture = float('inf')

    # ------------------------------------------------------------------

    def reset(self):
        self._initialised = False
        self.mode = DriveMode.FOUR_WD
        self.phase = FlipPhase.NORMAL
        self._flip_dir = 0.0
        self._cooldown_until = 0.0
        self._reset_pending = False
        self._ramp_L = _Ramp()
        self._ramp_R = _Ramp()
        self.step.reset()

    def initialise(self, phi_L: float, phi_R: float):
        """Latch references from the first encoder reading (snapped to 60 deg)."""
        snap = lambda a: round(a / _PI_3) * _PI_3
        self._ramp_L.set(snap(phi_L))
        self._ramp_R.set(snap(phi_R))
        # Infer the starting mode: a hub joint at an odd multiple of 60 deg
        # has one wheel straight down (2WD), an even multiple has two
        # wheels tied at the bottom (4WD).
        k = round(snap(phi_L) / _PI_3)
        self.mode = DriveMode.TWO_WD if (k % 2 != 0) else DriveMode.FOUR_WD
        self._initialised = True

    @property
    def initialised(self) -> bool:
        return self._initialised

    @property
    def step_phase(self) -> int:
        return self.step.phase

    def request_mode(self, mode: DriveMode, t: float):
        """Start an asymmetric 4WD<->2WD transition."""
        if not self._initialised or mode == self.mode:
            return
        if self.phase == FlipPhase.FLIPPING or self.step.active:
            return
        L, R = self._ramp_L.value, self._ramp_R.value
        if mode == DriveMode.TWO_WD:
            self._ramp_L.start(t, L, L - _PI_3, self.T_transition)
            self._ramp_R.start(t, R, R + _PI_3, self.T_transition)
        else:
            self._ramp_L.start(t, L, L + _PI_3, self.T_transition)
            self._ramp_R.start(t, R, R - _PI_3, self.T_transition)
        self.mode = mode

    # ------------------------------------------------------------------

    def _dcm_update(self, theta: float, theta_dot: float):
        """DCM and time-to-crash for the whole-robot pendulum."""
        L, w0 = self.L, self.omega0
        xi = L * math.sin(theta) + L * math.cos(theta) * theta_dot / w0
        tau_eff = self.authority * self.drive_torque_total
        theta_eq = min(tau_eff / self.mgl, self.theta_crash)
        xi_max = L * math.sin(theta_eq)
        xi_crash = L * math.sin(self.theta_crash)
        self.dcm = xi
        self.dcm_margin = abs(xi) - xi_max
        if abs(xi) > 1e-6 and abs(xi) < xi_crash:
            self.t_capture = math.log(xi_crash / abs(xi)) / w0
        elif abs(xi) >= xi_crash:
            self.t_capture = 0.0
        else:
            self.t_capture = float('inf')

    # ------------------------------------------------------------------

    def update(self, t: float, theta: float, theta_dot: float,
               phi_L: float, phi_R: float,
               predicted_peak_theta: float = 0.0,
               lam: float = 0.0, lam_dot: float = 0.0,
               position: float = 0.0, v_cmd: float = 0.0,
               v_meas: float = 0.0,
               terrain_dist: float = float('inf'),
               terrain_height: float = 0.0) -> PlannerOutput:
        """
        Advance the planner one tick.

        theta, theta_dot:     body pitch (forward-lean positive) and rate.
        phi_L, phi_R:         measured hub joint angles (rad).
        predicted_peak_theta: signed pitch of largest magnitude along the
                              MPC's latest predicted trajectory (flip arming).
        lam, lam_dot:         measured leg angle (lowest wheel) and rate.
        position:             wheel odometry (m).
        v_cmd, v_meas:        operator velocity command and measured base velocity.
        terrain_dist/height:  terrain probe reading (see RobotState).
        """
        if not self._initialised:
            self.initialise(phi_L, phi_R)
        elif (self.phase == FlipPhase.NORMAL and not self.step.active
              and not (self._ramp_L.active or self._ramp_R.active)):
            # The MPC may have rolled the triplets onto another wheel by
            # itself (e.g. after a hard push).  Once the clusters rest near
            # a different 60 deg multiple of ABSOLUTE rotation (hub joint
            # minus body pitch), re-latch references and mode.
            psi_L, psi_R = phi_L - theta, phi_R - theta
            snapped_L = round(psi_L / _PI_3) * _PI_3
            snapped_R = round(psi_R / _PI_3) * _PI_3
            if (abs(snapped_L - self._ramp_L.value) > _PI_3 / 2.0
                    or abs(snapped_R - self._ramp_R.value) > _PI_3 / 2.0) \
                    and abs(psi_L - snapped_L) < math.radians(20.0) \
                    and abs(psi_R - snapped_R) < math.radians(20.0):
                self.initialise(snapped_L, snapped_R)

        reset_position = False
        self._dcm_update(theta, theta_dot)
        ramps_active = self._ramp_L.active or self._ramp_R.active
        two_wd_like = self.mode == DriveMode.TWO_WD and not ramps_active
        falling_dir = 0.0
        if abs(predicted_peak_theta) > self.theta_trigger \
                and predicted_peak_theta * theta_dot > 0.0 \
                and abs(theta_dot) > self.min_fall_rate:
            falling_dir = 1.0 if predicted_peak_theta > 0.0 else -1.0
        if abs(theta) > self.theta_trigger and theta * theta_dot > 0.0:
            falling_dir = 1.0 if theta > 0.0 else -1.0

        # --- Flip state machine (2WD only, not while stepping) ---
        if self.phase == FlipPhase.NORMAL:
            if (self.enabled and two_wd_like and t >= self._cooldown_until
                    and not self.step.active and falling_dir != 0.0):
                self.phase = FlipPhase.ARMED
                self._flip_dir = falling_dir
                self._phase_t0 = t
        if self.phase == FlipPhase.ARMED:
            budget = self.T_flip + self.t_margin
            if falling_dir == 0.0 and t - self._phase_t0 > 0.05:
                self.phase = FlipPhase.NORMAL            # recovered
            elif (self.t_capture <= budget
                  or abs(theta) > 0.6 * self.theta_trigger):
                # Falling forward (dcm > 0): the new wheel must land ahead,
                # which is a NEGATIVE hub rotation (bottom wheel moves back,
                # the front-upper wheel comes down in front).
                d = -self._flip_dir * _2PI_3
                L, R = self._ramp_L.value, self._ramp_R.value
                self._ramp_L.start(t, L, L + d, self.T_flip)
                self._ramp_R.start(t, R, R + d, self.T_flip)
                self.phase = FlipPhase.FLIPPING
                self._phase_t0 = t
        elif self.phase == FlipPhase.FLIPPING:
            if not (self._ramp_L.active or self._ramp_R.active):
                self.phase = FlipPhase.SETTLING
                self._phase_t0 = t
                reset_position = True
        elif self.phase == FlipPhase.SETTLING:
            if t - self._phase_t0 >= self.T_settle:
                self.phase = FlipPhase.NORMAL
                self._cooldown_until = t + self.cooldown

        # --- Stair step executor ---
        steady_2wd = two_wd_like and self.phase == FlipPhase.NORMAL
        steady_4wd = (self.mode == DriveMode.FOUR_WD and not ramps_active
                      and self.phase == FlipPhase.NORMAL)
        step_ref, v_cap, s_target, freeze, step_reset = self.step.update(
            t, theta, theta_dot, lam, lam_dot, position, v_cmd, v_meas,
            terrain_dist, terrain_height, self.mode, steady_2wd, steady_4wd,
            self.request_mode)
        if step_reset:
            reset_position = True
            # The cluster rolled one wheel forward: shift the hub references
            # so the antisymmetric PD keeps holding the same parity.
            self._ramp_L.set(self._ramp_L.value + self.step.hub_snap)
            self._ramp_R.set(self._ramp_R.value + self.step.hub_snap)
            self.step.hub_snap = 0.0

        pL, vL = self._ramp_L.update(t)
        pR, vR = self._ramp_R.update(t)
        transitioning = ramps_active and self.phase != FlipPhase.FLIPPING
        flipping = self.phase == FlipPhase.FLIPPING
        return PlannerOutput(
            phi_ref_L=pL, phi_ref_R=pR, phi_rate_L=vL, phi_rate_R=vR,
            transitioning=transitioning,
            flipping=flipping,
            settling=self.phase == FlipPhase.SETTLING,
            freeze_position=flipping or freeze,
            reset_position=reset_position,
            phase=self.phase,
            dcm=self.dcm, dcm_margin=self.dcm_margin,
            t_capture=self.t_capture,
            step_phase=self.step.phase,
            step=step_ref,
            v_cap=v_cap,
            s_target=s_target,
            step_touchdown_assumed=self.step.touchdown_assumed,
        )
