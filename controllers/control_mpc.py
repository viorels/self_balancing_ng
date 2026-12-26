"""
Model predictive balance controller for the tribot.

Architecture (see docs/MPC_CONTROLLER.md):

  terrain map (TerrainMap)   probe scans turned into a ground profile; the
                             hub located against the terrain features
  steps    (StepPlanner,     one statically balanced plan per riser or
            ManoeuvreExecutor)  drop, run phase by phase on what the robot
                             actually does (stair_strategy = 'planned')
  mass     (BodyScaleEstimator)  body mass scale from the hub torque; the
                             model and the step plans follow it
  planner  (TripletPlanner)  drive-mode transitions, DCM flip trigger,
                             per-side hub joint references
  MPC      (this file)       one constrained QP over the planar model with
                             states [s, s_dot, theta, theta_dot, lam, lam_dot]
                             and inputs [u_d, u_t].  Each prediction stage
                             has its own model, linearised on the
                             terrain-aware plant (controllers/hybrid_plant.py)
                             in the contact mode in force: one wheel
                             rolling, or two wheels with the leg locked, on
                             the flat or on a slope
                             Next to a mapped edge, soft rows keep the
                             grounded wheel on its tread (edge guard), and
                             the speed reference is acceleration limited
  yaw PI                     differential drive torque, decoupled
  leg PD                     antisymmetric hub torque tracking the planner's
                             per-side references (mode transitions), or
                             both sides during a flip
  reflex                     torque cut-off above the tilt limit

Actuator allocation is not hand-tuned: the QP decides how much of the
pitch correction comes from the wheels (1 Nm each) and how much from the
hub motors (5 Nm each) through the cost weights, the torque limits and the
contact-force rows (lift-off, friction) taken from the model.

Sign conventions inside the controller follow controllers/mpc_plant.py
(forward-lean positive); the simulator's pitch is converted on entry with
PITCH_SIGN.  Output torques use the simulator's conventions: positive
drive torque = forward, positive hub torque = hub joint angle increases.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import linalg as la

from robot_state import DriveMode

from .base import BalanceControllerBase, StateReference
from .hybrid_plant import HybridPlant, discretize_batch
from .mass_estimator import BodyScaleEstimator
from .mpc_plant import (
    NX, NU, PITCH_SIGN, ContactMode, PlanarPlant, PlantParams,
    discretize, grounded_wheel_offset, wrap120,
)
from .mpc_qp import MPCQP
from .step_planner import ManoeuvreExecutor, StepPlanner
from .terrain_map import HubOdometry, TerrainMap
from .triplet_planner import TripletPlanner, FlipPhase, StepPhase

_PI_3 = math.pi / 3.0


class MPCBalanceController(BalanceControllerBase):
    """Constrained MIMO MPC over the drive and triplet torques."""

    def __init__(self, config):
        self.cfg = config
        m = config.mpc

        # --- Plant and QP ---
        self.params = PlantParams.from_config(config)
        self.plant = PlanarPlant(self.params)
        self.N = int(m.horizon)
        self.dt = float(m.dt_pred)
        self.Q_single = np.diag(m.q_diag)
        self.Q_4wd = np.diag(m.q_diag).copy()
        self.Q_4wd[4:, :] = 0.0
        self.Q_4wd[:, 4:] = 0.0
        self.R = np.diag(m.r_diag)
        self.Rd = np.diag(m.rd_diag)
        # While a planned step runs the wheel must stay where it stands.
        self.Q_plan_single = self.Q_single.copy()
        self.Q_plan_single[0, 0] = m.plan_q_position
        self.Q_plan_single[1, 1] = m.plan_q_velocity
        self.Q_plan_4wd = self.Q_4wd.copy()
        self.Q_plan_4wd[0, 0] = m.plan_q_position
        self.Q_plan_4wd[1, 1] = m.plan_q_velocity
        self.qp = MPCQP(self.N, self.Q_single, self.R, self.Rd,
                        theta_max=m.theta_soft_limit,
                        rho1=m.slack_linear, rho2=m.slack_quadratic,
                        max_iter=m.max_iter, eps=m.solver_eps, n_rows=5)

        # --- Terrain-aware model, time-varying prediction ---
        self.hp = HybridPlant(self.params)
        self._mode_S = self.hp.mode('S', 0)       # one wheel rolling
        self._mode_D = self.hp.mode('D', 0, 2)    # two wheels, leg locked
        self.ltv = m.ltv_enabled
        self.ltv_rate_clip = m.ltv_rate_clip
        self.slope_enabled = m.slope_enabled
        self.slope_alpha = min(1.0, (1.0 / config.control.control_rate_hz)
                               / max(m.slope_filter_tau, 1e-3))
        self.slope_max = math.radians(m.slope_max_deg)
        self.use_rows = m.contact_rows
        weight = self.params.m_total * self.params.g
        self.n_min_single = m.normal_force_min * weight
        self.n_min_double = 0.5 * (1.0 - m.tipping_safety) * weight
        self.mu = config.terrain.ground_friction * m.friction_safety
        self._slope = 0.0
        self._probe = (None, None)
        self._ltv_cache = None        # (mode, beta, Zl, Ul, models, rows)
        self._lin_mode = None         # contact mode of the last linearisation
        self._P_point = None          # (mode, beta, theta, lam) of the terminal cost
        self._trim_cache = {}
        self._ltv_active = False

        # --- Event layer ---
        self.planner = TripletPlanner(config, self.plant)

        # --- Terrain map and planned steps ---
        self.tmap = TerrainMap()
        self.hub_odom = HubOdometry(config.robot.triplet_radius)
        self._last_scan = None
        self.x_map = 0.0
        self.edge_guard = m.edge_guard and m.stair_strategy == 'planned'
        self.guard_reach = m.edge_guard_reach
        self.guard_margin = m.edge_guard_margin
        self.guard_clearance = m.edge_guard_clearance
        self.guard_drop_margin = max(m.edge_guard_margin,
                                     m.plan_land_margin + 0.006)
        self.guard_min_step = m.plan_min_height
        self.guard_gain = m.edge_guard_gain
        self.plan_n_min = m.plan_normal_min
        self.guard_full_accel = m.edge_guard_full_accel
        # (planned strategy only: the legacy manoeuvres stay as they were
        # tuned, they are the baseline)
        self.accel_limit = m.accel_limit if m.stair_strategy == 'planned' else 0.0
        self._v_slew = 0.0
        self._guard = (None, None)
        self._guard_prev = (None, None)
        self.mass_est = None
        if m.mass_estimate and m.stair_strategy == 'planned':
            self.mass_est = BodyScaleEstimator(
                self.params, 1.0 / config.control.control_rate_hz)
        self.mass_bin = m.mass_bin
        self.mass_deadband = m.mass_deadband
        self.strategy = m.stair_strategy
        self.executor = None
        self._directive = None
        if self.strategy == 'planned':
            self.step_planner = StepPlanner(self.hp, config)
            self.executor = ManoeuvreExecutor(self.step_planner, config,
                                              int(m.horizon), float(m.dt_pred))
            self.planner.terrain_logic = False
            self.executor.rescale = self._apply_body_scale
            if self.mass_est is not None:
                self.executor.mass_ready = lambda: self.mass_est.ready

        # --- Limits ---
        self.tau_drive = config.motor.max_torque
        self.tau_trip = m.triplet_torque_max
        self.u_d_max = 2.0 * self.tau_drive * (1.0 - m.yaw_reserve)
        self.u_t_max = 2.0 * self.tau_trip * (1.0 - m.leg_reserve)
        self.tip_safety = m.tipping_safety
        self.kappa_tip = self.params.z_w4 / self.params.r
        self.theta_cutoff = m.theta_cutoff
        self.lin_clip = m.linearisation_clip
        self.four_wd_tol = math.radians(m.four_wd_tolerance_deg)

        # --- Yaw PI ---
        self.yaw_kp = config.control.yaw_damping_k
        self.yaw_ki = m.yaw_ki
        self._yaw_int = 0.0
        self.yaw_rate_setpoint = 0.0

        # --- Leg (antisymmetric) PD and flip PD ---
        self.leg_kp = m.leg_kp
        self.leg_kd = m.leg_kd
        self.flip_kp = m.flip_kp
        self.flip_kd = m.flip_kd
        self.I_triplet_side = (config.plant.hub_inertia
                               + 3.0 * config.plant.wheel_mass_each
                               * config.robot.triplet_radius ** 2)

        # --- Timing ---
        self.control_period = 1.0 / config.control.control_rate_hz
        self.next_control_time = 0.0

        # --- Operator references ---
        self._velocity_command = 0.0
        self.target_position = 0.0
        self._was_driving = False
        self._requested_lean = 0.0
        self.target_lean = 0.0
        self.target_pitch = 0.0

        # --- Measurements ---
        self._phi_L = self._phi_R = 0.0
        self._phid_L = self._phid_R = 0.0
        self._sim_time = 0.0
        self._terrain = (float('inf'), 0.0, 0.0)

        # --- Stair step manoeuvre limits ---
        self.step_pitch_limit = m.step_pitch_limit
        self.step_drive_limit = m.step_drive_limit
        self.step_hub_limit = m.step_hub_limit
        self.step_press_torque = m.step_press_torque
        self.step_lean_press = m.step_lean_press
        self.step_lean_damping = m.step_lean_damping
        self.step_lin_clip = m.step_lin_clip
        self.step2_press = m.step2_press
        self.theta_soft_limit = m.theta_soft_limit

        # --- Model cache ---
        self._mode = ContactMode.FOUR_WD
        self._lin_point = (None, None)
        self._Ad = self._Bd = self._cd = None
        self._P_terminal = None

        # --- Outputs / telemetry ---
        self._left_torque = self._right_torque = 0.0
        self._trip_L = self._trip_R = 0.0
        self.u = np.zeros(NU)
        self.z0 = np.zeros(NX)
        self.z_ref0 = np.zeros(NX)
        self.u_ref = np.zeros(NU)
        self.u_traj = None
        self.z_traj = None
        self.solve_ok = False
        self.fallen = False
        self.max_solve_ms = 0.0
        self._plan_index = 0
        self._last_out = None
        self._holding = False

        print("  MPC balance controller initialised")
        print(f"    horizon N={self.N}, dt_pred={self.dt * 1e3:.0f} ms "
              f"({self.N * self.dt:.2f} s), rate={config.control.control_rate_hz} Hz")
        print(f"    Q={m.q_diag}  R={m.r_diag}  Rd={m.rd_diag}")
        print(f"    |u_d|<={self.u_d_max:.2f} Nm  |u_t|<={self.u_t_max:.2f} Nm  "
              f"tipping<={self.tip_safety * self.params.tipping_torque:.2f} Nm")
        print(f"    divergence: 4WD {self.plant.unstable_rate(ContactMode.FOUR_WD):.1f} "
              f"rad/s, 2WD leg {self.plant.unstable_rate(ContactMode.SINGLE_CONTACT):.1f} "
              f"rad/s, DCM omega0 {self.planner.omega0:.2f} rad/s")

    # ------------------------------------------------------------------
    # Interface
    # ------------------------------------------------------------------

    def reset(self):
        self._velocity_command = 0.0
        self.target_position = 0.0
        self._was_driving = False
        self._requested_lean = 0.0
        self.target_lean = self.target_pitch = 0.0
        self.yaw_rate_setpoint = 0.0
        self._yaw_int = 0.0
        self.next_control_time = 0.0
        self._left_torque = self._right_torque = 0.0
        self._trip_L = self._trip_R = 0.0
        self.u = np.zeros(NU)
        self.fallen = False
        self.u_traj = self.z_traj = None
        self._plan_index = 0
        self._lin_point = (None, None)
        self._holding = False
        self._terrain = (float('inf'), 0.0, 0.0)
        self._slope = 0.0
        self._ltv_cache = None
        self._P_point = None
        self.tmap.reset()
        self.hub_odom.reset()
        self._last_scan = None
        self.x_map = 0.0
        self._directive = None
        self._guard = self._guard_prev = (None, None)
        self._v_slew = 0.0
        if self.mass_est is not None:
            self.mass_est.reset()
            self.hp.set_body_scale(1.0)
            self._trim_cache.clear()
        if self.executor is not None:
            self.executor.reset()
        self.planner.reset()

    def set_velocity_command(self, velocity):
        self._velocity_command = velocity

    def set_target_position(self, position):
        self.target_position = position

    def set_yaw_rate(self, yaw_rate):
        self.yaw_rate_setpoint = yaw_rate

    def set_lean(self, lean_rad):
        self._requested_lean = lean_rad

    @property
    def requested_lean(self) -> float:
        return self._requested_lean

    def set_triplet_state(self, angle_L, angle_R, rate_L, rate_R):
        self._phi_L, self._phi_R = angle_L, angle_R
        self._phid_L, self._phid_R = rate_L, rate_R

    def set_drive_mode(self, mode: DriveMode):
        self.planner.request_mode(mode, self._sim_time)

    def set_terrain_ahead(self, distance, height, clearance):
        self._terrain = (distance, height, clearance)

    def set_terrain_profile(self, offsets, heights):
        self._probe = (offsets, heights)

    @property
    def plans_triplet_torque(self) -> bool:
        return True

    @property
    def triplet_torque_L(self) -> float:
        return self._trip_L

    @property
    def triplet_torque_R(self) -> float:
        return self._trip_R

    def get_telemetry(self) -> dict:
        out = self._last_out
        d = {
            "u_drive":        float(self.u[0]),
            "u_triplet":      float(self.u[1]),
            "u_drive_ref":    float(self.u_ref[0]),
            "u_triplet_ref":  float(self.u_ref[1]),
            "trip_cmd_L":     float(self._trip_L),
            "trip_cmd_R":     float(self._trip_R),
            "z_s":            float(self.z0[0]),
            "z_sdot":         float(self.z0[1]),
            "z_theta":        float(self.z0[2]),
            "z_thetadot":     float(self.z0[3]),
            "z_lam":          float(self.z0[4]),
            "z_lamdot":       float(self.z0[5]),
            "ref_s":          float(self.z_ref0[0]),
            "ref_theta":      float(self.z_ref0[2]),
            "ref_lam":        float(self.z_ref0[4]),
            "mode_4wd":       float(self._mode == ContactMode.FOUR_WD),
            "solve_ms":       float(self.qp.last_solve_ms),
            "solve_max_ms":   float(self.max_solve_ms),
            "solve_iter":     float(self.qp.last_iter),
            "solve_ok":       float(self.solve_ok),
            "solve_fail_cnt": float(self.qp.fail_count),
            "target_pos":     float(self.target_position),
            "velocity_cmd":   float(self._velocity_command),
            "target_pitch":   float(self.target_pitch),
            "requested_lean": float(self._requested_lean),
            "yaw_int":        float(self._yaw_int),
            "fallen":         float(self.fallen),
            "slope_deg":      float(math.degrees(self._slope)),
            "ltv":            float(self._ltv_active),
            "row_slack":      float(self.qp.last_row_slack),
            "x_map":          float(self.x_map),
            "map_edges":      float(len(self.tmap.landmarks())),
            "kappa_est":      float(self.mass_est.kappa) if self.mass_est else 1.0,
            "kappa":          float(self.hp.kappa),
            "lam_raw":        float(getattr(self, '_lam_raw', 0.0)),
            "guard_lo":       float(self.z0[0] - self._guard[0])
                              if self._guard[0] is not None else 0.0,
            "guard_hi":       float(self._guard[1] - self.z0[0])
                              if self._guard[1] is not None else 0.0,
        }
        dv = self._directive
        if dv is not None:
            d.update({
                "exec_phase":  float(dv.phase),
                "exec_gap":    float(dv.gap),
                "exec_height": float(dv.height),
                "exec_steps":  float(self.executor.steps_done),
            })
        if out is not None:
            d.update({
                "phi_ref_L":   float(out.phi_ref_L),
                "phi_ref_R":   float(out.phi_ref_R),
                "flip_phase":  float(out.phase),
                "dcm":         float(out.dcm),
                "dcm_margin":  float(out.dcm_margin),
                "t_capture":   float(min(out.t_capture, 9.9)),
                "transition":  float(out.transitioning),
                "step_phase":  float(out.step_phase),
                "step2_phase": float(out.step2_phase),
                "hold_drop":   float(out.hold_for_drop),
                "planner_2wd": float(self.planner.mode == DriveMode.TWO_WD),
            })
        return d

    def get_flip_diagnostics(self) -> dict:
        out = self._last_out
        if out is None:
            return {}
        return {"flip_phase": out.phase, "dcm": out.dcm,
                "dcm_margin": out.dcm_margin, "t_capture": out.t_capture}

    # ------------------------------------------------------------------
    # Model scheduling
    # ------------------------------------------------------------------

    def _select_mode(self, a_L, a_R, out):
        """Pick the contact model for this tick."""
        if out.force_single_contact:
            return ContactMode.SINGLE_CONTACT
        both_tied = (abs(a_L) > _PI_3 - self.four_wd_tol
                     and abs(a_R) > _PI_3 - self.four_wd_tol)
        steady_4wd = (self.planner.mode == DriveMode.FOUR_WD
                      and not out.transitioning)
        if out.flipping or steady_4wd or both_tied:
            return ContactMode.FOUR_WD
        return ContactMode.SINGLE_CONTACT

    def _update_model(self, mode, lam0, theta0, clip=None):
        """Re-linearise and refresh the terminal cost when needed."""
        clip = self.lin_clip if clip is None else clip
        lam0 = float(np.clip(lam0, -clip, clip))
        theta0 = float(np.clip(theta0, -clip, clip))
        if mode == ContactMode.FOUR_WD:
            lam0 = 0.0
        prev_mode, prev_pt = self._lin_point
        changed = (prev_mode != mode or prev_pt is None
                   or abs(prev_pt[0] - lam0) > math.radians(3.0)
                   or abs(prev_pt[1] - theta0) > math.radians(3.0))
        if not changed:
            return
        A, B, c = self.plant.linearize(mode, lam0, theta0)
        Ad, Bd, cd = discretize(A, B, c, self.dt)
        Q = self.Q_4wd if mode == ContactMode.FOUR_WD else self.Q_single
        P = self._terminal_cost(mode, Ad, Bd, Q)
        self.qp.set_weights(Q, P)
        self._Ad, self._Bd, self._cd = Ad, Bd, cd
        self._P_terminal = P
        self._mode = mode
        self._lin_point = (mode, (lam0, theta0))

    def _terminal_cost(self, mode, Ad, Bd, Q):
        """Infinite-horizon LQR cost-to-go on the controllable states."""
        idx = list(range(NX)) if mode == ContactMode.SINGLE_CONTACT else [0, 1, 2, 3]
        A_r = Ad[np.ix_(idx, idx)]
        B_r = Bd[idx, :]
        Q_r = Q[np.ix_(idx, idx)]
        P = np.zeros((NX, NX))
        try:
            P_r = la.solve_discrete_are(A_r, B_r, Q_r, self.R)
            P[np.ix_(idx, idx)] = P_r
        except (la.LinAlgError, ValueError):
            P[np.ix_(idx, idx)] = Q_r * 10.0
        return P

    def _equilibrium_input(self, z_ref):
        """Least-squares input that holds z_ref stationary in the model."""
        acc_rows = [1, 3, 5] if self._mode == ContactMode.SINGLE_CONTACT else [1, 3]
        Ad, Bd, cd = self._Ad, self._Bd, self._cd
        # Ad z + Bd u + cd = z  on the velocity rows (steady state)
        rhs = (z_ref - Ad @ z_ref - cd)[acc_rows]
        M = Bd[acc_rows, :]
        u_eq, *_ = np.linalg.lstsq(M, rhs, rcond=None)
        return np.clip(u_eq, [-self.u_d_max, -self.u_t_max],
                       [self.u_d_max, self.u_t_max])

    # ------------------------------------------------------------------
    # Terrain-aware, time-varying prediction
    # ------------------------------------------------------------------

    def _update_slope(self, theta, steady_4wd, steady_2wd):
        """
        Ground inclination under the robot (rad, uphill positive).

        In 4WD both lower wheels are on the ground, so the cluster's
        absolute rotation IS the slope (hub encoders minus pitch).  In 2WD
        the cluster says nothing about the ground; the terrain probe's
        first rays, right ahead of the contact, do.
        """
        if not self.slope_enabled:
            self._slope = 0.0
            return
        meas = None
        if steady_4wd:
            meas = wrap120(0.5 * (self._phi_L + self._phi_R) - theta)
        elif steady_2wd:
            offsets, heights = self._probe
            if heights is not None and len(heights) >= 9:
                dh = np.diff(heights[:9])
                dx = float(offsets[1] - offsets[0])
                # A riser or a drop within the window is not a slope.
                if np.abs(dh).max() < dx * math.tan(self.slope_max):
                    meas = math.atan(float(dh.mean()) / dx)
        if meas is not None and abs(meas) <= self.slope_max:
            self._slope += self.slope_alpha * (meas - self._slope)

    def _mode_setup(self, mode, beta):
        """Terrain-aware mode, its parameters and the locked leg angle."""
        if mode == ContactMode.FOUR_WD:
            # Wheels 0 (front) and 2 (rear) on the same plane: the cluster
            # is tilted with the ground, lam = -(60 deg + slope).
            return self._mode_D, [0.0, 0.0, beta, 0.0, 0.0, beta], -_PI_3 - beta
        return self._mode_S, [0.0, 0.0, beta], None

    def _trim(self, mode, beta, theta_ref):
        """Stationary leg angle and input at a body pitch (cached)."""
        key = (mode, round(beta / 0.004), round(theta_ref / 0.004))
        hit = self._trim_cache.get(key)
        if hit is None:
            md, par, lam_lock = self._mode_setup(mode, key[1] * 0.004)
            z_eq, u_eq = md.trim(par, key[2] * 0.004,
                                 lam_guess=0.0 if lam_lock is None else lam_lock)
            hit = (float(z_eq[4]), u_eq)
            if len(self._trim_cache) > 4000:
                self._trim_cache.clear()
            self._trim_cache[key] = hit
        return hit

    def _ltv_models(self, mode, z0, beta, directive=None):
        """
        One model per prediction stage, plus the contact-force rows.
        Returns ((Ad, Bd, cd), rows).

        The stages are linearised along the previous prediction shifted
        to now.  When there is none (first tick, a contact mode just
        changed) they are linearised at the measured state, or, while a
        planned step runs (`directive`), along the step plan's reference
        for the phase.
        """
        md, par, lam_lock = self._mode_setup(mode, beta)
        N = self.N
        cache = self._ltv_cache
        planned = directive is not None
        if planned and directive.lam_lock is not None:
            lam_lock = directive.lam_lock
        prev_ok = (self.solve_ok and self.z_traj is not None
                   and self._lin_mode == mode)
        self._lin_mode = mode
        if planned and not prev_ok:
            # First tick of a phase: along the step plan's reference.
            Zl = directive.z_ref[:-1].copy()
            Ul = directive.u_ref.copy()
            Zl[0] = z0
        elif prev_ok and (planned or cache is not None):
            a = self.control_period / self.dt
            Zl = self.z_traj[:-1] + a * (self.z_traj[1:] - self.z_traj[:-1])
            Ul = self.u_traj.copy()
            Zl[0] = z0
        else:
            Zl = np.tile(z0, (N, 1))
            Ul = np.zeros((N, NU))
        # The model holds at any angle; outside a planned step the clamp
        # only guards against a wild previous plan.
        c = 2.4 if planned else self.lin_clip
        Zl[:, 2] = np.clip(Zl[:, 2], -c, c)
        Zl[:, 4] = np.clip(Zl[:, 4], -c, c) if lam_lock is None else lam_lock
        Zl[:, [3, 5]] = np.clip(Zl[:, [3, 5]], -self.ltv_rate_clip,
                                self.ltv_rate_clip)
        if lam_lock is not None:
            Zl[:, 5] = 0.0
        Ul[:, 0] = np.clip(Ul[:, 0], -self.u_d_max, self.u_d_max)
        Ul[:, 1] = np.clip(Ul[:, 1], -self.u_t_max, self.u_t_max)

        # Reuse the last linearisation while the plan has barely moved.
        if (not planned and cache is not None and cache[0] == mode
                and abs(cache[1] - beta) < 0.003
                and np.abs(cache[2][:, [2, 4]] - Zl[:, [2, 4]]).max() < 0.01
                and np.abs(cache[2][:, [1, 3, 5]] - Zl[:, [1, 3, 5]]).max() < 0.15
                and np.abs(cache[3] - Ul).max() < 0.1):
            return cache[4], cache[5]

        A, B, cc, Fz, Fu, Fc = md.lin_traj(Zl, Ul, par, forces=True)
        models = discretize_batch(A, B, cc, self.dt)
        rows = None
        if self.use_rows:
            mu = self.mu
            if mode == ContactMode.FOUR_WD:       # forces [N1, T1, N2]
                comb = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0],
                                 [mu, -1.0, mu], [mu, 1.0, mu]])
                # A planned weight transfer unloads one wheel on purpose.
                n_min = self.plan_n_min if planned else self.n_min_double
                low = np.array([n_min, n_min, 0.0, 0.0])
            else:                                  # forces [N, T]
                comb = np.array([[1.0, 0.0], [mu, -1.0], [mu, 1.0]])
                low = np.array([self.n_min_single, 0.0, 0.0])
            G = np.einsum('cf,kfj->kcj', comb, Fz)
            H = np.einsum('cf,kfj->kcj', comb, Fu)
            g = low[None, :] - np.einsum('cf,kf->kc', comb, Fc)
            if planned and mode != ContactMode.FOUR_WD:
                # Tread edge behind the landed wheel (s >= s_min) and the
                # next riser in front of it (s <= s_max).
                for bound, sign in ((directive.s_min, 1.0), (directive.s_max, -1.0)):
                    if bound is None:
                        continue
                    Gs = np.zeros((N, 1, NX))
                    Gs[:, 0, 0] = sign
                    G = np.concatenate([G, Gs], axis=1)
                    H = np.concatenate([H, np.zeros((N, 1, NU))], axis=1)
                    g = np.concatenate([g, np.full((N, 1), sign * bound)], axis=1)
            rows = (G, H, g)
        self._ltv_cache = None if planned else (mode, beta, Zl, Ul, models, rows)

        # Terminal cost: refresh when the end of the horizon has moved.
        pt = (mode, beta, Zl[-1, 2], Zl[-1, 4], planned)
        old = self._P_point
        if (old is None or old[0] != mode or abs(old[1] - beta) > 0.02
                or old[4] != planned
                or abs(old[2] - pt[2]) > math.radians(3.0)
                or abs(old[3] - pt[3]) > math.radians(3.0)):
            if planned:
                Q = self.Q_plan_4wd if mode == ContactMode.FOUR_WD \
                    else self.Q_plan_single
            else:
                Q = self.Q_4wd if mode == ContactMode.FOUR_WD else self.Q_single
            P = self._terminal_cost(mode, models[0][-1], models[1][-1], Q)
            self.qp.set_weights(Q, P)
            self._P_terminal = P
            self._P_point = pt
        self._lin_point = (None, None)      # the frozen model is stale now
        return models, rows

    def _apply_body_scale(self) -> bool:
        """
        Move the model's body mass scale to the current estimate (in steps
        of mass_bin, once the estimate has left the deadband).  Everything
        derived from the model is dropped.  Returns True on a change.
        """
        est = self.mass_est
        if est is None or not est.ready:
            return False
        if abs(est.kappa - self.hp.kappa) < self.mass_deadband:
            return False
        kq = round(est.kappa / self.mass_bin) * self.mass_bin
        if abs(kq - self.hp.kappa) < 1e-9:
            return False
        self.hp.set_body_scale(kq)
        self._trim_cache.clear()
        self._ltv_cache = None
        self._P_point = None
        return True

    def _edge_bounds(self, position, lam_raw, skip_x=None):
        """
        Wheel positions (odometry coordinates) between which the grounded
        wheel stays on its tread and clear of risers, from the mapped edges
        within reach of it.  Returns (s_min, s_max), None where free.

        Without this the wheel that has just landed 3 cm past a stair nose
        rolls back off it when a hard acceleration is commanded (the base
        of a balancing robot first rolls backward to lean forward).

        The bounds only forbid going further, they never ask the wheel to
        move: the map position of the hub is a centimetre uncertain.  For
        the same reason an edge counts as behind the wheel until the wheel
        centre is half a wheel radius short of it (a wheel centre cannot
        be nearer a riser it faces than its radius).  `skip_x`: map
        position of an edge the caller bounds by other means.
        """
        cr, cw = self.hp.p.R, self.hp.p.r
        wheel_x = self.x_map - cr * math.sin(lam_raw)
        lo = hi = None
        for e in self.tmap.landmarks():
            if abs(e.step) < self.guard_min_step:
                continue
            if skip_x is not None and abs(e.x - skip_x) < 0.04:
                continue
            dx = wheel_x - e.x                  # > 0: the wheel is past the edge
            if abs(dx) > self.guard_reach:
                continue
            if e.step > 0.0 and dx > -0.5 * cw:     # tread edge behind the wheel
                b = position - max(0.0, dx - self.guard_margin)
                lo = b if lo is None else max(lo, b)
            elif e.step > 0.0:                      # riser ahead
                b = position + max(0.0, -dx - cw - self.guard_clearance)
                hi = b if hi is None else min(hi, b)
            elif dx < 0.5 * cw:                     # drop ahead
                b = position + max(0.0, -dx - self.guard_drop_margin)
                hi = b if hi is None else min(hi, b)
            else:                                   # riser behind (stepped down)
                b = position - max(0.0, dx - cw - self.guard_clearance)
                lo = b if lo is None else max(lo, b)
        return lo, hi

    # ------------------------------------------------------------------
    # Main tick
    # ------------------------------------------------------------------

    def update(self, measured_pitch, measured_pitch_rate,
               position, forward_velocity, yaw_rate, sim_time, dt,
               ref=None):
        self._sim_time = sim_time
        if ref is None:
            ref = StateReference(pitch=self._requested_lean)
        self.target_lean = ref.pitch
        self.target_pitch = ref.pitch

        theta = PITCH_SIGN * measured_pitch
        theta_dot = PITCH_SIGN * measured_pitch_rate

        # --- Safety reflex: cut torque when clearly fallen ---
        if abs(theta) > self.theta_cutoff:
            self.fallen = True
        if self.fallen:
            self._left_torque = self._right_torque = 0.0
            self._trip_L = self._trip_R = 0.0
            return 0.0, 0.0

        if sim_time < self.next_control_time:
            return self._left_torque, self._right_torque
        self.next_control_time = sim_time + self.control_period
        T = self.control_period

        # --- Leg geometry from the hub encoders ---
        a_L = grounded_wheel_offset(theta, self._phi_L)
        a_R = grounded_wheel_offset(theta, self._phi_R)
        # Plain average: the contact midpoint, which is the physical leg
        # for the MPC during an asymmetric transition, where the two sides
        # are legitimately up to 60 deg apart and start 120 deg apart at
        # the tie (a circular mean reads the first half of a transition as
        # a tie).  Outside a transition, sides more than 90 deg apart are
        # straddling the +-60 deg wrap boundary a few degrees apart (the
        # hubs drift apart mid-roll on a step), and the circular mean is
        # the physical one: a_L = -52, a_R = +58 is a leg at 57, not 3.
        in_transition = self._last_out is not None and self._last_out.transitioning
        if not in_transition and abs(a_L - a_R) > 1.5 * _PI_3:
            lam_raw = -(a_L + 0.5 * wrap120(a_R - a_L))
        else:
            lam_raw = -0.5 * (a_L + a_R)
        # Leg angle to the FRONT lower wheel, the pivot of a stair step,
        # in (-120, 0].  Its wrap boundary is at 0 (pivot wheel straight
        # under the hub), which the cluster crosses mid-roll with the two
        # encoders a hair apart, so the sides are combined with a circular
        # mean: one side at 0.1 deg and the other at 119.9 deg is 0, not
        # 60 (that jump put the planner's leg tracker on the wrong branch).
        af_L = a_L if a_L >= 0.0 else a_L + 2.0 * _PI_3
        af_R = a_R if a_R >= 0.0 else a_R + 2.0 * _PI_3
        lam_pivot = -(af_L + 0.5 * wrap120(af_R - af_L))
        lam_dot_raw = theta_dot - 0.5 * (self._phid_L + self._phid_R)
        self._lam_raw = lam_raw

        # --- Terrain map: probe scans located on the terrain ---
        x_hub = self.hub_odom.update(position, -a_L, -a_R, self._slope)
        offsets, heights = self._probe
        if heights is not None and heights is not self._last_scan:
            self.tmap.update(x_hub, offsets, heights)
            self._last_scan = heights
        self.x_map = self.tmap.locate(x_hub)

        # --- Planned steps ---
        dv = None
        if self.executor is not None:
            last = self._last_out
            steady = last is None or not (last.transitioning or last.flipping
                                          or last.settling)
            dv = self.executor.update(
                sim_time, T, position, forward_velocity, theta, theta_dot,
                lam_raw, lam_dot_raw, self.x_map, self.tmap,
                self.planner.mode == DriveMode.TWO_WD and steady, steady,
                self._velocity_command)
            # No emergency flip with the wheel within a few centimetres of a
            # tread edge: rotating the cluster there throws it off the step.
            near_edge = any(b is not None and abs(position - b) < 0.06
                            for b in self._guard)
            self.planner.inhibit_flip = dv.inhibit_flip or near_edge
            self.planner.hold_relatch = dv.active
            if dv.request_2wd:
                self.planner.request_mode(DriveMode.TWO_WD, sim_time)
        self._directive = dv
        plan_active = dv is not None and dv.active

        # --- Event layer ---
        peak_theta = 0.0
        if self.z_traj is not None:
            k = int(np.argmax(np.abs(self.z_traj[:, 2])))
            peak_theta = float(self.z_traj[k, 2])
        t_dist, t_height, _ = self._terrain
        out = self.planner.update(sim_time, theta, theta_dot,
                                  self._phi_L, self._phi_R,
                                  predicted_peak_theta=peak_theta,
                                  lam=lam_raw, lam_dot=lam_dot_raw,
                                  lam_pivot=lam_pivot,
                                  v_cmd=self._velocity_command,
                                  v_meas=forward_velocity,
                                  terrain_dist=t_dist, terrain_height=t_height)
        self._last_out = out
        mode = dv.mode if plan_active else self._select_mode(a_L, a_R, out)

        # --- Prediction model: time-varying on the terrain-aware model in
        #     normal operation; the frozen flat-ground model while one of
        #     the hand-written step manoeuvres or a flip is in charge
        #     (they are tuned against it) ---
        manoeuvre = (out.step_phase != StepPhase.NONE or out.step2_phase != 0
                     or out.flipping or out.settling)
        steady = not (manoeuvre or out.transitioning)
        self._update_slope(theta,
                           steady and self.planner.mode == DriveMode.FOUR_WD,
                           steady and self.planner.mode == DriveMode.TWO_WD)
        ltv = plan_active or (self.ltv and not manoeuvre)
        beta = self._slope if (ltv and not plan_active) else 0.0
        self._ltv_active = ltv
        lam_lock = self._mode_setup(mode, beta)[2] if ltv else None
        if plan_active and dv.lam_lock is not None:
            lam_lock = dv.lam_lock

        # --- State estimate in planar coordinates ---
        if mode == ContactMode.SINGLE_CONTACT:
            lam, lam_dot = lam_raw, lam_dot_raw
            if plan_active:
                lam = dv.lam_branch + wrap120(lam_raw - dv.lam_branch)
            elif out.lam_ref is not None:
                # Unwrap the 120-deg periodic leg angle onto the branch of
                # the reference so a full roll over the pivot is continuous.
                lam = out.lam_ref + wrap120(lam_raw - out.lam_ref)
        else:
            lam, lam_dot = (0.0 if lam_lock is None else lam_lock), 0.0
        z0 = np.array([position, forward_velocity, theta, theta_dot, lam, lam_dot])
        self.z0 = z0

        # --- Body mass scale: learn every tick, follow outside plan phases
        #     (the executor asks for it between phases) ---
        if self.mass_est is not None:
            valid = not (out.transitioning or out.flipping or out.settling
                         or manoeuvre or self.fallen)
            self.mass_est.update(theta, theta_dot, forward_velocity, lam, lam_dot,
                                 self.u[0], self.u[1],
                                 0.5 * (self._phid_L + self._phid_R), valid)
            if not plan_active:
                self._apply_body_scale()

        # --- Position / velocity reference (controller owned) ---
        driving = abs(self._velocity_command) > 1e-4
        if out.reset_position:
            self.target_position = position
        if plan_active:
            # The step plan holds the wheel where the phase began.
            v_cmd = 0.0
            self.target_position = float(dv.z_ref[0, 0])
            self._holding = True
        elif dv is not None and dv.hold_at is not None:
            # Stopping at the stance point in front of a step.
            v_cmd = 0.0
            self.target_position = dv.hold_at
            self._holding = True
        elif out.freeze_position or out.hold_for_drop:
            # Hold the position where the hold began (latched once).
            v_cmd = 0.0
            if not self._holding:
                self.target_position = position
                self._holding = True
        else:
            if self._holding:
                # Release: restart the reference from wherever we are, the
                # odometry may have drifted while a wheel was blocked.
                self.target_position = position
            self._holding = False
            v_cmd = self._velocity_command
            if v_cmd > 0.0:
                v_cmd = min(v_cmd, out.v_cap)
                if dv is not None:
                    v_cmd = min(v_cmd, dv.v_cap)
            if self.accel_limit > 0.0 and abs(v_cmd) > abs(self._v_slew) \
                    and v_cmd * self._v_slew >= 0.0:
                # Setting off, the base first rolls the other way, by a
                # distance that grows with the acceleration: with a tread
                # edge (or a riser) close on that side, start gently.
                acc = self.accel_limit
                bound = self._guard[0] if v_cmd > 0.0 else self._guard[1]
                if bound is not None:
                    acc *= min(1.0, max(0.15, abs(position - bound)
                                        / self.guard_full_accel))
                step = acc * T
                v_cmd = self._v_slew + max(-step, min(step, v_cmd - self._v_slew))
            if driving:
                self.target_position += v_cmd * T
                self._was_driving = True
            elif self._was_driving:
                self.target_position = position
                self._was_driving = False
        if out.step_phase == StepPhase.ROLL:
            # The pivot wheel is blocked by the riser and spins freely, so
            # the wheel odometry is meaningless: pin the position states.
            z0[0] = self.target_position
            z0[1] = 0.0
        elif out.pin_odometry:
            # 2WD step: the position reference cannot be trusted (wheel
            # slip), but real base drift must still be braked - pin the
            # position and feed the velocity through, clipped against
            # slip spikes.
            z0[0] = self.target_position
            z0[1] = float(np.clip(forward_velocity, -1.0, 1.0))

        self._v_slew = v_cmd
        theta_ref = PITCH_SIGN * ref.pitch
        theta_rate_ref = PITCH_SIGN * ref.pitch_rate
        if out.theta_ref is not None:
            theta_ref, theta_rate_ref = out.theta_ref, 0.0
        lam_rate_ref = 0.0
        u_trim = None
        if plan_active:
            lam_ref = float(dv.z_ref[0, 4])
        elif out.lam_ref is not None:
            lam_ref, lam_rate_ref = out.lam_ref, out.lam_rate
        elif ltv:
            # Stationary point of the terrain-aware model: on a slope the
            # leg leans into it and the input carries the weight.
            lam_ref, u_trim = self._trim(mode, beta, theta_ref)
        elif mode == ContactMode.SINGLE_CONTACT:
            lam_ref = self.plant.equilibrium_leg_angle(theta_ref)
        else:
            lam_ref = 0.0

        # --- Model for this tick ---
        rows = None
        if ltv:
            (Ad, Bd, cd), rows = self._ltv_models(
                mode, z0, beta, dv if plan_active else None)
            self._Ad, self._Bd, self._cd = Ad[0], Bd[0], cd[0]
            self._mode = mode
            self._guard = (None, None)
            if (self.edge_guard and rows is not None and not plan_active
                    and mode == ContactMode.SINGLE_CONTACT
                    and not out.transitioning):
                # The map position of the hub jitters by the 1 cm ray
                # spacing; odometry is smooth.  The bounds are in odometry
                # coordinates, so they are nearly constant and can be
                # averaged (a jump is a slip correction: taken at once).
                floor = dv.s_floor if dv is not None else None
                raw = self._edge_bounds(
                    position, lam_raw,
                    dv.taken_x if floor is not None else None)
                smooth = []
                for b, prev in zip(raw, self._guard_prev):
                    if b is not None and prev is not None and abs(b - prev) < 0.03:
                        b = prev + (T / 0.25) * (b - prev)
                    smooth.append(b)
                self._guard_prev = tuple(smooth)
                # The edge just stepped: from the executor (exact), not
                # from the map.
                if floor is not None:
                    smooth[0] = floor if smooth[0] is None else max(smooth[0], floor)
                self._guard = tuple(smooth)
                G, H, g = rows
                for bound, sign in ((self._guard[0], 1.0), (self._guard[1], -1.0)):
                    if bound is None:
                        continue
                    k = self.guard_gain * sign
                    Gs = np.zeros((self.N, 1, NX))
                    Gs[:, 0, 0] = k
                    G = np.concatenate([G, Gs], axis=1)
                    H = np.concatenate([H, np.zeros((self.N, 1, NU))], axis=1)
                    g = np.concatenate([g, np.full((self.N, 1), k * bound)],
                                       axis=1)
                rows = (G, H, g)
            else:
                self._guard_prev = (None, None)
        else:
            self._ltv_cache = None
            self._P_point = None
            self._lin_mode = None
            self._guard = (None, None)
            self._guard_prev = (None, None)
            clip = self.step_lin_clip if out.force_single_contact else None
            self._update_model(mode, lam, theta, clip=clip)
            Ad, Bd, cd = self._Ad, self._Bd, self._cd
        self.qp.theta_max = (self.step_pitch_limit if out.relax_limits
                             else self.theta_soft_limit)
        if plan_active:
            self.qp.theta_max = dv.pitch_limit

        z_ref = np.zeros((self.N + 1, NX))
        for k in range(self.N + 1):
            z_ref[k] = [self.target_position + v_cmd * k * self.dt, v_cmd,
                        theta_ref, theta_rate_ref,
                        lam_ref + lam_rate_ref * k * self.dt, lam_rate_ref]
        if plan_active:
            z_ref = dv.z_ref.copy()
        self.z_ref0 = z_ref[0]
        if plan_active:
            u_ref = np.clip(dv.u_ref, [-self.u_d_max, -self.u_t_max],
                            [self.u_d_max, self.u_t_max])
        elif u_trim is not None:
            u_ref = np.clip(u_trim, [-self.u_d_max, -self.u_t_max],
                            [self.u_d_max, self.u_t_max])
        else:
            u_ref = self._equilibrium_input(z_ref[0])
        if out.flipping:
            u_ref[1] = 0.0
        self.u_ref = u_ref[0] if u_ref.ndim == 2 else u_ref

        # --- Input bounds ---
        u_min = np.array([-self.u_d_max, -self.u_t_max])
        u_max = np.array([self.u_d_max, self.u_t_max])
        if out.flipping:
            u_min[1] = u_max[1] = 0.0      # hub torque owned by the flip PD
        if out.limit_drive:
            # Forward only, with a bias that keeps the pivot wheel pressed
            # against the riser; never back away from it to help the pitch.
            u_min[0], u_max[0] = 0.0, self.step_drive_limit
            u_ref[0] = self.step_press_torque
            if out.pin_drive:
                # Leaning to climb: the drive only damps backward drift of
                # the base, so the pivot wheel stays at the riser without
                # ever being driven into it (a constant press shoves the
                # base into the riser at the end of the lean and the jolt
                # throws the body past its lean; a free wheel lets the
                # base roll back 10 cm and the roll starts short).
                pin = min(self.step_lean_press,
                          max(0.0, -self.step_lean_damping * forward_velocity))
                u_min[0] = u_max[0] = pin
        if out.press_drive:
            # 2WD step catch: bias the drive reference forward (bounds
            # stay free) so the solution leans toward walking the base
            # onto the tread instead of letting the leg pull's reaction
            # roll the landed wheel back off its edge.
            u_ref[0] = self.step2_press
        if out.force_single_contact:
            # Rolling over the pivot: moderate hub torque so a lagging leg
            # reference cannot yank the body.
            u_min[1], u_max[1] = -self.step_hub_limit, self.step_hub_limit
        if rows is not None:
            # The model's own normal forces replace the tipping rule.
            tip_max = np.inf
            kappa = 0.0
        elif mode == ContactMode.FOUR_WD and not out.flipping and (
                not out.relax_limits or out.keep_tipping):
            tip_max = self.tip_safety * self.params.tipping_torque
            kappa = self.kappa_tip
        else:
            tip_max = np.inf
            kappa = 0.0

        # --- Solve ---
        u_traj, z_traj, ok = self.qp.solve(z0, Ad, Bd, cd,
                                           z_ref, u_ref, u_min, u_max,
                                           kappa=kappa, tip_max=tip_max,
                                           rows=rows)
        self.solve_ok = ok
        self.max_solve_ms = max(self.max_solve_ms, self.qp.last_solve_ms)
        if u_traj is None:
            u = np.zeros(NU)
        elif ok:
            u = u_traj[0].copy()
            self.u_traj, self.z_traj = u_traj, z_traj
            self._plan_index = 0
        else:
            # Solver failed: fall back to the previous plan, shifted.
            self._plan_index = min(self._plan_index + 1, self.N - 1)
            u = self.u_traj[self._plan_index].copy() if self.u_traj is not None \
                else np.zeros(NU)
        u[0] = float(np.clip(u[0], -self.u_d_max, self.u_d_max))
        u[1] = float(np.clip(u[1], -self.u_t_max, self.u_t_max))
        self.u = u

        # --- Yaw PI (differential drive torque) ---
        yaw_err = yaw_rate - self.yaw_rate_setpoint
        self._yaw_int += yaw_err * T
        int_lim = self.tau_drive * 0.5 / max(self.yaw_ki, 1e-9)
        self._yaw_int = float(np.clip(self._yaw_int, -int_lim, int_lim))
        yaw_corr = self.yaw_kp * yaw_err + self.yaw_ki * self._yaw_int
        left = 0.5 * u[0] - yaw_corr
        right = 0.5 * u[0] + yaw_corr
        self._left_torque = float(np.clip(left, -self.tau_drive, self.tau_drive))
        self._right_torque = float(np.clip(right, -self.tau_drive, self.tau_drive))

        # --- Hub torques: symmetric from MPC, antisymmetric from the leg PD ---
        if out.flipping:
            ff = self.I_triplet_side * 0.0
            tL = (self.flip_kp * (out.phi_ref_L - self._phi_L)
                  + self.flip_kd * (out.phi_rate_L - self._phid_L) + ff)
            tR = (self.flip_kp * (out.phi_ref_R - self._phi_R)
                  + self.flip_kd * (out.phi_rate_R - self._phid_R) + ff)
        else:
            phi_diff = 0.5 * (self._phi_L - self._phi_R)
            phid_diff = 0.5 * (self._phid_L - self._phid_R)
            ref_diff = 0.5 * (out.phi_ref_L - out.phi_ref_R)
            rate_diff = 0.5 * (out.phi_rate_L - out.phi_rate_R)
            tau_a = (self.leg_kp * (ref_diff - phi_diff)
                     + self.leg_kd * (rate_diff - phid_diff))
            if mode == ContactMode.SINGLE_CONTACT:
                # Each leg carries half the robot; hold it against gravity.
                p = self.params
                lam_L, lam_R = -a_L, -a_R
                tau_a += 0.25 * p.m_total * p.g * p.R * (
                    math.sin(lam_L) - math.sin(lam_R))
            tL = 0.5 * u[1] + tau_a
            tR = 0.5 * u[1] - tau_a
        self._trip_L = float(np.clip(tL, -self.tau_trip, self.tau_trip))
        self._trip_R = float(np.clip(tR, -self.tau_trip, self.tau_trip))

        return self._left_torque, self._right_torque
