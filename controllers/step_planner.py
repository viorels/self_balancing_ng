"""
Step planner: a statically balanced way up (or down) a riser in 2WD.

The manoeuvre is planned over its whole duration from the measured riser
height, on the terrain-aware model (controllers/hybrid_plant.py).  Every
reference point is an equilibrium of the model in the contact mode of its
phase, so the robot can stop anywhere along the plan and nothing depends
on arriving with the right momentum.

Climbing a riser of height h (wheel A on the floor, B the wheel in front of
and above the hub, see the sketch):

  SWEEP     one wheel rolling (mode 'S' on A).  The cluster rotates forward
            until B rests on the tread; the body leans BACK just enough to
            keep the centre of mass over A.
  TRANSFER  double support (mode 'D', A on the floor, B on the tread; the
            cluster is locked).  The body leans FORWARD until the centre of
            mass is over B and A carries nothing.
  RISE      one wheel rolling (mode 'S' on B).  The cluster rotates on,
            lifting the hub over B; the body comes back upright, the
            centre of mass staying over B.  The robot ends in a normal 2WD
            stance one wheel on, on the tread.

            body                 .                    |
             \\                  /                     |
        C    (hub)         C  (hub)--B___         (hub)
              | \\ B           /      |tread          |
        ______A_____|     ___A______|            ___B___
            SWEEP           TRANSFER              RISE

Going down is the same sequence mirrored in time: the cluster rotates
forward until B rests on the lower ground (body leaning back), the weight
moves forward onto B, and the cluster rotates on until the hub is over B.

Two geometric conditions decide where A must stand (its gap g to the
riser), both checked here:

  * the cluster plate (its edge runs outside the line between two wheel
    centres) must clear the stair nose when B lands, which needs A far
    enough BACK from the riser;
  * B must land on the tread with some margin past the nose, which needs
    A close enough.

For risers near 1.5 R the two leave no gap between them and the step is
reported infeasible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .mpc_plant import NX, NU, ContactMode

_PI_3 = math.pi / 3.0
_2PI_3 = 2.0 * math.pi / 3.0


def _minjerk(tau):
    """Minimum-jerk interpolation s(tau), ds/dtau on [0, 1]."""
    tau = min(max(tau, 0.0), 1.0)
    s = 10.0 * tau ** 3 - 15.0 * tau ** 4 + 6.0 * tau ** 5
    sd = 30.0 * tau ** 2 - 60.0 * tau ** 3 + 30.0 * tau ** 4
    return s, sd


@dataclass
class StepGeometry:
    """Where the wheels stand for a riser of height h (negative: a drop)."""
    h: float
    lam_touch: float       # leg angle of the stance wheel when B touches
    wheel_dx: float        # horizontal distance between the two wheel centres
    gap_min: float         # stance-wheel gap to the riser: plate clears the nose
    gap_max: float         # ... and B still lands with margin
    gap: float             # chosen gap
    feasible: bool
    reason: str = ''


@dataclass
class Phase:
    name: str
    mode: ContactMode
    duration: float
    t: np.ndarray                  # knot times (s), from the phase start
    z: np.ndarray                  # (n, NX) reference; s is relative to the start
    u: np.ndarray                  # (n, NU) equilibrium input
    forces: np.ndarray             # (n, nf) contact forces at the reference
    lam_end: float                 # leg angle the phase ends at
    theta_end: float

    def sample(self, t):
        """Reference (z, u) at time t; held at the last knot after the end."""
        t = min(max(t, 0.0), self.duration)
        z = np.array([np.interp(t, self.t, self.z[:, k]) for k in range(NX)])
        u = np.array([np.interp(t, self.t, self.u[:, k]) for k in range(NU)])
        if t >= self.duration:
            z[[1, 3, 5]] = 0.0
        return z, u

    def time_of(self, coord, value):
        """Phase time at which the (monotonic) reference coordinate `coord`
        of z passes `value`; clipped to the phase."""
        ref = self.z[:, coord]
        if ref[-1] < ref[0]:
            return float(np.interp(-value, -ref, self.t))
        return float(np.interp(value, ref, self.t))


@dataclass
class StepPlan:
    geometry: StepGeometry
    phases: list = field(default_factory=list)
    peak_drive: float = 0.0        # |u_d| along the plan (Nm)
    peak_hub: float = 0.0          # |u_t| along the plan (Nm)
    min_normal: float = 0.0        # smallest normal force of a loaded wheel (N)
    friction_use: float = 0.0      # largest |T| / (mu N)
    feasible: bool = True
    reason: str = ''

    @property
    def duration(self):
        return sum(p.duration for p in self.phases)

    def summary(self):
        g = self.geometry
        if g.h > 0.0:
            lines = [f"riser {g.h * 100:.1f} cm: stance wheel rim "
                     f"{g.gap * 100:.1f} cm from the riser (allowed "
                     f"{g.gap_min * 100:.1f} to {g.gap_max * 100:.1f} cm)"]
        else:
            lines = [f"drop {-g.h * 100:.1f} cm: stance wheel centre "
                     f"{g.gap * 100:.1f} cm back from the edge (allowed "
                     f"{g.gap_min * 100:.1f} to {g.gap_max * 100:.1f} cm)"]
        for p in self.phases:
            lines.append(
                f"  {p.name:8s} {p.duration:4.1f} s  leg "
                f"{math.degrees(p.z[0, 4]):+6.1f} -> {math.degrees(p.lam_end):+6.1f} deg"
                f"  pitch {math.degrees(p.z[0, 2]):+6.1f} -> "
                f"{math.degrees(p.theta_end):+6.1f} deg")
        lines.append(f"  total {self.duration:.1f} s, peak drive {self.peak_drive:.2f} Nm,"
                     f" peak hub {self.peak_hub:.2f} Nm, friction used "
                     f"{self.friction_use * 100:.0f}%"
                     + ('' if self.feasible else f"  INFEASIBLE: {self.reason}"))
        return "\n".join(lines)


class StepPlanner:
    """Builds StepPlans on the terrain-aware model."""

    def __init__(self, hybrid_plant, config):
        self.hp = hybrid_plant
        self.P = hybrid_plant.p
        m = config.mpc
        self.S = hybrid_plant.mode('S', 0)
        self.D = hybrid_plant.mode('D', 0, 2)
        self.flat_S = [0.0, 0.0, 0.0]
        self.flat_D = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.plate_offset = m.plan_plate_offset
        self.plate_margin = m.plan_plate_margin
        self.land_margin = m.plan_land_margin
        self.rate = m.plan_rate                 # rad/s, mean rate of a phase
        self.t_min = m.plan_phase_min
        self.lean_margin = m.plan_lean_margin   # rad past "weight on B"
        self.mu = config.terrain.ground_friction * m.friction_safety
        self.u_d_max = 2.0 * config.motor.max_torque * (1.0 - m.yaw_reserve)
        self.u_t_max = 2.0 * m.triplet_torque_max * (1.0 - m.leg_reserve)
        self.h_min = m.plan_min_height
        self.dt_knot = 0.02

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def geometry(self, h: float, gap: float | None = None) -> StepGeometry:
        """
        Stance for a riser (h > 0) or a drop (h < 0).

        `gap` is the distance from the stance wheel's rim to the riser face
        when climbing, or from the stance wheel's centre back from the
        nose when descending; None picks the middle of the allowed range.
        """
        R, r = self.P.R, self.P.r
        L = math.sqrt(3.0) * R
        a = abs(h)
        if a >= 0.98 * L:
            return StepGeometry(h, 0.0, 0.0, 0.0, 0.0, 0.0, False,
                                "riser taller than the cluster can span")
        dx = math.sqrt(L * L - a * a)
        e = self.plate_offset + self.plate_margin
        if h > 0.0:
            lam_touch = _PI_3 - math.asin(a / L)
            # Nose outside the plate edge (the A-B chord pushed out by e).
            g_min = max(0.01, (e * L + dx * (a - r)) / a - r)
            # B's contact lands land_margin past the nose.
            g_max = dx - r - self.land_margin
        else:
            lam_touch = _PI_3 + math.asin(a / L)
            # Stance wheel on the upper tread, its centre `gap` behind the
            # nose: contact still on the tread, B clear of the riser face,
            # and the plate clear of the nose.
            g_min = self.land_margin
            g_max = min(dx - r - 0.01, (dx * r - e * L) / a)
        feasible = g_max - g_min >= 0.004
        if gap is None:
            gap = 0.5 * (g_min + g_max)
        reason = '' if feasible else (
            f"no stance clears both the stair nose (gap at least "
            f"{g_min * 100:.1f} cm) and the landing margin (at most "
            f"{g_max * 100:.1f} cm) with 4 mm to spare")
        return StepGeometry(h, lam_touch, dx, g_min, g_max, gap, feasible, reason)

    # ------------------------------------------------------------------
    # Plan
    # ------------------------------------------------------------------

    def _phase_S(self, name, lam0, lam1, theta_guess):
        """Single contact: the leg sweeps lam0 -> lam1 along the equilibria."""
        T = max(self.t_min, abs(lam1 - lam0) / self.rate)
        t = np.arange(0.0, T + 1e-9, self.dt_knot)
        z = np.zeros((len(t), NX))
        u = np.zeros((len(t), NU))
        f = np.zeros((len(t), 2))
        th = theta_guess
        for n, tk in enumerate(t):
            sm, _ = _minjerk(tk / T)
            lam = lam0 + (lam1 - lam0) * sm
            z_eq, u_eq = self.S.trim(self.flat_S, lam=lam, theta_guess=th)
            th = z_eq[2]
            z[n], u[n] = z_eq, u_eq
            f[n] = self.S.forces(z_eq, u_eq, self.flat_S)
        z[:, 3] = np.gradient(z[:, 2], self.dt_knot)
        z[:, 5] = np.gradient(z[:, 4], self.dt_knot)
        z[[0, -1], 3] = 0.0
        z[[0, -1], 5] = 0.0
        return Phase(name, ContactMode.SINGLE_CONTACT, float(t[-1]), t, z, u, f,
                     float(z[-1, 4]), float(z[-1, 2]))

    def _phase_D(self, name, lam_lock, theta0, theta1):
        """Double support: the body pitch moves theta0 -> theta1."""
        T = max(self.t_min, abs(theta1 - theta0) / self.rate)
        t = np.arange(0.0, T + 1e-9, self.dt_knot)
        z = np.zeros((len(t), NX))
        u = np.zeros((len(t), NU))
        f = np.zeros((len(t), 3))
        for n, tk in enumerate(t):
            sm, _ = _minjerk(tk / T)
            th = theta0 + (theta1 - theta0) * sm
            z_eq, u_eq = self.D.trim(self.flat_D, th, lam_guess=lam_lock)
            z[n], u[n] = z_eq, u_eq
            f[n] = self.D.forces(z_eq, u_eq, self.flat_D)
        z[:, 3] = np.gradient(z[:, 2], self.dt_knot)
        z[[0, -1], 3] = 0.0
        return Phase(name, ContactMode.FOUR_WD, float(t[-1]), t, z, u, f,
                     lam_lock, float(z[-1, 2]))

    def plan(self, h: float, gap: float | None = None) -> StepPlan:
        """
        Plan for a riser (h > 0) or a drop (h < 0), starting from an
        upright 2WD stance with the stance wheel at `gap` (see geometry()).
        """
        geo = self.geometry(h, gap)
        plan = StepPlan(geo)
        if abs(h) < self.h_min:
            plan.feasible, plan.reason = False, "too small to need a step"
            return plan
        # SWEEP on the stance wheel A until B touches.
        sweep = self._phase_S('SWEEP', 0.0, geo.lam_touch, 0.0)
        # Leg angle seen from B in the double stance (B is the front wheel).
        lam_B = geo.lam_touch - _2PI_3
        z_B, _ = self.S.trim(self.flat_S, lam=lam_B, theta_guess=0.5)
        theta_B = float(z_B[2]) + self.lean_margin
        transfer = self._phase_D('TRANSFER', lam_B, sweep.theta_end, theta_B)
        rise = self._phase_S('RISE', lam_B, 0.0, theta_B)
        # The rise starts from the transferred lean, slightly past balance.
        rise.z[0, 2] = theta_B
        plan.phases = [sweep, transfer, rise]

        # --- Checks along the plan ---
        u_all = np.vstack([p.u for p in plan.phases])
        plan.peak_drive = float(np.abs(u_all[:, 0]).max())
        plan.peak_hub = float(np.abs(u_all[:, 1]).max())
        n_min, fr = np.inf, 0.0
        for p in plan.phases:
            if p.mode == ContactMode.SINGLE_CONTACT:
                n_min = min(n_min, float(p.forces[:, 0].min()))
                fr = max(fr, float((np.abs(p.forces[:, 1])
                                    / (self.mu * p.forces[:, 0])).max()))
            else:
                # [N_front, T, N_rear]: the weight moves from rear to front,
                # so only the total has to carry the friction.
                tot = p.forces[:, 0] + p.forces[:, 2]
                n_min = min(n_min, float(tot.min()))
                fr = max(fr, float((np.abs(p.forces[:, 1]) / (self.mu * tot)).max()))
        plan.min_normal, plan.friction_use = n_min, fr
        reasons = []
        if not geo.feasible:
            reasons.append(geo.reason)
        if plan.peak_hub > self.u_t_max:
            reasons.append(f"hub torque {plan.peak_hub:.1f} Nm over the "
                           f"{self.u_t_max:.1f} Nm limit")
        if plan.peak_drive > self.u_d_max:
            reasons.append(f"drive torque {plan.peak_drive:.1f} Nm over the limit")
        if fr > 1.0:
            reasons.append("needs more friction than the ground gives")
        plan.feasible = not reasons
        plan.reason = "; ".join(reasons)
        return plan


# ============================================================================
# Executor: runs a StepPlan against the measured state
# ============================================================================

class ExecPhase:
    IDLE = 0
    APPROACH = 1       # driving to the stance point (and shifting to 2WD)
    SWEEP = 2
    TRANSFER = 3
    RISE = 4
    HOLD = 5           # stopped in front of something that cannot be stepped


@dataclass
class Directive:
    """What the executor asks of the tracking controller this tick."""
    phase: int = ExecPhase.IDLE
    # --- while approaching ---
    v_cap: float = float('inf')        # cap on the forward velocity command
    hold_at: float | None = None       # stop at this odometry position
    request_2wd: bool = False
    # --- while a plan phase is running ---
    active: bool = False
    mode: ContactMode = ContactMode.SINGLE_CONTACT
    lam_lock: float | None = None      # double support: the locked leg angle
    lam_branch: float = 0.0            # single: unwrap the measured leg onto this
    z_ref: np.ndarray | None = None    # (N+1, NX), s in odometry coordinates
    u_ref: np.ndarray | None = None    # (N, NU)
    s_min: float | None = None         # do not roll back past this (tread edge)
    s_max: float | None = None         # ... or forward past this (next riser)
    pitch_limit: float = 0.8
    inhibit_flip: bool = False
    # --- telemetry ---
    gap: float = 0.0
    height: float = 0.0


class ManoeuvreExecutor:
    """
    Decides when a step starts, feeds the plan's references to the tracker
    and moves through its phases on what the robot actually does:

      * the stance point is reached and held before anything starts;
      * SWEEP ends when the wheel has landed (the leg stops near the
        planned touch angle), not when the clock says so;
      * TRANSFER ends when the body has reached its lean;
      * the clock of a phase waits while the robot lags its reference.
    """

    def __init__(self, planner: StepPlanner, config, horizon: int, dt_pred: float):
        m = config.mpc
        self.planner = planner
        self.N = horizon
        self.dt = dt_pred
        self.R = planner.P.R
        self.r = planner.P.r
        self.h_max = m.plan_max_height
        self.brake = m.step_brake_decel
        self.v_min = m.plan_approach_speed
        self.shift_dist = m.step2_auto_distance
        self.settle_time = m.plan_settle_time
        self.pitch_limit = m.step_pitch_limit
        self.lag_tol = m.plan_lag_tolerance
        self.cooldown = m.plan_cooldown
        self.level_tol = math.radians(m.plan_level_tolerance_deg)
        self._plans = {}
        self.reset()

    def reset(self):
        self.phase = ExecPhase.IDLE
        self.plan = None
        self._t_phase = 0.0            # the phase's own clock (waits on lag)
        self._settled = 0.0
        self._s_hold = 0.0
        self._hold_at = None
        self._lam_lock = 0.0
        self._lam_scale = 1.0
        self._s_max = None
        self._s_max_room = None
        self._touch_ticks = 0
        self._cool_until = 0.0
        self._done_edges = []          # map positions of the edges already taken
        self.last_plan_ms = 0.0
        self.steps_done = 0
        self.aborts = 0

    # ------------------------------------------------------------------

    def _plan_for(self, h):
        key = round(h / 0.005)
        if key not in self._plans:
            import time
            t0 = time.perf_counter()
            self._plans[key] = self.planner.plan(key * 0.005)
            self.last_plan_ms = (time.perf_counter() - t0) * 1e3
        return self._plans[key]

    def _advance(self, ph, coord, measured, T, scale=1.0):
        """
        Move the phase clock.  It waits while the robot lags its reference
        by more than the tolerance, and jumps ahead when the robot leads by
        that much, so the reference never pulls back a motion that is
        already under way.  `coord` is the z index that leads the phase
        (leg angle or pitch), `scale` the stretch applied to that
        reference.
        """
        ref0, ref1 = ph.z[0, coord] * scale, ph.z[-1, coord] * scale
        direction = 1.0 if ref1 >= ref0 else -1.0
        z_now, _ = ph.sample(self._t_phase)
        lead = direction * (measured - z_now[coord] * scale)
        if lead >= -self.lag_tol:
            self._t_phase += T
        if lead > self.lag_tol:
            self._t_phase = max(self._t_phase,
                                ph.time_of(coord, measured / scale))

    def _reference(self, ph, s_hold, lam_scale=1.0):
        """Plan references over the tracker's horizon from the phase clock."""
        z_ref = np.zeros((self.N + 1, NX))
        u_ref = np.zeros((self.N, NU))
        for k in range(self.N + 1):
            z, u = ph.sample(self._t_phase + k * self.dt)
            z[0] = s_hold
            z[4] *= lam_scale
            z[5] *= lam_scale
            z_ref[k] = z
            if k < self.N:
                u_ref[k] = u
        return z_ref, u_ref

    def update(self, t, T, position, v, theta, theta_dot, lam_raw, lam_dot,
               x_map, tmap, two_wd, steady, v_cmd) -> Directive:
        """
        One control tick.

        position, v:   wheel odometry and its rate
        lam_raw:       leg angle of the lowest wheel (wrapped to +-60 deg)
        x_map, tmap:   hub position on the terrain map, and the map
        two_wd:        the cluster stands on one wheel per side
        steady:        no mode transition or flip in progress
        v_cmd:         the operator's velocity command
        """
        d = Directive(phase=self.phase)
        wrap = lambda a: (a + _PI_3) % _2PI_3 - _PI_3

        # ---------------- Running a plan ----------------
        if self.phase in (ExecPhase.SWEEP, ExecPhase.TRANSFER, ExecPhase.RISE):
            geo = self.plan.geometry
            ph = self.plan.phases[self.phase - ExecPhase.SWEEP]
            d.active = True
            d.inhibit_flip = True
            d.pitch_limit = self.pitch_limit
            d.height = geo.h
            d.mode = ph.mode

            if self.phase == ExecPhase.SWEEP:
                z_now, _ = ph.sample(self._t_phase)
                lam = z_now[4] + wrap(lam_raw - z_now[4])
                self._advance(ph, 4, lam, T)
                d.lam_branch = z_now[4]
                d.z_ref, d.u_ref = self._reference(ph, self._s_hold)
                # Landed: the leg has stopped near the planned touch angle.
                near = lam > geo.lam_touch - 0.07
                self._touch_ticks = self._touch_ticks + 1 \
                    if (near and abs(lam_dot) < 0.25) else 0
                late = self._t_phase >= ph.duration and near
                if self._touch_ticks >= 6 or (late and self._touch_ticks >= 2):
                    # The stance the robot actually landed in fixes the
                    # locked leg angle (it measures the real riser).
                    self._lam_lock = lam - _2PI_3
                    plan_lock = self.plan.phases[1].z[0, 4]
                    self._lam_scale = self._lam_lock / plan_lock
                    self.phase = ExecPhase.TRANSFER
                    self._t_phase = 0.0
            elif self.phase == ExecPhase.TRANSFER:
                self._advance(ph, 2, theta, T)
                d.lam_lock = self._lam_lock
                d.z_ref, d.u_ref = self._reference(ph, self._s_hold)
                d.z_ref[:, 4] = self._lam_lock
                d.z_ref[:, 5] = 0.0
                if self._t_phase >= ph.duration and abs(v) < 0.05 and \
                        theta >= ph.theta_end - 0.04 and abs(theta_dot) < 0.3:
                    self.phase = ExecPhase.RISE
                    self._t_phase = 0.0
                    self._s_hold = position
                    self._s_max = None if self._s_max_room is None else \
                        position + max(0.0, self._s_max_room)
            else:                                   # RISE
                z_now, _ = ph.sample(self._t_phase)
                lam_ref = z_now[4] * self._lam_scale
                lam = lam_ref + wrap(lam_raw - lam_ref)
                self._advance(ph, 4, lam, T, self._lam_scale)
                d.lam_branch = lam_ref
                d.z_ref, d.u_ref = self._reference(ph, self._s_hold,
                                                   self._lam_scale)
                # The landed wheel stands (wheel_dx - r - gap) past the nose.
                room = geo.wheel_dx - self.r - geo.gap if geo.h > 0 else 0.5
                d.s_min = self._s_hold - max(0.0, room - 0.015)
                d.s_max = self._s_max
                if self._t_phase >= ph.duration and abs(lam) < 0.12 \
                        and abs(theta) < 0.15:
                    self.phase = ExecPhase.IDLE
                    self.steps_done += 1
                    self._cool_until = t + self.cooldown
                    self._hold_at = None
            d.phase = self.phase
            return d

        # ---------------- Looking for the next step ----------------
        self.phase = ExecPhase.IDLE
        if v_cmd <= 0.05:
            self._hold_at = None
            self._settled = 0.0
            return d
        edge = tmap.next_edge(x_map - 0.01, min_step=self.planner.h_min)
        if edge is None:
            self._hold_at = None
            self._settled = 0.0
            return d
        dist = edge.x - x_map                      # hub to the edge
        plan = self._plan_for(edge.step)
        geo = plan.geometry
        # Stance wheel centre: under the hub, shifted by the leg.
        wheel_to_edge = dist + self.R * math.sin(lam_raw)
        if edge.step > 0.0:
            gap_now = wheel_to_edge - self.r        # rim to the riser face
        else:
            gap_now = wheel_to_edge                 # centre back from the nose
        climbable = plan.feasible and abs(edge.step) <= self.h_max
        if climbable:
            # Any stance inside the allowed range will do: a wheel that
            # already stands in it (after the previous step) stays there.
            lo, hi = geo.gap_min + 0.006, geo.gap_max - 0.006
            gap_goal = min(max(gap_now, lo), hi) if hi > lo else geo.gap
        else:
            gap_goal = max(geo.gap, 0.10)
        ds = gap_now - gap_goal                     # still to travel
        d.gap, d.height = gap_now, edge.step
        d.phase = self.phase = ExecPhase.APPROACH if climbable else ExecPhase.HOLD

        # Brake early enough to stop at the stance point.
        d.v_cap = max(self.v_min, math.sqrt(2.0 * self.brake * max(0.0, ds - 0.03)))
        if not two_wd:
            # Steps are taken in 2WD: shift down on the way in, once the
            # robot stands on level ground (the transition swings one wheel
            # of each side through the air and assumes a flat floor; begun
            # on a ramp or over its crest it falls).
            level = (abs(tmap.slope(x_map)) < self.level_tol
                     and abs(tmap.slope(x_map - 0.12)) < self.level_tol
                     and abs(tmap.slope(x_map + 0.12)) < self.level_tol)
            d.request_2wd = dist < self.shift_dist and level
            d.v_cap = min(d.v_cap, 2.0 * self.v_min)
            if ds < 0.10:
                d.hold_at = position + ds - 0.10
            return d
        if ds < 0.12:
            goal = position + ds
            self._hold_at = goal if self._hold_at is None else \
                self._hold_at + 0.1 * (goal - self._hold_at)
            d.hold_at = self._hold_at
        if not climbable:
            return d

        # Start once the robot stands still at the stance point.
        at_rest = (abs(ds) < 0.012 and abs(v) < 0.06 and abs(theta_dot) < 0.3
                   and abs(lam_raw) < 0.15 and steady)
        self._settled = self._settled + T if at_rest else 0.0
        if self._settled >= self.settle_time and t >= self._cool_until:
            self.plan = plan
            # The stance actually reached is the one the checks apply to.
            self.plan.geometry.gap = gap_now
            # Room for the landed wheel before the next riser on the tread.
            nxt = tmap.next_edge(edge.x + 0.03, min_step=self.planner.h_min)
            self._s_max = None
            if nxt is not None and nxt.step > 0.0 and edge.step > 0.0:
                landed = geo.wheel_dx - self.r - gap_now      # centre past the nose
                self._s_max_room = (nxt.x - edge.x) - landed - self.r - 0.01
            else:
                self._s_max_room = None
            self.phase = ExecPhase.SWEEP
            self._t_phase = 0.0
            self._s_hold = position
            self._touch_ticks = 0
            self._settled = 0.0
            d.phase = self.phase
        return d
