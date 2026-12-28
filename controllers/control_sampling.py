"""
The sampling planner as the balance controller
(`config.sim.controller = 'sampling'`).

One planner and one cost for everything: balancing, driving, ramps, steps
and stairs.  There is no step plan, no contact mode and no manoeuvre; the
predictive sampler (sampling_planner.py) rolls the full MuJoCo scene
forward and keeps the cheapest of its noisy plans, every `sample_replan`
seconds.  What is commanded only moves the goal of the cost (DriveCost):

  velocity command   the goal point moves at that speed;
  target position    the goal point goes there at `sample_cruise`;
  drive mode         the standing height asked for: on one wheel pair
                     (2WD) or resting on two (4WD).  4WD is asked of the
                     planner only where a level is long enough to rest
                     on (`sample_tread_long`): on shorter treads the
                     stance is 2WD whatever the mode;
  yaw rate           the yaw loop's setpoint (SideSync; the planner itself
                     is planar and commands both sides equally).

The goal is kept where the cost stays a bowl: no further than
`sample_lead` from the robot, and not past a riser or a drop taller than
`sample_edge_max`.

What this controller is given that a robot would not have: the
simulator's true state (`attach_sim`), and a planner scene built from the
configured terrain.  The planner's model is the nominal one, so a
simulated plant with another mass or friction is still a wrong-model
test.  It is not real time: the simulation waits for every plan.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from robot_state import DriveMode

from .base import BalanceControllerBase, StateReference
from .sampling_planner import (DriveCost, PlannerModel, PredictiveSampler,
                               SideSync)


class SamplingBalanceController(BalanceControllerBase):

    def __init__(self, config):
        m = config.mpc
        self.cfg = config
        self.pm = PlannerModel(config, m.sample_model_dt or None)
        # The sampler's noise follows numpy's global seed, like the sensor
        # noise: a seeded run repeats.
        self.sampler = PredictiveSampler(self.pm, config,
                                         seed=int(np.random.randint(2 ** 31)),
                                         feedback=m.sample_feedback)
        self.sync = SideSync(self.pm, config)
        self.cost = DriveCost(self.pm, config)
        self.replan = float(m.sample_replan)
        self.lead = float(m.sample_lead)
        self.cruise = float(m.sample_cruise)
        self.edge_stop = float(m.sample_edge_stop)
        self.edge_stop_2wd = float(m.sample_edge_stop_2wd)
        self.first_iters = int(m.sample_first_iters)
        self.noise_adapt = bool(m.sample_noise_adapt)
        self.noise_rest = float(m.sample_noise_rest)
        self.noise_stall = float(m.sample_noise_stall)
        self.stall_time = float(m.sample_stall_time)
        self.theta_cutoff = float(m.theta_cutoff)
        self.tread_long = float(m.sample_tread_long)
        # Wheel pairs are this far apart; a support at least half as wide
        # is a robot resting on two of them.
        self.wide = 0.5 * math.sqrt(3.0) * config.robot.triplet_radius
        # Edges the goal does not pass.
        e = self.pm.edges
        self.walls = e[np.abs(e[:, 1]) > m.sample_edge_max + 1e-9, 0]
        self._model = self._data = None
        self._state = np.zeros(self.pm.nstate)
        self.reset()

    # ------------------------------------------------------------------
    # Interface
    # ------------------------------------------------------------------

    def attach_sim(self, model, data) -> None:
        self._model, self._data = model, data

    def reset(self):
        self.sampler.reset()
        self.sync.reset()
        self.target_position = 0.0     # where the robot is asked to be
        self.goal = 0.0                # the cost's goal point, on the way there
        self.four_wd = True
        self.rest4 = True              # the stance asked of the planner
        self._started = False
        self._next_plan = -math.inf
        self._next_fb = -math.inf
        self._mark = (0.0, -math.inf)   # (position, time) of the last progress
        self._velocity_command = 0.0
        self.yaw_rate_setpoint = 0.0
        self.fallen = False
        self.target_pitch = 0.0
        self.target_lean = 0.0
        self.u = np.zeros(2)
        self._trip_L = self._trip_R = 0.0
        self._v_ref = 0.0
        self.max_plan_ms = 0.0

    def set_velocity_command(self, velocity):
        self._velocity_command = float(velocity)

    def set_target_position(self, position):
        self.target_position = float(position)

    def set_yaw_rate(self, yaw_rate):
        self.yaw_rate_setpoint = float(yaw_rate)

    def set_drive_mode(self, mode) -> None:
        self.four_wd = (mode == DriveMode.FOUR_WD)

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
        return {
            "u_drive":      float(self.u[0]),
            "u_triplet":    float(self.u[1]),
            "trip_cmd_L":   float(self._trip_L),
            "trip_cmd_R":   float(self._trip_R),
            "mode_4wd":     float(self.four_wd),
            "stance_4wd":   float(self.rest4),
            "target_pos":   float(self.target_position),
            "goal_pos":     float(self.goal),
            "velocity_cmd": float(self._velocity_command),
            "plan_cost":    float(self.sampler.best_cost),
            "noise_scale":  float(self.sampler.scale),
            "solve_ms":     float(self.sampler.last_ms),
            "solve_max_ms": float(self.max_plan_ms),
            "fallen":       float(self.fallen),
        }

    # ------------------------------------------------------------------
    # The goal
    # ------------------------------------------------------------------

    def _limits(self, d: float):
        """How far back and forward the goal may go from hub position d:
        up to `sample_edge_stop` short of the nearest edge too tall to
        take, on either side (`sample_edge_stop_2wd` on one wheel pair,
        which needs less room)."""
        stop = self.edge_stop if self.rest4 else self.edge_stop_2wd
        ahead = self.walls[self.walls >= d]
        behind = self.walls[self.walls < d]
        hi = ahead.min() - stop if ahead.size else math.inf
        lo = behind.max() + stop if behind.size else -math.inf
        return (lo, hi) if lo <= hi else (d, d)

    def _move_goal(self, com: float, d: float, T: float):
        """Advance the target by the velocity command and the goal towards
        the target; returns the goal's limits."""
        v = self._velocity_command
        if v != 0.0:
            # A robot that is held up does not wind the target up.
            self.target_position = float(np.clip(
                self.target_position + v * T, com - self.lead, com + self.lead))
        rate = max(abs(v), self.cruise)
        step = float(np.clip(self.target_position - self.goal,
                             -rate * T, rate * T))
        lo, hi = self._limits(d)
        goal = float(np.clip(self.goal + step, max(lo, com - self.lead),
                             min(hi, com + self.lead)))
        # The speed asked of the robot: the goal's own, unless it is held
        # at a limit or has arrived.
        arrived = abs(self.target_position - self.goal) < 1e-9 and v == 0.0
        held = not (lo < self.goal + step < hi)
        self._v_ref = 0.0 if (arrived or held) else math.copysign(rate, step) \
            if step != 0.0 else 0.0
        self.goal = goal
        return lo, hi

    def _noise_scale(self, com: float, t: float) -> float:
        """How wide to sample: narrow when the robot stands at its goal
        (nothing to find, and the noise only shakes it), wider the longer
        it has been held up on the way to a goal."""
        if abs(com - self._mark[0]) > 0.02 or self._mark[1] == -math.inf:
            self._mark = (com, t)
        away = abs(self.goal - com)
        if away < 0.03 and self._v_ref == 0.0:
            self._mark = (com, t)
            return self.noise_rest
        held = t - self._mark[1] - self.stall_time
        if away > 0.05 and held > 0.0:
            return min(self.noise_stall, 1.0 + held / self.stall_time)
        return 1.0

    # ------------------------------------------------------------------
    # One tick
    # ------------------------------------------------------------------

    def update(self, measured_pitch, measured_pitch_rate, position,
               forward_velocity, yaw_rate, sim_time, dt,
               ref: StateReference | None = None):
        if self._data is None:
            raise RuntimeError("the sampling controller plans from the "
                               "simulator's state: call attach_sim first")
        pm = self.pm
        s = self._state
        mujoco.mj_getState(self._model, self._data, s, pm.spec)
        f = pm.features(s)
        d = float(f['d'])
        if abs(float(f['theta'])) > self.theta_cutoff:
            self.fallen = True
        if self.fallen:
            self.u[:] = 0.0
            self._trip_L = self._trip_R = 0.0
            return 0.0, 0.0
        bal = pm.balance(f, self.cost.fall_time)
        com = float(bal['com'])
        if not self._started:
            # Start where and how the robot stands.
            self.target_position = self.goal = com
            above = float(f['z']) - float(pm.ground(d))
            self.four_wd = above < self.cost.stand - 0.5 * self.cost.drop_4wd
            self._started = True
        limits = self._move_goal(com, d, dt)
        if sim_time >= self._next_plan - 1e-9:
            # Rest on two wheel pairs only where there is room for it,
            # under the robot and at the goal.
            self.rest4 = self.four_wd and min(
                pm.room(d), pm.room(self.goal)) >= self.tread_long
            self.cost.set(self.goal, self._v_ref, self.rest4, limits)
            if self.sampler.servo is not None:
                self.sampler.servo.rest4 = self.rest4 and self.cost.rest4
            # The fixed candidates are moves that change stance: offered
            # while the robot is not in the stance asked for.
            on_two = float(bal['hi'] - bal['lo']) > self.wide
            self.sampler.offer = on_two != self.rest4
            if self.noise_adapt:
                self.sampler.scale = self._noise_scale(com, sim_time)
            first = self.sampler.plans == 0
            self.sampler.plan(sim_time, s, self.cost,
                              iterations=self.first_iters if first else 1)
            self.max_plan_ms = max(self.max_plan_ms, self.sampler.last_ms)
            self._next_plan = sim_time + self.replan
        servo = self.sampler.servo
        if servo is None:
            self.u = np.array(self.sampler.action(sim_time))
        elif sim_time >= self._next_fb - 1e-9:
            # The feedback of the plan, on the state as it is now; its
            # torques are held as they are inside a rollout.
            self.u = servo.torques(s, self.sampler.action(sim_time))
            self._next_fb = sim_time + servo.period
        yaw, leg = self.sync.corrections(s, dt, self.yaw_rate_setpoint)
        self._trip_L = 0.5 * self.u[1] + leg
        self._trip_R = 0.5 * self.u[1] - leg
        return 0.5 * self.u[0] - yaw, 0.5 * self.u[0] + yaw
