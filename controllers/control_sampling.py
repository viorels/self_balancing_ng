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
                     is planar and commands both sides equally, but for
                     the hub torque between the two sides that
                     `mpc.sample_split` gives it).

The goal is kept where the cost stays a bowl: no further than
`sample_lead` from the robot, and not past a riser or a drop taller than
`sample_edge_max`.

What this controller is given that a robot would not have: the
simulator's true state (`attach_sim`), and a planner scene built from the
configured terrain.  The planner's model is the nominal one, so a
simulated plant with another mass or friction is still a wrong-model
test.  It is not real time: the simulation waits for every plan.

GoalDrivenController holds what the network that imitates this controller
(control_policy.py) is given too: the state, the goal that follows the
commands, the stance asked, SideSync, and a record of every action for
training (`start_recording`).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from robot_state import DriveMode

from .base import BalanceControllerBase, StateReference
from .policy_obs import observe
from .sampling_planner import (SPLIT_STEP, DriveCost, NominalLaw, PlannerModel,
                               PredictiveSampler, Servo, SideSync, split_ramp,
                               torque_limits)


SPLIT_NEAR = 0.015  # m: a split move's label is 1 until the hub is this
                    # near the height asked

# What a record holds for every action (GoalDrivenController.recording).
RECORD = ('t', 'state', 'obs', 'goal', 'target', 'v_cmd', 'v_ref', 'four_wd',
          'rest4', 'lo', 'hi', 'a', 'u_label', 'u', 'plan_cost', 'plan_src',
          'by_teacher')


class GoalDrivenController(BalanceControllerBase):
    """
    A controller that reads the simulator's state and is told a goal point
    on the driving line.  A subclass decides the two inputs [u_d, u_t]:
    `_on_plan` is called every `sample_replan` seconds and `_act` at every
    tick; `_act` sets `self.u` and returns True when it has.

    With `mpc.sample_split` there is a third input, u_s, the hub torque
    added on the left and taken on the right, which replaces SideSync's
    left/right hub correction.  It is not the subclass's to choose: it
    holds the two clusters at the setpoint of `split_ramp` (Servo), and
    the subclass only decides when a split move starts (`start_split`).
    A record's label then has a third number: 1 where the sampler would
    start a split move, or has one on and the hub is not yet at the
    height asked (`SPLIT_NEAR`), else 0.  (Labelled 1 to the end of the
    move, its last rows look like the stance just reached, and a network
    trained on them started one move after another.)
    """

    def __init__(self, config):
        m = config.mpc
        self.cfg = config
        self.pm = PlannerModel(config, m.sample_model_dt or None)
        self.sync = SideSync(self.pm, config)
        self.u_max = torque_limits(config)
        # What a record's labels are fractions of.
        self.label_max = np.append(self.u_max, 1.0) if self.pm.split \
            else self.u_max
        self.servo = Servo(self.pm, config, self.u_max)
        self.split_time = float(m.sample_split_time)
        self.split_straight = float(m.sample_split_straight)
        self.split_settle = float(m.sample_split_settle)
        self.stand = config.robot.wheel_radius + config.robot.triplet_radius
        # Resting on two wheel pairs the hub is half a cluster radius lower.
        self.drop_4wd = 0.5 * config.robot.triplet_radius
        self.fall_time = float(m.sample_fall_time)
        self.replan = float(m.sample_replan)
        self.lead = float(m.sample_lead)
        self.cruise = float(m.sample_cruise)
        self.edge_anchor = bool(m.sample_edge_anchor)
        self.edge_stop = float(m.sample_edge_stop)
        self.edge_stop_2wd = float(m.sample_edge_stop_2wd)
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
        self.rec = None

    # ------------------------------------------------------------------
    # Interface
    # ------------------------------------------------------------------

    def attach_sim(self, model, data) -> None:
        self._model, self._data = model, data

    def reset(self):
        self.sync.reset()
        self.target_position = 0.0     # where the robot is asked to be
        self.goal = 0.0                # the cost's goal point, on the way there
        self.four_wd = True
        self.rest4 = True              # the stance asked of the planner
        self._started = False
        self._next_plan = -math.inf
        self._next_fb = -math.inf
        self._velocity_command = 0.0
        self.yaw_rate_setpoint = 0.0
        self.fallen = False
        self.target_pitch = 0.0
        self.target_lean = 0.0
        nu = self.pm.nu
        self.u = np.zeros(nu)          # the inputs applied
        self.u_label = np.full(nu, np.nan)  # what the sampler would apply
        self.a = np.full(nu, np.nan)   # and its setpoints
        self.by_teacher = True
        self._trip_L = self._trip_R = 0.0
        self._v_ref = 0.0
        self._goal_speed = 0.0         # how fast the goal is moving
        self._clear = True             # no edge within `lead` at the last tick
        self._split_rest = 0.0         # the split setpoint between moves
        self._split_t0 = None          # when the move that is on started
        self._split_free = -math.inf   # no new move before this time
        if self.rec is not None:
            self.rec = []

    # ------------------------------------------------------------------
    # The split move (`mpc.sample_split`)
    # ------------------------------------------------------------------

    def split_ref(self, t):
        """The setpoint of half the left/right hub difference at times t."""
        return split_ramp(t, self._split_rest, self._split_t0, self.split_time)

    def split_allowed(self, t: float, s) -> bool:
        """
        Whether a split move may start at time t in state s.  The rules
        are the controller's, the same whoever drives; inside them the
        sampler's cost, or the network, decides:

          - none is on, and the last one ended `sample_split_settle` ago;
          - the robot is not in the stance asked (the swing is on offer
            under the same condition);
          - open floor: no edge within `sample_lead` (near an edge the
            stance changes by climbing);
          - the robot is straight: the body upright and the clusters at
            a stance angle, both within `sample_split_straight`.  The
            move keeps whatever lean there is: started with the clusters
            turned 30 deg by the recovery from a push, it leaves the
            body leaning 30 deg.
        """
        if self._split_t0 is not None or t < self._split_free:
            return False
        pm = self.pm
        f = pm.features(s)
        bal = pm.balance(f, self.fall_time)
        on_two = float(bal['hi'] - bal['lo']) > self.wide
        e = pm.edges[:, 0]
        clear = not e.size or float(np.abs(e - float(f['d'])).min()) > self.lead
        turned = float(f['c'] + f['psi'])
        turned -= SPLIT_STEP * round(turned / SPLIT_STEP)
        straight = max(abs(float(f['theta'])), abs(turned)) < self.split_straight
        return on_two != self.rest4 and clear and straight

    def start_split(self, t: float, s) -> bool:
        """Start a split move at time t, if one may start."""
        if not self.split_allowed(t, s):
            return False
        self._split_t0 = float(t)
        return True

    def _drive_with(self, policy, sim_time: float, s) -> None:
        """Set `self.u` from a network (policy_obs.Policy): its two
        torques, and with the split its word on starting a move."""
        out = policy(self.observation(s))
        u = out[:2] * self.u_max
        if self.pm.split:
            if out[2] > 0.5:
                self.start_split(sim_time, s)
            u_s = self.servo.split_torque(self.pm.features(s),
                                          self.split_ref(sim_time), u[1])
            u = np.append(u, float(u_s))
        self.u = u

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
            "u_split":      float(self.u[2]) if self.pm.split else 0.0,
            "trip_cmd_L":   float(self._trip_L),
            "trip_cmd_R":   float(self._trip_R),
            "mode_4wd":     float(self.four_wd),
            "stance_4wd":   float(self.rest4),
            "target_pos":   float(self.target_position),
            "goal_pos":     float(self.goal),
            "velocity_cmd": float(self._velocity_command),
            "fallen":       float(self.fallen),
        }

    # ------------------------------------------------------------------
    # The record
    # ------------------------------------------------------------------

    def start_recording(self) -> None:
        """Keep every action from now on (see `recording`)."""
        self.rec = []

    def observation(self, state):
        """The network's inputs in this state (policy_obs.observe)."""
        return observe(self.pm, state, self.goal, self._v_ref, self.rest4,
                       self.stand, self.fall_time, self.lead)

    def _record(self, t: float, state, limits) -> None:
        plan = getattr(self, 'sampler', None)
        self.rec.append((
            t, state.copy(), self.observation(state), self.goal,
            self.target_position, self._velocity_command, self._v_ref,
            float(self.four_wd), float(self.rest4), limits[0], limits[1],
            np.array(self.a, float), np.array(self.u_label, float),
            np.array(self.u, float),
            float(plan.best_cost) if plan is not None else np.nan,
            float(getattr(plan, 'src', -1)), float(self.by_teacher)))

    def recording(self) -> dict:
        """The record as arrays, one row per action: the time, the full
        simulator state, the network's inputs, the goal and what was
        asked, the sampler's setpoints `a` and torques `u_label` (NaN
        without a sampler), the torques applied `u`, and whether the
        sampler drove (`by_teacher`)."""
        cols = list(zip(*self.rec)) if self.rec else [[] for _ in RECORD]
        return {name: np.array(col, float) for name, col in zip(RECORD, cols)}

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
        if self.edge_anchor:
            # Coming up to an edge, the goal starts again at the robot.
            e = self.pm.edges[:, 0]
            clear = not e.size or float(np.abs(e - d).min()) > self.lead
            if self._clear and not clear:
                self.target_position = self.goal = com
            self._clear = clear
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
        self._goal_speed = (goal - self.goal) / T if T > 0.0 else 0.0
        self.goal = goal
        return lo, hi

    # ------------------------------------------------------------------
    # One tick
    # ------------------------------------------------------------------

    def _on_plan(self, sim_time, state, bal, com, limits) -> None:
        """Called every `sample_replan` seconds, the stance set."""

    def _act(self, sim_time, state) -> bool:
        """Set `self.u`; return True when it was set anew."""
        raise NotImplementedError

    def update(self, measured_pitch, measured_pitch_rate, position,
               forward_velocity, yaw_rate, sim_time, dt,
               ref: StateReference | None = None):
        if self._data is None:
            raise RuntimeError("this controller reads the simulator's "
                               "state: call attach_sim first")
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
        bal = pm.balance(f, self.fall_time)
        com = float(bal['com'])
        if not self._started:
            # Start where and how the robot stands.
            self.target_position = self.goal = com
            above = float(f['z']) - float(pm.ground(d))
            self.four_wd = above < self.stand - 0.5 * self.drop_4wd
            self._split_rest = SPLIT_STEP * round(float(f['psi']) / SPLIT_STEP)
            self._started = True
        if self._split_t0 is not None and \
                sim_time >= self._split_t0 + self.split_time:
            self._split_rest += SPLIT_STEP      # the move is done
            self._split_free = self._split_t0 + self.split_time \
                + self.split_settle
            self._split_t0 = None
        limits = self._move_goal(com, d, dt)
        if sim_time >= self._next_plan - 1e-9:
            # Rest on two wheel pairs only where there is room for it,
            # under the robot and at the goal.
            self.rest4 = self.four_wd and min(
                pm.room(d), pm.room(self.goal)) >= self.tread_long
            self._on_plan(sim_time, s, bal, com, limits)
            self._next_plan = sim_time + self.replan
        if self._act(sim_time, s) and self.rec is not None:
            self._record(sim_time, s, limits)
        yaw, leg = self.sync.corrections(s, dt, self.yaw_rate_setpoint)
        if pm.split:
            # The hub torque between the sides is an input of its own,
            # within what one side's motor gives.
            room = self.cfg.mpc.triplet_torque_max - 0.5 * abs(float(self.u[1]))
            leg = float(np.clip(self.u[2], -room, room))
        self._trip_L = 0.5 * self.u[1] + leg
        self._trip_R = 0.5 * self.u[1] - leg
        return 0.5 * self.u[0] - yaw, 0.5 * self.u[0] + yaw


class SamplingBalanceController(GoalDrivenController):

    def __init__(self, config):
        super().__init__(config)
        m = config.mpc
        # The sampler's noise follows numpy's global seed, like the sensor
        # noise: a seeded run repeats.
        seed = int(np.random.randint(2 ** 31))
        if m.sample_split and m.sample_refine not in ('', 'none'):
            raise ValueError('mpc.sample_split is not built into '
                             f"mpc.sample_refine '{m.sample_refine}'")
        if m.sample_refine == 'ilqg':
            from .ilqg import RefinedSampler
            self.sampler = RefinedSampler(self.pm, config, seed=seed,
                                          feedback=m.sample_feedback)
        elif m.sample_refine in ('', 'none'):
            self.sampler = PredictiveSampler(self.pm, config, seed=seed,
                                             feedback=m.sample_feedback)
        else:
            raise ValueError(f"unknown mpc.sample_refine '{m.sample_refine}'")
        self.cost = DriveCost(self.pm, config)
        self.du_applied = bool(m.sample_du_applied)
        self.first_iters = int(m.sample_first_iters)
        self.iters = max(1, int(m.sample_iters))
        self.noise_adapt = bool(m.sample_noise_adapt)
        self.noise_rest = float(m.sample_noise_rest)
        self.noise_stall = float(m.sample_noise_stall)
        self.w_stance = float(m.sample_w_stance)
        self.stall_time = float(m.sample_stall_time)
        if m.sample_nominal not in ('off', 'only', 'on'):
            raise ValueError(f"unknown mpc.sample_nominal '{m.sample_nominal}'")
        if m.sample_nominal != 'off' and m.sample_refine not in ('', 'none'):
            raise ValueError('mpc.sample_nominal is not built into '
                             f"mpc.sample_refine '{m.sample_refine}'")
        self.nominal = m.sample_nominal
        self.law_every = max(1, int(m.sample_nominal_every))
        self.law_drop = float(m.sample_nominal_drop)
        self.law = None
        if self.nominal != 'off':
            if self.sampler.servo is None:
                raise ValueError('mpc.sample_nominal needs mpc.sample_feedback')
            self.law = NominalLaw(self.pm, config, self.u_max,
                                  self.sampler.servo.period)
            if self.nominal == 'on':
                self.sampler.law = self.law
        self.reset()

    def reset(self):
        super().reset()
        self.sampler.reset()
        self._mark = (0.0, -math.inf)   # (position, time) of the last progress
        self._law_skip = 0              # replans left without a search
        self.max_plan_ms = 0.0

    def get_telemetry(self) -> dict:
        tel = super().get_telemetry()
        tel.update({
            "plan_cost":    float(self.sampler.best_cost),
            "plan_src":     float(getattr(self.sampler, 'src', -1)),
            "noise_scale":  float(self.sampler.scale),
            "solve_ms":     float(self.sampler.last_ms),
            "solve_max_ms": float(self.max_plan_ms),
        })
        return tel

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

    def _on_plan(self, sim_time, s, bal, com, limits) -> None:
        if self.nominal == 'only':
            return
        self.cost.set(self.goal, self._v_ref, self.rest4, limits)
        if self.du_applied:
            self.cost.u_prev = np.array(self.u, float)
        if self.sampler.servo is not None:
            self.sampler.servo.rest4 = self.rest4 and self.cost.rest4
        # The fixed candidates are moves that change stance: offered
        # while the robot is not in the stance asked for.
        on_two = float(bal['hi'] - bal['lo']) > self.wide
        self.sampler.offer = on_two != self.rest4
        # A change of stance pending on open floor (no edge within
        # `sample_lead`), with `sample_w_stance`: the height a rollout ends
        # at counts more, and the swings on offer are one move, not started
        # again at every replan.  Without it the robot waits on two wheel
        # pairs until it happens to be moving, and asked down it can stay
        # balanced upright on one.  Near an edge nothing changes: there
        # the same candidates climb.
        d = float(self.pm.features(s)['d'])
        e = self.pm.edges[:, 0]
        clear = not e.size or float(np.abs(e - d).min()) > self.lead
        pending = self.w_stance > 0.0 and on_two != self.rest4 and clear
        self.cost.w_stance = self.w_stance if pending else 0.0
        self.sampler.anchored = pending
        if self.noise_adapt:
            self.sampler.scale = self._noise_scale(com, sim_time)
        more = {}
        if self.pm.split:
            # The split setpoint over the horizon as it stands, and with a
            # move started now, where one may start (`split_allowed`).
            times = sim_time + self.sampler.t_steps
            start = None
            if self.split_allowed(sim_time, s):
                start = split_ramp(times, self._split_rest, sim_time,
                                   self.split_time)
            more['split'] = (self.split_ref(times), start)
        if self.nominal == 'on':
            # The law as a candidate: from the inputs applied now, in the
            # stance the clusters stand in, towards the goal as it moves.
            self.law.goal, self.law.v = self.goal, self._goal_speed
            self.sampler.u_now = np.array(self.u[:2], float)
            self.sampler.law_four = self.law.stance(s)
            # It knows nothing of edges or of a change of stance: it is
            # on offer on open floor, in the stance asked, between moves.
            # Resting on two pairs it is also withheld further from a
            # drop (`sample_nominal_drop`).
            drop = False
            if self.law_drop > 0.0 and on_two and e.size:
                ed = self.pm.edges
                drop = bool(np.any(((ed[:, 0] - d) * ed[:, 1] < 0.0)
                                   & (np.abs(ed[:, 0] - d) < self.law_drop)))
            self.sampler.law_ok = (self._split_t0 is None and clear
                                   and on_two == self.rest4 and not drop)
            # While it drives and stays on offer there is little to
            # find: search only every `sample_nominal_every`-th time.
            if self.sampler.on_law and self.sampler.law_ok \
                    and self._law_skip > 0:
                self._law_skip -= 1
                return
            self._law_skip = self.law_every - 1
        first = self.sampler.plans == 0
        self.sampler.plan(sim_time, s, self.cost,
                          iterations=self.first_iters if first
                          else self.iters, **more)
        self.max_plan_ms = max(self.max_plan_ms, self.sampler.last_ms)

    def _act(self, sim_time, s) -> bool:
        servo = self.sampler.servo
        if servo is None:
            self.a = np.array(self.sampler.action(sim_time))
            self.u = self.u_label = self.a.copy()
            return True
        if self.nominal == 'only':
            if sim_time < self._next_fb - 1e-9:
                return False
            # The linear law alone, in the stance the clusters stand in.
            law = self.law
            law.goal, law.v = self.goal, self._goal_speed
            u = law.torques(s, self.u, law.stance(s))
            if self.pm.split:
                u_s = servo.split_torque(self.pm.features(s),
                                         self.split_ref(sim_time), u[1])
                u = np.append(u, float(u_s))
            self.u = u
            self.u_label = u.copy()
            self._next_fb = sim_time + servo.period
            return True
        if sim_time >= self._next_fb - 1e-9:
            # The feedback of the plan, on the state as it is now; its
            # torques are held as they are inside a rollout.
            a = np.array(self.sampler.action(sim_time))
            if self.pm.split:
                want = self.sampler.want_split and self._split_t0 is None
                if want and self._teacher_drives():
                    self.start_split(sim_time, s)
                f = self.pm.features(s)
                off = float(f['z'] - self.pm.ground(f['d'])) - self.stand \
                    + (self.drop_4wd if self.rest4 else 0.0)
                on = want or (self._split_t0 is not None
                              and abs(off) > SPLIT_NEAR)
                a = np.append(a, float(self.split_ref(sim_time)))
            self.a = a
            u_last = self.u
            self.u = servo.torques(s, self.a)
            if self.nominal == 'on' and self.sampler.on_law \
                    and self._split_t0 is None:
                # The law drives: its torques on the state as it is.
                law = self.law
                law.goal, law.v = self.goal, self._goal_speed
                u = law.torques(s, u_last, law.stance(s))
                self.u[:2] = u
                if self.pm.split:
                    self.u[2] = float(servo.split_torque(
                        self.pm.features(s), self.a[2], u[1]))
            self.u_label = self.u.copy()
            if self.pm.split:
                self.u_label[2] = float(on)
            self._next_fb = sim_time + servo.period
            return True
        return False

    def _teacher_drives(self) -> bool:
        return True
