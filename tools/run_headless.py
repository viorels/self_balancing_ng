#!/usr/bin/env python3
"""
Headless scenario runner for the tribot simulation (no viewer, no pacing).

Builds the same scene as tribot_sim.py and drives TribotBalanceBot through
scripted events (velocity commands, mode toggles, pushes), then prints a
summary: whether the robot stayed up, peak pitch, position error, torque
saturation, and MPC solve times.

Usage:
    .venv/bin/python tools/run_headless.py [scenario ...] [--controller mpc|lqr|sampling]
                                           [--duration S] [--noise 0|1] [--seed N]
Flat scenarios:    balance4, balance2, drive4, drive2, transition, push4,
                   push2, flip
                   shift          (not in `flat`) the stance changed while
                                  driving at --speed, each way, then just
                                  after a push at rest, each way; 11 s
Terrain scenarios: stairs         configured box stairs, hold the top
                   stairs_updown  up, 0.6 m top, and down the other side
                   stairs_down    spawned on the top, drive down
                   curb           one step (--height) onto a long plateau
                   ramp4, ramp2   ramp (--slope deg) up, hold 2 s mid-slope
                                  (hold_err: position error when it ends),
                                  plateau, down
                   rampstairs     ramp up to a plateau, then the stairs
                   course         20 deg ramp, 10 cm curb with a drop behind
                                  it, four 12 cm steps up and down, in one
                                  line (terrain.course_* in config.py)
                   random         a seeded mix of risers, drops, ramps and
                                  short staircases (--terrain-seed N; in a
                                  sweep the run's seed; --height: tallest
                                  riser, --slope: steepest ramp)
                   (--mode 4wd|2wd start mode, --speed, --height, --slope)
Groups:            all (flat + stairs), flat, terrain
To record data:    mixed          the random terrain, driven for 40 s with
                                  speeds, stops, pushes and mode changes
                                  drawn from the seed; it only must not fall
                   roam           the same on flat ground
                   surge          flat ground, 20 s: the command jumps every
                                  1 to 2.5 s between rest, --speed forward,
                                  half of it backward and speeds in between
                                  (hard acceleration and braking); it only
                                  must not fall.  `turn` in the reports is
                                  the furthest a cluster turned from where
                                  it started (120 deg: it flipped once)

A terrain scenario succeeds when the robot has not fallen, stands where the
scenario ends (on the top in a stance, not astride its riser; or back on
the floor behind the obstacle) and has not run away (RAN: further along
than the commanded speed allows).
A flat scenario succeeds when the robot has not fallen, has not run away
(RAN: more than 1 m further from its start than it was commanded to
drive) and ends in the drive mode it was left in, by the hub's height
(MISS otherwise; the flip scenario is exempt).  The transition scenario
must also stand in 2WD just before it is sent back to 4WD, and shift in
the stance asked 1.8 s or more after each of its changes.
Exit code 1 if any run fell, ran away or missed its goal.

Sweep:
    .venv/bin/python tools/run_headless.py stairs --sweep [--seeds 0-19]
        [--speeds 0.2,0.4,1.0] [--modes 2wd,4wd] [--jobs N]
runs every combination in parallel and prints success rates.

--record DIR writes the actions of every run there, one .npz each (the
sampling, policy and dagger controllers): the training data of
tools/train_policy.py.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

if '--sweep' in sys.argv:
    # One thread per worker process: the sweep already uses every core,
    # and threaded BLAS in each worker only makes them fight.
    for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(_var, '1')

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config                          # noqa: E402
from robot import TribotBalanceBot, _euler_to_mj_quat   # noqa: E402
from robot_state import DriveMode                       # noqa: E402
from terrain import (apply_preset, post_load_terrain,   # noqa: E402
                     profile_height, terrain_profile)
from tribot_sim import _build_scene_xml                 # noqa: E402


class Quiet:
    def __enter__(self):
        self._out = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, *exc):
        sys.stdout.close()
        sys.stdout = self._out


FLAT = ['balance4', 'balance2', 'drive4', 'drive2', 'transition',
        'push4', 'push2', 'flip']
TERRAIN = ['stairs', 'stairs_updown', 'stairs_down', 'curb',
           'ramp4', 'ramp2', 'rampstairs', 'course', 'random']
# Flat, and not part of `flat`: changes of stance asked in motion.
SHIFT = 'shift'
# Not a test: a random terrain driven with commands, pushes and mode
# changes drawn from the seed, to record training data on (--record).
MIXED = 'mixed'
ROAM = 'roam'       # the same commands on flat ground
SURGE = 'surge'     # flat ground, hard acceleration and braking
# Scenarios whose start mode follows --mode.
MODE_ARG = ('stairs', 'stairs_updown', 'stairs_down', 'curb', 'rampstairs',
            'course', 'random', MIXED, ROAM, SURGE)
# Controllers that read the simulator's state and are told a goal
# (controllers/control_sampling.py: GoalDrivenController).
GOAL_DRIVEN = ('sampling', 'policy', 'dagger')


ground_at = profile_height


def setup_terrain(cfg, scenario, height=None, slope=None):
    """
    Configure the terrain for a scenario.  Returns (spawn_d, goal, hold_d):
    spawn_d   forward distance of the spawn point from the world origin;
    goal      None | ('top', None) | ('floor', d_min): where the robot must
              stand at the end;
    hold_d    forward distance at which to stop for 2 s (ramps), or None.
    """
    t = cfg.terrain
    preset = ('flat' if scenario in FLAT + [SHIFT, ROAM, SURGE] else
              'ramp' if scenario in ('ramp4', 'ramp2') else
              'random' if scenario == MIXED else scenario)
    try:
        spawn_d = apply_preset(cfg, preset, height, slope)
    except ValueError:
        raise SystemExit(f"unknown scenario '{scenario}'")
    goal, hold_d = None, None
    stairs_len = t.stair_num_steps * t.stair_step_depth
    if scenario in ('stairs', 'rampstairs'):
        goal = ('top', None)
    elif scenario == 'curb':
        goal = ('over', t.stair_start_x + 0.3)     # got on it and drove on
    elif scenario == 'stairs_updown':
        end = t.stair_start_x + 2.0 * stairs_len + t.stair_top_length
        goal = ('floor', end + 0.15)
    elif scenario == 'stairs_down':
        top_end = t.stair_start_x + stairs_len + t.stair_top_length
        goal = ('floor', top_end + stairs_len + 0.15 - t.stair_step_depth)
    elif scenario in ('ramp4', 'ramp2'):
        run_d = t.ramp_length * math.cos(math.radians(t.ramp_angle_deg))
        hold_d = t.ramp_start_x + 0.5 * run_d
        goal = ('floor', t.ramp_start_x + 2.0 * run_d
                + t.ramp_plateau_length + 0.15)
    elif scenario in ('course', 'random'):
        # Past the last vertex of the profile proper (the one before the
        # 10 m extension).
        goal = ('floor', terrain_profile(cfg)[-2][0] + 0.15)
    return spawn_d, goal, hold_d


def default_duration(scenario, speed, cfg, base):
    """Run long enough to reach the scenario's goal at the commanded speed."""
    v = max(speed, 0.1)
    n = cfg.terrain.stair_num_steps
    # A planned step is statically balanced: allow about 10 s for each.
    if scenario == 'stairs':
        return max(base, 12.0 + 10.0 * n)
    if scenario == 'curb':
        return max(base, 20.0)
    if scenario == 'stairs_down':
        return max(base, 14.0 + 10.0 * n)
    if scenario == 'stairs_updown':
        return max(base, 16.0 + 20.0 * n + 4.0 / v)
    if scenario == 'rampstairs':
        t = cfg.terrain
        return max(base, 14.0 + 10.0 * n + 1.5 * (
            t.ramp_start_x + t.ramp_length + t.ramp_plateau_length) / v)
    if scenario == 'course':
        # Curb up and down, n steps up and n down, and the way between.
        length = terrain_profile(cfg)[-2][0]
        n = cfg.terrain.course_stair_steps
        return max(base, 14.0 + 10.0 * (2 + 2 * n) + 2.0 * length / v)
    if scenario == 'random':
        prof = terrain_profile(cfg)
        edges = sum(1 for (a0, _), (a1, _) in zip(prof[:-1], prof[1:])
                    if a1 - a0 < 1e-9)
        return max(base, 14.0 + 10.0 * edges + 2.0 * prof[-2][0] / v)
    if scenario in ('ramp4', 'ramp2'):
        t = cfg.terrain
        dist = t.ramp_start_x + 2.0 * t.ramp_length + t.ramp_plateau_length + 0.6
        return max(base, 5.0 + 1.3 * dist / v)
    if scenario in (MIXED, ROAM):
        return max(base, 40.0)
    if scenario == SURGE:
        return max(base, 20.0)
    if scenario == SHIFT:
        return max(base, 11.0)
    return base


def make_robot(cfg, triplet=0.0, pitch=None, spawn_d=0.0, spawn_z=0.0,
               friction=None, mass_scale=1.0):
    """
    Build the scene and the robot.  `friction` and `mass_scale` change the
    SIMULATED plant only (wheel/ground friction coefficient, body mass and
    inertia); the controller keeps its configured values, so they test
    robustness to a wrong model.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    xml = _build_scene_xml(os.path.join(root, cfg.sim.mjcf_path), cfg)
    model = mujoco.MjModel.from_xml_string(xml)
    if friction is not None:
        for g in range(model.ngeom):
            body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                     model.geom_bodyid[g]) or ''
            if model.geom_group[g] == 3 or \
                    ('wheel' in body and model.geom_contype[g]):
                model.geom_friction[g, 0] = friction
    if mass_scale != 1.0:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'c_body')
        model.body_mass[bid] *= mass_scale
        model.body_inertia[bid] *= mass_scale
    data = mujoco.MjData(model)
    cfg.sim.initial_triplet_angle = triplet
    if abs(triplet) > 1e-6:
        cfg.sim.initial_height = 0.178
    data.qpos[0] = -spawn_d                 # forward is world -X
    data.qpos[2] = cfg.sim.initial_height + spawn_z
    data.qpos[3:7] = _euler_to_mj_quat(
        0, cfg.sim.initial_pitch if pitch is None else pitch, 0)
    mujoco.mj_forward(model, data)
    post_load_terrain(model, cfg)
    with Quiet():
        robot = TribotBalanceBot(model, data, cfg)
    return model, data, robot


def push(robot, impulse_ns, duration=0.05):
    """Schedule a forward push (N·s) on the body CoG as an xfrc force."""
    force = impulse_ns / duration
    return {'t_end': None, 'force': force, 'duration': duration}


def mixed_events(rng, duration, speed, set_v, do_push, toggle):
    """Events of the `mixed` scenario: from 1 s on the robot drives
    forward, and every 2 to 5 s something changes: another speed (0.5 to
    1.5 times `speed`), a stop of 1 to 2.5 s, 1 s in reverse, a push
    either way (0.3 to 1.2 N s), or the other drive mode."""
    def forward():
        return float(np.clip(speed * rng.uniform(0.5, 1.5), 0.15, 0.6))

    v = forward()
    events = [(1.0, lambda t, v=v: set_v(v))]
    t = 1.0
    while True:
        t += float(rng.uniform(2.0, 5.0))
        if t >= duration - 1.0:
            return events
        kind = rng.choice(['speed', 'stop', 'reverse', 'push', 'toggle'],
                          p=[0.35, 0.2, 0.1, 0.2, 0.15])
        if kind == 'speed':
            v = forward()
            events.append((t, lambda t, v=v: set_v(v)))
        elif kind in ('stop', 'reverse'):
            hold = 1.0 if kind == 'reverse' else float(rng.uniform(1.0, 2.5))
            events.append((t, lambda t, w=(-0.2 if kind == 'reverse' else 0.0):
                           set_v(w)))
            t += hold
            events.append((t, lambda t, v=v: set_v(v)))
        elif kind == 'push':
            events.append((t, do_push(float(rng.choice([-1.0, 1.0])
                                            * rng.uniform(0.3, 1.2)))))
        else:
            events.append((t, lambda t: toggle()))


def surge_events(rng, duration, speed, set_v):
    """Events of the `surge` scenario: from 1 s on the command jumps every
    1 to 2.5 s: to rest, to `speed`, to half of it backward, or to a
    forward speed in between."""
    events, t = [], 1.0
    while t < duration - 1.0:
        v = float(rng.choice([0.0, speed, -0.5 * speed,
                              speed * rng.uniform(0.3, 1.0)],
                             p=[0.3, 0.35, 0.15, 0.2]))
        events.append((t, lambda t, v=v: set_v(v)))
        t += float(rng.uniform(1.0, 2.5))
    return events


def save_record(path, ctrl, cfg, meta):
    """Write a controller's record (GoalDrivenController.recording) as one
    .npz: its arrays, the terrain profile, and `meta` (JSON) with what is
    needed to build the run again."""
    import dataclasses
    import json
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        commit = subprocess.run(['git', '-C', root, 'rev-parse', '--short',
                                 'HEAD'], capture_output=True, text=True,
                                timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = ''
    meta = dict(meta, commit=commit, controller=cfg.sim.controller,
                nominal=cfg.mpc.sample_nominal,
                anchor=bool(cfg.mpc.sample_edge_anchor),
                terrain=dataclasses.asdict(cfg.terrain),
                u_max=[float(v) for v in ctrl.label_max])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, meta=json.dumps(meta),
                        profile=np.array(terrain_profile(cfg), float),
                        **ctrl.recording())


def run(cfg, scenario, duration, verbose=False, push_ns=3.0, speed=0.4,
        mode='2wd', log_dt=0.1, height=None, slope=None, friction=None,
        mass_scale=1.0, record=None, meta=None):
    events = []          # (time, callable)
    # Drawn before the controller exists, so that every controller is
    # given the same commands for a seed.
    surge_seed = int(np.random.randint(2 ** 31)) if scenario == SURGE else 0
    triplet0 = 0.0
    if scenario in ('balance2', 'drive2', 'push2', 'flip', 'ramp2') or \
            (scenario in MODE_ARG and mode == '2wd'):
        triplet0 = math.pi / 3
    # Every scenario sets its own terrain (flat-ground scenarios must not
    # depend on the configured one).
    spawn_d, goal, hold_d = setup_terrain(cfg, scenario, height, slope)
    profile = terrain_profile(cfg)
    spawn_z = ground_at(profile, spawn_d)
    model, data, robot = make_robot(cfg, triplet=triplet0,
                                    spawn_d=spawn_d, spawn_z=spawn_z,
                                    friction=friction, mass_scale=mass_scale)
    ctrl = robot.controller
    if record:
        if not hasattr(ctrl, 'start_recording'):
            raise SystemExit(f"--record: the '{cfg.sim.controller}' "
                             "controller keeps no record")
        ctrl.start_recording()
    if triplet0 != 0.0:
        robot.drive_mode = DriveMode.TWO_WD
        robot.triplet_base_angle = triplet0
        robot.triplet_ctrl_L.drive_mode = robot.drive_mode
        robot.triplet_ctrl_R.drive_mode = robot.drive_mode

    push_force = 0.0
    push_until = -1.0
    v_cmd_now = 0.0      # the velocity command in force
    cmd_travel = 0.0     # distance the robot has been commanded to drive
    trip0, turn = None, 0.0   # cluster angles at the start; furthest turn

    def set_v(v):
        nonlocal v_cmd_now
        v_cmd_now = v
        ctrl.set_velocity_command(v)

    def do_push(impulse, dur=0.05):
        def f(t):
            nonlocal push_force, push_until
            push_force = impulse / dur
            push_until = t + dur
        return f

    if scenario in ('drive4', 'drive2'):
        events += [(1.0, lambda t: set_v(0.5)),
                   (3.0, lambda t: set_v(0.0)),
                   (4.0, lambda t: ctrl.set_yaw_rate(1.0)),
                   (5.0, lambda t: ctrl.set_yaw_rate(0.0))]
    elif scenario == 'transition':
        events += [(1.0, lambda t: robot.toggle_drive_mode()),
                   (3.5, lambda t: set_v(0.3)),
                   (5.0, lambda t: set_v(0.0)),
                   (6.0, lambda t: robot.toggle_drive_mode())]
    elif scenario == SHIFT:
        # The stance changed while driving, each way, and while the body
        # still leans from a push, each way.
        events += [(1.0, lambda t: set_v(speed)),
                   (2.0, lambda t: robot.toggle_drive_mode()),
                   (4.0, lambda t: robot.toggle_drive_mode()),
                   (5.5, lambda t: set_v(0.0)),
                   (6.5, do_push(1.0)),
                   (6.65, lambda t: robot.toggle_drive_mode()),
                   (8.5, do_push(-1.0)),
                   (8.65, lambda t: robot.toggle_drive_mode())]
    elif scenario == 'push4':
        events += [(1.0, do_push(1.5)), (3.0, do_push(-1.5)), (5.0, do_push(2.5))]
    elif scenario == 'push2':
        events += [(1.0, do_push(0.8)), (3.0, do_push(-0.8)), (5.0, do_push(1.5))]
    elif scenario == 'flip':
        events += [(1.5, do_push(push_ns, 0.05))]
    elif scenario in TERRAIN:
        events += [(1.0, lambda t: set_v(speed))]
    elif scenario in (MIXED, ROAM):
        events += mixed_events(
            np.random.default_rng(int(np.random.randint(2 ** 31))),
            duration, speed, set_v, do_push, robot.toggle_drive_mode)
    elif scenario == SURGE:
        events += surge_events(np.random.default_rng(surge_seed),
                               duration, speed, set_v)

    stand = cfg.robot.wheel_radius + cfg.robot.triplet_radius

    def stance_now():
        """The stance, from the hub's height over the ground: on one wheel
        pair (2WD), resting on two (4WD), or neither."""
        above = float(data.qpos[2]) - ground_at(profile, -float(data.qpos[0]))
        return ('2WD' if abs(above - stand) < 0.02 else
                '4WD' if abs(above - stand + 0.5 * cfg.robot.triplet_radius) < 0.02
                else '?')

    # The transition scenario must also stand in 2WD before it is sent
    # back to 4WD: a robot that never left 4WD ends in the mode asked for
    # too.
    mid_stance = None
    if scenario == 'transition':
        events.insert(3, (5.9, lambda t: mid.append(stance_now())))
    if scenario == SHIFT:
        # In the stance asked 1.8 to 1.9 s after each change (2WD, 4WD,
        # 2WD).
        events += [(tq, lambda t: mid.append(stance_now()))
                   for tq in (3.9, 5.9, 8.45)]
        events.sort(key=lambda e: e[0])
    mid = []

    dt = cfg.sim.timestep
    n_steps = int(duration / dt)
    body = robot.body_id
    fwd_world = np.array([-1.0, 0.0, 0.0])

    peak_pitch = 0.0
    pitch_sq = 0.0
    sat_ticks = 0
    ticks = 0
    fell = False
    log = []
    min_x = 0.0
    max_z = 0.0
    pos_err_after = []
    t_wall0 = time.perf_counter()
    yaw_rates = []
    z_hub0 = float(data.qpos[2])
    hold_t0 = None           # ramp scenarios: stop mid-slope for 2 s
    hold_err = 0.0           # |target - position| when the hold ends
    n_man = n_flip = 0       # step manoeuvres / emergency flips started
    z_top = max(z for _, z in profile)
    been_over = False        # 'over' goal: stood on the top, d_min along
    t_past = None            # since when the robot has been where the run ends
    early_end = cfg.sim.controller in GOAL_DRIVEN
    d_last = profile[-2][0] if len(profile) > 1 else math.inf
    d_hold = 0.0             # 'top' goal: where it came to stand
    d_far, t_far = -math.inf, 0.0   # furthest it has been, and since when
    t_step0 = None           # start of the planned step in progress
    step_times = []          # durations of the planned steps completed
    prev_phase = (0, 0)
    for i in range(n_steps):
        t = i * dt
        while events and events[0][0] <= t:
            events.pop(0)[1](t)
        if hold_d is not None:
            if hold_t0 is None and -float(data.qpos[0]) >= hold_d:
                hold_t0 = t
                set_v(0.0)
            elif hold_t0 is not None and t - hold_t0 >= 2.0:
                hold_err = abs(ctrl.target_position - robot.state.position)
                set_v(speed)
                hold_d = None
        data.xfrc_applied[body, :] = 0.0
        if t < push_until:
            data.xfrc_applied[body, :3] = fwd_world * push_force
        robot.update(t, dt)
        mujoco.mj_step(model, data)
        ticks += 1

        s = robot.state
        if trip0 is None:
            trip0 = (s.triplet_angle_L, s.triplet_angle_R)
        turn = max(turn, abs(s.triplet_angle_L - trip0[0]),
                   abs(s.triplet_angle_R - trip0[1]))
        if goal is not None and goal[0] == 'over' and not been_over:
            d_now = -float(data.qpos[0])
            been_over = d_now >= goal[1] and \
                ground_at(profile, d_now) >= z_top - 0.01
        peak_pitch = max(peak_pitch, abs(s.true_pitch))
        pitch_sq += s.true_pitch ** 2
        cmd_travel += abs(v_cmd_now) * dt
        min_x = min(min_x, float(data.qpos[0]))
        max_z = max(max_z, float(data.qpos[2]))
        if max(abs(v) for v in robot.actual_torques) > 0.98 * cfg.motor.max_torque:
            sat_ticks += 1
        if t > 1.5:
            pos_err_after.append(ctrl.target_position - s.position)
        if scenario.startswith('drive') and 4.2 < t < 5.0:
            yaw_rates.append(s.yaw_rate)
        # Fallen: past 80 deg, or past the controller's own tilt cut-off
        # (it then stops driving for good, wherever the body comes to rest).
        if robot.check_fallen() or getattr(ctrl, 'fallen', False):
            fell = True
            break
        # The course is long: end 2 s after the robot is past it.  So are
        # the sampling controller's runs (it is several times slower than
        # real time): they end once the robot has been for 3 s where the
        # scenario ends, past everything on the floor or staying on the top,
        # or once it has made no progress for 15 s.
        if scenario == 'course' or (early_end and goal is not None):
            d_now = -float(data.qpos[0])
            z_now = ground_at(profile, d_now)
            if goal[0] == 'top':
                # Staying put, within 5 cm (the sampler never quite rests).
                if t_past is None:
                    d_hold = d_now
                there = z_now >= z_top - 0.01 and abs(d_now - d_hold) < 0.05
            else:
                d_end = goal[1] if goal[0] == 'floor' else profile[-2][0] + 0.15
                there = d_now >= d_end and z_now <= 0.01
            t_past = (t if t_past is None else t_past) if there else None
            if t_past is not None and \
                    t - t_past >= (2.0 if scenario == 'course' else 3.0):
                break
            # Held up: no 5 cm of progress in 15 s.  It will not get there.
            if d_now > d_far + 0.05:
                d_far, t_far = d_now, t
            if early_end and t - t_far > 15.0:
                break
        # The mixed scenario ends once the robot is past the terrain.
        if scenario == MIXED and -float(data.qpos[0]) > d_last + 0.5:
            break
        tel = ctrl.get_telemetry()
        phase = (int(tel.get('flip_phase', 0)), int(tel.get('exec_phase', 0)))
        # A manoeuvre starts when a planned step (ExecPhase.SWEEP) begins;
        # a flip when FlipPhase.FLIPPING.
        n_man += (phase[1] == 2 and prev_phase[1] != 2)
        n_flip += (phase[0] == 2 and prev_phase[0] != 2)
        # Duration of each planned step: SWEEP start to the end of RISE.
        if phase[1] == 2 and prev_phase[1] != 2:
            t_step0 = t
        if prev_phase[1] == 4 and phase[1] != 4 and t_step0 is not None:
            step_times.append(t - t_step0)
            t_step0 = None
        prev_phase = phase
        if verbose and i % max(1, int(round(log_dt / dt))) == 0:
            log.append((t, math.degrees(s.true_pitch), s.position,
                        tel.get('u_drive', 0.0), tel.get('u_triplet', 0.0),
                        tel.get('mode_4wd', -1),
                        tel.get('exec_phase', 0),
                        math.degrees(s.triplet_angle_L),
                        math.degrees(s.triplet_angle_R),
                        float(data.qpos[0]), float(data.qpos[2]),
                        s.forward_velocity, tel.get('planner_2wd', -1),
                        math.degrees(tel.get('z_lam', 0.0)),
                        math.degrees(tel.get('ref_lam', 0.0)),
                        tel.get('solve_ok', -1)))
    wall = time.perf_counter() - t_wall0
    tel = ctrl.get_telemetry()
    d_final = -float(data.qpos[0])
    z_ground = ground_at(profile, d_final)
    reached = True
    if goal is not None and goal[0] == 'top':
        reached = z_ground >= z_top - 0.01
    elif goal is not None and goal[0] == 'over':
        reached = been_over
    elif goal is not None and goal[0] == 'floor':
        reached = d_final >= goal[1] and z_ground <= 0.01
    # Out of control: further along than the commanded speed allows (a
    # robot that tumbles over an obstacle and races off has not passed).
    # On the flat: more than 1 m further from the start than it was told
    # to drive (pushes and a flip move it a few tenths of a metre).
    if scenario in TERRAIN:
        runaway = d_final - spawn_d > speed * max(0.0, ticks * dt - 1.0) + 0.5
    else:
        runaway = abs(d_final - spawn_d) > cmd_travel + 1.0
    # Which stance it ends in.
    stance = stance_now()
    # Holding the top means standing on it, not parked astride its riser.
    if goal is not None and goal[0] == 'top':
        reached = reached and stance != '?'
    # On the flat the robot must also end in the mode it was left in (not
    # after the flip scenario, which is there to change wheels).
    if scenario in FLAT + [SHIFT] and scenario != 'flip' and not fell:
        asked = '4WD' if robot.drive_mode == DriveMode.FOUR_WD else '2WD'
        reached = stance == asked
        if scenario == 'transition':
            mid_stance = mid[0] if mid else '?'
            reached = reached and mid_stance == '2WD'
        if scenario == SHIFT:
            mid_stance = '/'.join(mid)
            reached = reached and mid == ['2WD', '4WD', '2WD']
    result = {
        'scenario': scenario,
        'fell': fell,
        'reached': bool(reached),
        'runaway': bool(runaway),
        'stance': stance,
        'mid_stance': mid_stance,
        'success': bool(reached and not fell and not runaway),
        'd_final': d_final,
        'z_ground': z_ground,
        'z_gain': float(data.qpos[2]) - z_hub0,
        'n_man': int(n_man),
        'n_flip': int(n_flip),
        'step_s': float(np.mean(step_times)) if step_times else 0.0,
        'hold_err': float(hold_err),
        't_end': ticks * dt,
        'peak_pitch_deg': math.degrees(peak_pitch),
        'pitch_rms_deg': math.degrees(math.sqrt(pitch_sq / max(ticks, 1))),
        'sat_frac': sat_ticks / max(ticks, 1),
        'pos_err_rms': float(np.sqrt(np.mean(np.square(pos_err_after)))) if pos_err_after else 0.0,
        'final_pos_err': float(pos_err_after[-1]) if pos_err_after else 0.0,
        'solve_max_ms': tel.get('solve_max_ms', 0.0),
        'solve_fail': tel.get('solve_fail_cnt', 0.0),
        'yaw_rate_mean': float(np.mean(yaw_rates)) if yaw_rates else 0.0,
        'realtime_x': (ticks * dt) / wall,
        'flip_phase_end': tel.get('flip_phase', -1),
        'trip_L_deg': math.degrees(robot.state.triplet_angle_L),
        'trip_R_deg': math.degrees(robot.state.triplet_angle_R),
        'turn_deg': math.degrees(turn),
        'min_x': min_x,
        'max_z': max_z,
    }
    if record:
        save_record(record, ctrl, cfg, dict(
            meta or {}, scenario=scenario, mode=mode, speed=speed,
            fell=bool(fell), t_end=ticks * dt))
    if verbose:
        print(f"    {'t':>5s} {'pitch':>7s} {'pos':>7s} {'u_d':>6s} {'u_t':>6s} "
              f"{'4wd':>4s} {'step':>4s} {'phiL':>7s} {'phiR':>7s} "
              f"{'x':>7s} {'z':>6s} {'v':>6s} {'p2':>3s} {'lam':>6s} {'lamr':>6s} "
              f"{'ok':>2s}")
        for row in log:
            print(f"    {row[0]:5.2f} {row[1]:7.2f} {row[2]:7.3f} {row[3]:6.2f} "
                  f"{row[4]:6.2f} {row[5]:4.0f} {row[6]:4.0f} {row[7]:7.1f} {row[8]:7.1f} "
                  f"{row[9]:7.3f} {row[10]:6.3f} {row[11]:6.2f} {row[12]:3.0f} "
                  f"{row[13]:6.1f} {row[14]:6.1f} {row[15]:2.0f}")
    return result


def build_config(spec):
    cfg = load_config()
    cfg.sim.controller = spec['controller']
    # The random terrain of a run: --terrain-seed, else the run's seed.
    tseed = spec.get('terrain_seed')
    cfg.terrain.random_seed = int(tseed if tseed is not None
                                  else spec.get('seed') or 0)
    cfg.imu.add_sensor_noise = bool(spec['noise'])
    cfg.mpc.flip_enabled = bool(spec['flip'])
    for item in spec['sets']:
        path, val = item.split('=', 1)
        obj = cfg
        *parents, leaf = path.split('.')
        for part in parents:
            obj = getattr(obj, part)
        cur = getattr(obj, leaf)
        if isinstance(cur, bool):
            new = val.lower() in ('1', 'true', 'yes')
        elif isinstance(cur, list):
            new = [float(v) for v in val.split(',') if v]
        elif isinstance(cur, str):
            new = val
        else:
            new = type(cur)(val)
        setattr(obj, leaf, new)
    return cfg


def run_spec(spec):
    """One run from a plain dict (picklable: used by the sweep's workers)."""
    if spec['seed'] is not None:
        np.random.seed(spec['seed'])
    cfg = build_config(spec)
    name = spec['scenario']
    setup_terrain(cfg, name, spec['height'], spec['slope'])   # for the duration
    duration = default_duration(name, spec['speed'], cfg, spec['duration'])
    cfg = build_config(spec)
    plant = dict(friction=spec.get('friction'),
                 mass_scale=spec.get('mass_scale', 1.0))
    if spec.get('record'):
        # One file per run, named by what tells the runs of a sweep apart.
        plant.update(
            record=os.path.join(
                spec['record'], f"{name}_{spec['mode']}_v{spec['speed']:g}"
                f"_s{spec['seed']}.npz"),
            meta=dict(seed=spec['seed'], sets=list(spec['sets']),
                      terrain_seed=spec.get('terrain_seed')))
    if spec.get('quiet'):
        with Quiet():
            res = run(cfg, name, duration, push_ns=spec['push'],
                      speed=spec['speed'], mode=spec['mode'],
                      height=spec['height'], slope=spec['slope'], **plant)
    else:
        res = run(cfg, name, duration, verbose=spec['verbose'],
                  push_ns=spec['push'], speed=spec['speed'], mode=spec['mode'],
                  log_dt=spec['log_dt'], height=spec['height'],
                  slope=spec['slope'], **plant)
    res.update(seed=spec['seed'], speed=spec['speed'], mode=spec['mode'])
    return res


def _parse_seeds(text):
    out = []
    for part in text.split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def sweep(names, base, seeds, speeds, modes, jobs):
    """Run scenarios x modes x speeds x seeds in parallel; print rates."""
    import multiprocessing as mp
    specs = []
    for name in names:
        for mode in (modes if name in MODE_ARG else ['-']):
            for speed in speeds:
                for seed in seeds:
                    specs.append(dict(base, scenario=name, mode=mode,
                                      speed=speed, seed=seed, quiet=True,
                                      verbose=False))
    t0 = time.perf_counter()
    results = []
    with mp.Pool(processes=jobs) as pool:
        # One line per run as it ends, on stderr: a long sweep can be
        # followed, and the table on stdout stays as it was.
        for r in pool.imap_unordered(run_spec, specs, chunksize=1):
            results.append(r)
            tag = 'FELL' if r['fell'] else ('OK' if r['success'] else
                                           'RAN' if r['runaway'] else 'MISS')
            print(f"  [{len(results):3d}/{len(specs)}] {tag:4s} "
                  f"{r['scenario']:13s} {r['mode']:3s} v={r['speed']:.1f} "
                  f"seed={r['seed']} t={r['t_end']:.1f}s d={r['d_final']:+.2f}m "
                  f"ends={r['stance']} pitch={r['peak_pitch_deg']:.0f}deg "
                  f"turn={r['turn_deg']:.0f}deg "
                  f"({time.perf_counter() - t0:.0f} s)",
                  file=sys.stderr, flush=True)
    results.sort(key=lambda r: (r['scenario'], r['mode'], r['speed'], r['seed']))
    groups = {(sp['scenario'], sp['mode'], sp['speed']): [] for sp in specs}
    for r in results:
        groups[(r['scenario'], r['mode'], r['speed'])].append(r)
    print(f"{'scenario':14s} {'mode':4s} {'v':>4s} {'success':>8s} {'fell':>5s} "
          f"{'miss':>5s} {'peak_pitch':>10s} {'pitch_rms':>9s} "
          f"{'manoeuvres':>10s} {'flips':>5s} "
          f"{'qp_fails':>8s} {'pos_rms':>7s} {'hold_err':>8s} {'step_s':>6s} "
          f"{'time_s':>6s} {'turn':>5s}")
    tot_ok = tot = 0
    for (name, mode, speed), rs in groups.items():
        n = len(rs)
        ok = sum(r['success'] for r in rs)
        fell = sum(r['fell'] for r in rs)
        tot_ok += ok
        tot += n
        print(f"{name:14s} {mode:4s} {speed:4.1f} {ok:4d}/{n:<3d} {fell:5d} "
              f"{n - ok - fell:5d} "
              f"{np.mean([r['peak_pitch_deg'] for r in rs]):10.1f} "
              f"{np.mean([r['pitch_rms_deg'] for r in rs]):9.1f} "
              f"{np.mean([r['n_man'] for r in rs]):10.1f} "
              f"{np.mean([r['n_flip'] for r in rs]):5.1f} "
              f"{np.mean([r['solve_fail'] for r in rs]):8.1f} "
              f"{np.mean([r['pos_err_rms'] for r in rs]):7.3f} "
              f"{np.mean([r['hold_err'] for r in rs]):8.3f} "
              f"{np.mean([r['step_s'] for r in rs if r['step_s'] > 0] or [0.0]):6.1f} "
              f"{np.mean([r['t_end'] for r in rs if r['success']] or [0.0]):6.1f} "
              f"{np.max([r['turn_deg'] for r in rs]):5.0f}")
    print(f"total {tot_ok}/{tot} ({100.0 * tot_ok / max(tot, 1):.0f}%) "
          f"in {time.perf_counter() - t0:.0f} s wall")
    return tot_ok == tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scenarios', nargs='*', default=['all'])
    ap.add_argument('--controller', default='mpc')
    ap.add_argument('--duration', type=float, default=8.0)
    ap.add_argument('--noise', type=int, default=1)
    ap.add_argument('-v', '--verbose', action='store_true')
    ap.add_argument('--push', type=float, default=3.0,
                    help='impulse (N*s) for the flip scenario')
    ap.add_argument('--flip', type=int, default=1, help='enable the flip trigger')
    ap.add_argument('--speed', type=float, default=0.4,
                    help='velocity command (m/s) for the terrain scenarios')
    ap.add_argument('--mode', default='2wd',
                    help='start mode for stairs/curb scenarios: 2wd|4wd')
    ap.add_argument('--height', type=float, default=None,
                    help='riser height (m) for stairs/curb (default: config)')
    ap.add_argument('--slope', type=float, default=None,
                    help='ramp angle (deg) for ramp scenarios (default: config)')
    ap.add_argument('--log-dt', type=float, default=0.1, help='verbose log period (s)')
    ap.add_argument('--set', action='append', default=[],
                    help='override config, e.g. --set mpc.plan_rate=0.5')
    ap.add_argument('--seed', type=int, default=None,
                    help='seed the sensor-noise RNG (reproducible runs)')
    ap.add_argument('--terrain-seed', type=int, default=None,
                    help="seed of the 'random' terrain (default: the run's seed)")
    ap.add_argument('--friction', type=float, default=None,
                    help='wheel/ground friction of the SIMULATED plant only '
                         '(the controller keeps the configured value)')
    ap.add_argument('--mass-scale', type=float, default=1.0,
                    help='scale the body mass of the SIMULATED plant only')
    ap.add_argument('--record', default=None, metavar='DIR',
                    help="write every run's actions there, one .npz each "
                         "(sampling, policy and dagger controllers)")
    ap.add_argument('--sweep', action='store_true',
                    help='run seeds x speeds x modes in parallel, print rates')
    ap.add_argument('--seeds', default='0-9', help='sweep seeds, e.g. 0-19 or 1,3,5')
    ap.add_argument('--speeds', default='0.2,0.4,1.0', help='sweep speeds (m/s)')
    ap.add_argument('--modes', default='2wd,4wd', help='sweep start modes')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    names = []
    for n in args.scenarios:
        names += {'all': FLAT + ['stairs'], 'flat': FLAT,
                  'terrain': TERRAIN}.get(n, [n])
    base = dict(controller=args.controller, noise=args.noise, flip=args.flip,
                sets=args.set, duration=args.duration, push=args.push,
                height=args.height, slope=args.slope, log_dt=args.log_dt,
                friction=args.friction, mass_scale=args.mass_scale,
                terrain_seed=args.terrain_seed, record=args.record)
    if args.sweep:
        ok = sweep(names, base, _parse_seeds(args.seeds),
                   [float(v) for v in args.speeds.split(',')],
                   args.modes.split(','), args.jobs)
        sys.exit(0 if ok else 1)

    ok_all = True
    for name in names:
        res = run_spec(dict(base, scenario=name, seed=args.seed,
                            speed=args.speed, mode=args.mode,
                            verbose=args.verbose))
        ok = res['success']
        ok_all &= ok
        tag = 'FELL' if res['fell'] else (
            'OK ' if ok else ('RAN ' if res['runaway'] else 'MISS'))
        extra = f"moved={res['d_final']:+.2f}m ends={res['stance']} "
        if res['mid_stance']:
            extra += f"mid={res['mid_stance']} "
        if name in TERRAIN:
            extra = (f"d={res['d_final']:+.2f}m ground={res['z_ground']:.3f}m "
                     f"max_z={res['max_z']:.3f}m ends={res['stance']} "
                     f"man={res['n_man']} flips={res['n_flip']} "
                     f"step={res['step_s']:.1f}s ")
            if name.startswith('ramp') and name != 'rampstairs':
                extra += f"hold_err={res['hold_err']:.3f}m "
        print(f"[{tag}] {name:10s} t={res['t_end']:.2f}s {extra}"
              f"peak_pitch={res['peak_pitch_deg']:.1f}deg "
              f"pitch_rms={res['pitch_rms_deg']:.1f}deg sat={res['sat_frac']*100:.0f}% "
              f"pos_err_rms={res['pos_err_rms']:.3f}m final={res['final_pos_err']:+.3f}m "
              f"yaw={res['yaw_rate_mean']:+.2f} solve_max={res['solve_max_ms']:.2f}ms "
              f"fails={res['solve_fail']:.0f} flip={res['flip_phase_end']:.0f} "
              f"trip=({res['trip_L_deg']:.0f},{res['trip_R_deg']:.0f}) "
              f"turn={res['turn_deg']:.0f}deg "
              f"rt={res['realtime_x']:.1f}x")
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
