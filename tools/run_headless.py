#!/usr/bin/env python3
"""
Headless scenario runner for the tribot simulation (no viewer, no pacing).

Builds the same scene as tribot_sim.py and drives TribotBalanceBot through
scripted events (velocity commands, mode toggles, pushes), then prints a
summary: whether the robot stayed up, peak pitch, position error, torque
saturation, and MPC solve times.

Usage:
    .venv/bin/python tools/run_headless.py [scenario ...] [--controller mpc|lqr]
                                           [--duration S] [--noise 0|1] [--seed N]
Scenarios: balance4, balance2, drive4, drive2, transition, push4, push2,
           flip, stairs, all   (stairs: --mode 4wd|2wd, --speed; box stairs)
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config                          # noqa: E402
from robot import TribotBalanceBot, _euler_to_mj_quat   # noqa: E402
from robot_state import DriveMode                       # noqa: E402
from terrain import post_load_terrain                   # noqa: E402
from tribot_sim import _build_scene_xml                 # noqa: E402


class Quiet:
    def __enter__(self):
        self._out = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, *exc):
        sys.stdout.close()
        sys.stdout = self._out


def make_robot(cfg, triplet=0.0, pitch=None):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    xml = _build_scene_xml(os.path.join(root, cfg.sim.mjcf_path), cfg)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    cfg.sim.initial_triplet_angle = triplet
    if abs(triplet) > 1e-6:
        cfg.sim.initial_height = 0.178
    data.qpos[2] = cfg.sim.initial_height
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


def stair_ground_height(cfg, x):
    """
    Ground height under world x for the staircase the robot drives into.

    The robot drives toward -X; terrain.py builds the "neg" staircase from
    x = -stair_start_x with risers every stair_step_depth, and past the top
    tread the ground drops back to the floor.
    """
    t = cfg.terrain
    depth_in = -x - t.stair_start_x
    if depth_in < 0.0:
        return 0.0
    i = int(depth_in // t.stair_step_depth)
    if i >= t.stair_num_steps:
        return 0.0
    return t.stair_step_height[1] * (i + 1)


def run(cfg, scenario, duration, verbose=False, push_ns=3.0, speed=0.4,
        mode='2wd', log_dt=0.1):
    events = []          # (time, callable)
    triplet0 = 0.0
    if scenario in ('balance2', 'drive2', 'push2', 'flip') or \
            (scenario == 'stairs' and mode == '2wd'):
        triplet0 = math.pi / 3
    # Flat-ground scenarios must not depend on the configured terrain.
    cfg.terrain.terrain_type = 'box_stairs' if scenario == 'stairs' else 'flat'
    model, data, robot = make_robot(cfg, triplet=triplet0)
    ctrl = robot.controller
    if triplet0 != 0.0:
        robot.drive_mode = DriveMode.TWO_WD
        robot.triplet_base_angle = triplet0
        robot.triplet_ctrl_L.drive_mode = robot.drive_mode
        robot.triplet_ctrl_R.drive_mode = robot.drive_mode

    push_force = 0.0
    push_until = -1.0

    def do_push(impulse, dur=0.05):
        def f(t):
            nonlocal push_force, push_until
            push_force = impulse / dur
            push_until = t + dur
        return f

    if scenario in ('drive4', 'drive2'):
        events += [(1.0, lambda t: ctrl.set_velocity_command(0.5)),
                   (3.0, lambda t: ctrl.set_velocity_command(0.0)),
                   (4.0, lambda t: ctrl.set_yaw_rate(1.0)),
                   (5.0, lambda t: ctrl.set_yaw_rate(0.0))]
    elif scenario == 'transition':
        events += [(1.0, lambda t: robot.toggle_drive_mode()),
                   (3.5, lambda t: ctrl.set_velocity_command(0.3)),
                   (5.0, lambda t: ctrl.set_velocity_command(0.0)),
                   (6.0, lambda t: robot.toggle_drive_mode())]
    elif scenario == 'push4':
        events += [(1.0, do_push(1.5)), (3.0, do_push(-1.5)), (5.0, do_push(2.5))]
    elif scenario == 'push2':
        events += [(1.0, do_push(0.8)), (3.0, do_push(-0.8)), (5.0, do_push(1.5))]
    elif scenario == 'flip':
        events += [(1.5, do_push(push_ns, 0.05))]
    elif scenario == 'stairs':
        events += [(1.0, lambda t: ctrl.set_velocity_command(speed))]

    dt = cfg.sim.timestep
    n_steps = int(duration / dt)
    body = robot.body_id
    fwd_world = np.array([-1.0, 0.0, 0.0])

    peak_pitch = 0.0
    sat_ticks = 0
    ticks = 0
    fell = False
    log = []
    min_x = 0.0
    max_z = 0.0
    # Stairs: highest tread the hub has actually stood on (hub at least a
    # 4WD ground clearance above it), in risers.
    steps_climbed = 0
    n_risers = cfg.terrain.stair_num_steps if scenario == 'stairs' else 0
    riser_h = cfg.terrain.stair_step_height[1] if scenario == 'stairs' else 0.0
    pos_err_after = []
    t_wall0 = time.perf_counter()
    yaw_rates = []
    for i in range(n_steps):
        t = i * dt
        while events and events[0][0] <= t:
            events.pop(0)[1](t)
        data.xfrc_applied[body, :] = 0.0
        if t < push_until:
            data.xfrc_applied[body, :3] = fwd_world * push_force
        robot.update(t, dt)
        mujoco.mj_step(model, data)
        ticks += 1

        s = robot.state
        peak_pitch = max(peak_pitch, abs(s.true_pitch))
        min_x = min(min_x, float(data.qpos[0]))
        max_z = max(max_z, float(data.qpos[2]))
        if max(abs(v) for v in robot.actual_torques) > 0.98 * cfg.motor.max_torque:
            sat_ticks += 1
        if t > 1.5:
            pos_err_after.append(ctrl.target_position - s.position)
        if scenario.startswith('drive') and 4.2 < t < 5.0:
            yaw_rates.append(s.yaw_rate)
        if scenario == 'stairs' and riser_h > 0.0:
            ground = stair_ground_height(cfg, float(data.qpos[0]))
            if float(data.qpos[2]) - ground >= 0.10:
                steps_climbed = max(steps_climbed,
                                    int(round(ground / riser_h)))
        # A controller that has latched its own fall reflex has cut torque
        # for good: that run is over even if the body is still propped up.
        if robot.check_fallen() or getattr(ctrl, 'fallen', False):
            fell = True
            break
        if verbose and i % max(1, int(round(log_dt / dt))) == 0:
            tel = ctrl.get_telemetry()
            log.append((t, math.degrees(s.true_pitch), s.position,
                        tel.get('u_drive', 0.0), tel.get('u_triplet', 0.0),
                        tel.get('mode_4wd', -1),
                        tel.get('step_phase', -1),
                        math.degrees(s.triplet_angle_L),
                        math.degrees(s.triplet_angle_R),
                        float(data.qpos[0]), float(data.qpos[2]),
                        s.forward_velocity, tel.get('planner_2wd', -1),
                        math.degrees(tel.get('z_lam', 0.0)),
                        math.degrees(tel.get('ref_lam', 0.0)),
                        tel.get('ref_s', 0.0) - tel.get('z_s', 0.0),
                        tel.get('solve_ok', -1)))
    wall = time.perf_counter() - t_wall0
    tel = ctrl.get_telemetry()
    result = {
        'scenario': scenario,
        'fell': fell,
        't_end': ticks * dt,
        'peak_pitch_deg': math.degrees(peak_pitch),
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
        'min_x': min_x,
        'max_z': max_z,
        'steps_climbed': steps_climbed,
        'n_steps': n_risers,
    }
    if scenario == 'stairs':
        if fell:
            result['outcome'] = 'FELL'
        elif steps_climbed >= n_risers:
            result['outcome'] = 'CLIMBED'
        else:
            result['outcome'] = 'STALLED'
    else:
        result['outcome'] = 'FELL' if fell else 'OK'
    if verbose:
        print(f"    {'t':>5s} {'pitch':>7s} {'pos':>7s} {'u_d':>6s} {'u_t':>6s} "
              f"{'4wd':>4s} {'step':>4s} {'phiL':>7s} {'phiR':>7s} "
              f"{'x':>7s} {'z':>6s} {'v':>6s} {'p2':>3s} {'lam':>6s} {'lamr':>6s} "
              f"{'ds':>6s} {'ok':>2s}")
        for row in log:
            print(f"    {row[0]:5.2f} {row[1]:7.2f} {row[2]:7.3f} {row[3]:6.2f} "
                  f"{row[4]:6.2f} {row[5]:4.0f} {row[6]:4.0f} {row[7]:7.1f} {row[8]:7.1f} "
                  f"{row[9]:7.3f} {row[10]:6.3f} {row[11]:6.2f} {row[12]:3.0f} "
                  f"{row[13]:6.1f} {row[14]:6.1f} {row[15]:+6.3f} {row[16]:2.0f}")
    return result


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
                    help='velocity command (m/s) for the stairs scenario')
    ap.add_argument('--mode', default='2wd', help='start mode for stairs: 2wd|4wd')
    ap.add_argument('--log-dt', type=float, default=0.1, help='verbose log period (s)')
    ap.add_argument('--set', action='append', default=[],
                    help='override config, e.g. --set mpc.step_approach_speed=0.15')
    ap.add_argument('--seed', type=int, default=None,
                    help='seed the sensor-noise RNG (reproducible runs)')
    ap.add_argument('--heights', default=None,
                    help='stairs sweep: riser heights in m, e.g. 0.05,0.10,0.17')
    ap.add_argument('--seeds', default=None,
                    help='stairs sweep: seed range "0-9" or list "0,3,7"')
    args = ap.parse_args()

    names = args.scenarios
    if names == ['all']:
        names = ['balance4', 'balance2', 'drive4', 'drive2', 'transition',
                 'push4', 'push2', 'flip', 'stairs']

    def make_cfg(seed):
        if seed is not None:
            np.random.seed(seed)
        cfg = load_config()
        cfg.sim.controller = args.controller
        cfg.imu.add_sensor_noise = bool(args.noise)
        cfg.mpc.flip_enabled = bool(args.flip)
        for item in args.set:
            path, val = item.split('=', 1)
            obj = cfg
            *parents, leaf = path.split('.')
            for part in parents:
                obj = getattr(obj, part)
            cur = getattr(obj, leaf)
            if isinstance(cur, bool):
                new = val.lower() in ('1', 'true', 'yes')
            elif isinstance(cur, list):
                new = [float(v) for v in val.split(',')]
            else:
                new = type(cur)(val)
            setattr(obj, leaf, new)
        return cfg

    def report(name, res):
        tag = res['outcome']
        extra = ''
        if name == 'stairs':
            extra = (f"climbed={res['steps_climbed']}/{res['n_steps']} "
                     f"min_x={res['min_x']:+.2f}m max_z={res['max_z']:.3f}m ")
        print(f"[{tag:7s}] {name:10s} t={res['t_end']:.2f}s {extra}"
              f"peak_pitch={res['peak_pitch_deg']:.1f}deg sat={res['sat_frac']*100:.0f}% "
              f"pos_err_rms={res['pos_err_rms']:.3f}m final={res['final_pos_err']:+.3f}m "
              f"yaw={res['yaw_rate_mean']:+.2f} solve_max={res['solve_max_ms']:.2f}ms "
              f"fails={res['solve_fail']:.0f} flip={res['flip_phase_end']:.0f} "
              f"trip=({res['trip_L_deg']:.0f},{res['trip_R_deg']:.0f}) "
              f"rt={res['realtime_x']:.1f}x")

    ok_all = True
    if args.heights is not None or args.seeds is not None:
        # Stair sweep: heights x seeds, one summary table.
        heights = ([float(h) for h in args.heights.split(',')]
                   if args.heights else None)
        if args.seeds is None:
            seeds = [args.seed if args.seed is not None else 0]
        elif '-' in args.seeds:
            a, b = args.seeds.split('-')
            seeds = list(range(int(a), int(b) + 1))
        else:
            seeds = [int(s) for s in args.seeds.split(',')]
        if heights is None:
            heights = [load_config().terrain.stair_step_height[1]]
        duration = max(args.duration, 14.0)
        table = {}
        for h in heights:
            for seed in seeds:
                cfg = make_cfg(seed)
                cfg.terrain.stair_step_height = [h, h]
                res = run(cfg, 'stairs', duration, verbose=args.verbose,
                          speed=args.speed, mode=args.mode, log_dt=args.log_dt)
                table[(h, seed)] = res
                print(f"h={h:.2f} seed={seed}: ", end='')
                report('stairs', res)
                ok_all &= res['outcome'] == 'CLIMBED'
        print(f"\nStairs sweep ({args.mode}, {args.speed} m/s): "
              f"C = climbed all, S = stalled (risers climbed), F = fell")
        print(f"  {'riser':>6s} " + ' '.join(f"{s:>4d}" for s in seeds)
              + f"  {'climbed':>8s}")
        for h in heights:
            cells, n_ok = [], 0
            for seed in seeds:
                res = table[(h, seed)]
                if res['outcome'] == 'CLIMBED':
                    cells.append('   C')
                    n_ok += 1
                elif res['outcome'] == 'FELL':
                    cells.append('   F')
                else:
                    cells.append(f"  S{res['steps_climbed']}")
            print(f"  {h:6.2f} " + ' '.join(cells)
                  + f"  {n_ok:3d}/{len(seeds):<3d}")
        sys.exit(0 if ok_all else 1)

    for name in names:
        cfg = make_cfg(args.seed)
        duration = max(args.duration, 14.0) if name == 'stairs' else args.duration
        res = run(cfg, name, duration, verbose=args.verbose,
                  push_ns=args.push, speed=args.speed, mode=args.mode,
                  log_dt=args.log_dt)
        ok_all &= res['outcome'] in ('OK', 'CLIMBED')
        report(name, res)
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
