#!/usr/bin/env python3
"""
Plan a step and replay it in the simulator.

Prints the step plan for a riser (or a drop) of the given height: where the
stance wheel must stand, the three phases with their leg and pitch ranges,
peak torques and the feasibility checks.  Then runs it in MuJoCo under the
tracking controller, on a single step with a long tread, and reports how
closely each phase followed the plan and whether the robot ended standing
on the far side.

Usage (from the repository root):
    .venv/bin/python tools/plan_step.py --height 0.10 [--speed 0.4]
                                        [--mode 2wd|4wd] [--seed N] [--no-replay]
    --height H   riser height in metres; negative for a drop
Exit code 1 if the plan is infeasible or the replay fails.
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_headless as H                                  # noqa: E402
from controllers.hybrid_plant import HybridPlant          # noqa: E402
from controllers.mpc_plant import PlantParams             # noqa: E402
from controllers.step_planner import ExecPhase, StepPlanner  # noqa: E402
from robot_state import DriveMode                         # noqa: E402
from terrain import terrain_profile                       # noqa: E402

_NAMES = {ExecPhase.SWEEP: 'SWEEP', ExecPhase.TRANSFER: 'TRANSFER',
          ExecPhase.RISE: 'RISE'}


# A replay follows its plan when no phase leaves it by more than this.
TRACK_TOL_DEG = 6.0
TRACK_TOL_WHEEL = 0.06


def replay(height, speed, mode, seed, sets=()):
    """Run the planned step on a single riser or drop; returns a report dict."""
    np.random.seed(seed)
    cfg = H.build_config(dict(controller='mpc', noise=1, flip=1,
                              sets=['mpc.stair_strategy=planned'] + list(sets)))
    t = cfg.terrain
    t.terrain_type = 'box_stairs'
    t.stair_num_steps = 1
    t.stair_step_height = [abs(height), abs(height)]
    t.stair_top_length = 2.0
    t.stair_descend = False
    spawn_d = 0.0
    if height < 0.0:
        # Start on the tread, 0.6 m before the far edge (a cliff of |h|).
        spawn_d = t.stair_start_x + t.stair_step_depth + t.stair_top_length - 0.6
    profile = terrain_profile(cfg)
    trip = math.pi / 3 if mode == '2wd' else 0.0
    with H.Quiet():
        model, data, robot = H.make_robot(cfg, triplet=trip, spawn_d=spawn_d,
                                          spawn_z=H.ground_at(profile, spawn_d))
        if trip:
            robot.drive_mode = DriveMode.TWO_WD
            robot.triplet_base_angle = trip
            robot.triplet_ctrl_L.drive_mode = robot.drive_mode
            robot.triplet_ctrl_R.drive_mode = robot.drive_mode
    ctrl = robot.controller
    dt = cfg.sim.timestep
    z_goal = H.ground_at(profile, spawn_d) + height
    phase_t = {}             # phase -> [t_start, t_end]
    err = {}                 # phase -> [max |theta err|, max |lam err|, max |s err|]
    solve_ms = []
    planned = {}
    fell = False
    t_done = None
    for i in range(int(40.0 / dt)):
        tt = i * dt
        if abs(tt - 1.0) < dt / 2:
            ctrl.set_velocity_command(speed)
        with H.Quiet():
            robot.update(tt, dt)
        mujoco.mj_step(model, data)
        tel = ctrl.get_telemetry()
        ph = int(tel.get('exec_phase', 0))
        if ph in _NAMES:
            phase_t.setdefault(ph, [tt, tt])[1] = tt
            # Duration of this phase in the plan actually being run (the
            # first sweep is planned slower, until the mass is measured).
            planned[ph] = ctrl.executor.plan.phases[ph - ExecPhase.SWEEP].duration
            e = err.setdefault(ph, [0.0, 0.0, 0.0])
            e[0] = max(e[0], abs(tel['z_theta'] - tel['ref_theta']))
            e[1] = max(e[1], abs(tel['z_lam'] - tel['ref_lam']))
            e[2] = max(e[2], abs(tel['z_s'] - tel['ref_s']))
            solve_ms.append(tel['solve_ms'])
        if robot.check_fallen() or ctrl.fallen:
            fell = True
            break
        if tel.get('exec_steps', 0) >= 1 and t_done is None:
            t_done = tt
        if t_done is not None and tt - t_done > 2.0:
            break
    d_final = -float(data.qpos[0])
    on_goal = abs(H.ground_at(profile, d_final) - z_goal) < 0.01
    return dict(fell=fell, done=t_done is not None, on_goal=on_goal,
                phase_t=phase_t, err=err, d_final=d_final, planned=planned,
                solve_ms=np.array(solve_ms) if solve_ms else np.zeros(1),
                plan_ms=ctrl.executor.last_plan_ms)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--height', type=float, default=0.10)
    ap.add_argument('--speed', type=float, default=0.4)
    ap.add_argument('--mode', default='2wd')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--no-replay', action='store_true')
    ap.add_argument('--dynamic', action='store_true',
                    help='plan the weight transfer with the optimiser '
                         '(mpc.plan_dynamic, experimental)')
    ap.add_argument('--set', action='append', default=[],
                    help='config override, e.g. --set mpc.plan_rate=0.75')
    args = ap.parse_args()
    if args.dynamic:
        args.set.append('mpc.plan_dynamic=true')

    cfg = H.build_config(dict(controller='mpc', noise=1, flip=1, sets=args.set))
    planner = StepPlanner(HybridPlant(PlantParams.from_config(cfg)), cfg)
    t0 = time.perf_counter()
    plan = planner.plan(args.height)
    print(plan.summary())
    if planner.last_dynamic:
        print(f"  {planner.last_dynamic}")
    print(f"  planned in {(time.perf_counter() - t0) * 1e3:.0f} ms")
    if not plan.feasible:
        sys.exit(1)
    if args.no_replay:
        sys.exit(0)

    r = replay(args.height, args.speed, args.mode, args.seed, args.set)
    print(f"\nReplay in MuJoCo ({args.mode} start, {args.speed} m/s approach, "
          f"seed {args.seed}; the first sweep runs at the slow rate, until "
          f"the body mass is measured):")
    for ph, name in _NAMES.items():
        if ph not in r['phase_t']:
            continue
        t_a, t_b = r['phase_t'][ph]
        e = r['err'][ph]
        planned = r['planned'].get(ph, plan.phases[ph - ExecPhase.SWEEP].duration)
        print(f"  {name:8s} {t_b - t_a:4.1f} s (plan {planned:.1f} s)  worst "
              f"tracking error: pitch {math.degrees(e[0]):4.1f} deg, leg "
              f"{math.degrees(e[1]):4.1f} deg, wheel {e[2] * 100:4.1f} cm")
    print(f"  QP solve during the step: median {np.median(r['solve_ms']):.2f} ms, "
          f"max {r['solve_ms'].max():.2f} ms")
    # On plan: every phase stayed near its reference.  A step can also end
    # on the far side after leaving its plan (a scramble); that is not a
    # pass.
    worst = np.max([r['err'][ph] for ph in r['err']], axis=0) if r['err'] \
        else np.zeros(3)
    on_plan = (worst[0] < math.radians(TRACK_TOL_DEG)
               and worst[1] < math.radians(TRACK_TOL_DEG)
               and worst[2] < TRACK_TOL_WHEEL)
    ok = r['done'] and r['on_goal'] and not r['fell'] and on_plan
    if r['fell']:
        print("  RESULT: fell")
    elif not r['done']:
        print("  RESULT: the step did not complete")
    elif not r['on_goal']:
        print(f"  RESULT: completed, but the robot is not on the far side "
              f"(hub at {r['d_final']:.2f} m)")
    elif not on_plan:
        print(f"  RESULT: reached the far side, but NOT on the plan (tracking "
              f"error over {TRACK_TOL_DEG:.0f} deg or "
              f"{TRACK_TOL_WHEEL * 100:.0f} cm)")
    else:
        print("  RESULT: completed on plan; standing on the far side 2 s later")
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
