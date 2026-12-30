#!/usr/bin/env python3
"""
How good are the sampling controller's actions as training labels?

The controller (`--controller sampling`, with whatever `--set` gives it)
drives a few short runs.  Along them the tool measures, by regime:

  spread   at a snapshot (every `--every` seconds) the planner is asked
           again `--repeats` times from the same state and the same carried
           plan, each time with another noise seed.  The spread is the
           standard deviation of the torques it would apply, as a
           percentage of the torque limits [u_d, u_t]: what a network
           trained on these labels has to average away.
  step     RMS change of the applied torques from one plan to the next
           (same units): how rough the label is along a run.
  pitch    RMS body pitch (deg).
  cost     mean cost of the plan chosen.
  ms       mean time of one plan.

Regimes: rest4, rest2 (standing, resting on two wheel pairs or balancing
on one), cruise4, cruise2 (driving on the flat), ramp, approach (an edge
0.2 to 0.6 m ahead), climb and descend (an edge within 0.2 m of the hub).

Usage:
    .venv/bin/python tools/label_noise.py [--set mpc.sample_...=V ...]
        [--repeats 8] [--every 0.2] [--seed 0] [--runs flat4,flat2,...]
        [--json FILE] [--label NAME]

    --runs    which runs to drive (default all): flat4, flat2 (3 s
              standing, then 0.4 m/s), ramp, curb, down
    --json    also write the table there, to set variants side by side

The runs of one seed repeat exactly, snapshots included: after the
repeated questions the planner's state is put back.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_headless as H                                    # noqa: E402
from robot_state import DriveMode                           # noqa: E402

# name: (scenario, start mode, time limit s, speed m/s from `t_go` on, t_go)
RUNS = {
    'flat4': ('balance4', '4wd', 7.0, 0.4, 3.0),
    'flat2': ('balance2', '2wd', 7.0, 0.4, 3.0),
    'ramp':  ('ramp4', '4wd', 9.0, 0.4, 1.0),
    'curb':  ('curb', '2wd', 12.0, 0.4, 1.0),
    'down':  ('stairs_down', '2wd', 9.0, 0.4, 1.0),
}
REGIMES = ('rest4', 'rest2', 'cruise4', 'cruise2', 'ramp', 'approach',
           'climb', 'descend')


def regime(ctrl, d: float) -> str:
    """The regime the robot is in, from where it is and what it is asked."""
    pm = ctrl.pm
    if pm.edges.size:
        off = pm.edges[:, 0] - d
        k = int(np.argmin(np.abs(off)))
        if abs(off[k]) < 0.2:
            return 'climb' if pm.edges[k, 1] > 0.0 else 'descend'
        ahead = off[(off >= 0.2) & (off < 0.6)]
        if ahead.size:
            return 'approach'
    slope = float(pm.ground(d + 0.01) - pm.ground(d - 0.01)) / 0.02
    if abs(slope) > 0.02:
        return 'ramp'
    moving = ctrl._velocity_command != 0.0 or abs(ctrl._v_ref) > 0.0
    return ('cruise' if moving else 'rest') + ('4' if ctrl.rest4 else '2')


def drive(cfg, name: str, repeats: int, every: float, rows: dict):
    """One run; adds what it measures to `rows[regime]`."""
    scenario, mode, limit, speed, t_go = RUNS[name]
    spawn_d, _, _ = H.setup_terrain(cfg, scenario)
    profile = H.terrain_profile(cfg)
    trip = math.pi / 3 if mode == '2wd' else 0.0
    model, data, robot = H.make_robot(
        cfg, triplet=trip, spawn_d=spawn_d,
        spawn_z=H.ground_at(profile, spawn_d))
    ctrl = robot.controller
    if trip:
        robot.drive_mode = DriveMode.TWO_WD
        robot.triplet_base_angle = trip
        robot.triplet_ctrl_L.drive_mode = robot.drive_mode
        robot.triplet_ctrl_R.drive_mode = robot.drive_mode
    sampler = ctrl.sampler
    u_max = sampler.u_max
    asked = sampler.plan
    snap = {'next': 0.5, 'last': None}

    def applied(t, state):
        a = sampler.action(t)
        if sampler.servo is None:
            return a
        if sampler.law is not None and sampler.on_law:
            # `mpc.sample_nominal=on` and the linear law drives.
            return ctrl.law.torques(state, ctrl.u, ctrl.law.stance(state))
        if ctrl.pm.split:
            # The split's setpoint is the controller's, not the plan's.
            a = np.append(a, ctrl.split_ref(t))
        return sampler.servo.torques(state, a)[:len(u_max)]

    def plan(t, state, cost, iterations=1, **kw):
        """The controller's replan, with the repeated questions before it
        at a snapshot."""
        if t >= snap['next'] and sampler.plans > 0:
            snap['next'] = t + every
            st = sampler.get_state()
            us, cs = [], []
            for m in range(repeats):
                sampler.set_state(st)
                sampler.rng = np.random.default_rng(10_000 + m)
                cs.append(asked(t, state, cost, iterations, **kw))
                us.append(applied(t, state) / u_max)
            sampler.rng = np.random.default_rng(0)
            sampler.set_state(st)
            snap['last'] = (np.std(us, axis=0), float(np.mean(cs)))
        return asked(t, state, cost, iterations, **kw)

    sampler.plan = plan
    dt = cfg.sim.timestep
    prev = None                     # (regime, torques) at the last plan
    went = False
    for i in range(int(limit / dt)):
        t = i * dt
        if not went and t >= t_go:
            ctrl.set_velocity_command(speed)
            went = True
        plans = sampler.plans
        robot.update(t, dt)
        mujoco.mj_step(model, data)
        if robot.check_fallen() or ctrl.fallen:
            print(f'  {name}: fell at {t:.2f} s', file=sys.stderr)
            break
        if sampler.plans == plans or plans == 0:
            continue
        # A plan was made this tick.
        d = -float(data.qpos[0])
        r = regime(ctrl, d)
        row = rows.setdefault(r, dict(spread=[], step=[], pitch=[], cost=[],
                                      ms=[]))
        u = np.array(ctrl.u)[:len(u_max)] / u_max
        if prev is not None and prev[0] == r:
            row['step'].append(u - prev[1])
        prev = (r, u)
        row['pitch'].append(robot.state.true_pitch)
        row['cost'].append(sampler.best_cost)
        row['ms'].append(sampler.last_ms)
        if snap['last'] is not None:
            row['spread'].append(snap['last'][0])
            snap['last'] = None
    sampler.close()


def table(rows: dict) -> list:
    out = []
    for r in REGIMES:
        if r not in rows:
            continue
        w = rows[r]
        sp = np.array(w['spread']).reshape(-1, 2)
        stp = np.array(w['step']).reshape(-1, 2)
        rms = lambda a: (np.sqrt((a ** 2).mean(axis=0)) if len(a)       # noqa: E731
                         else np.full(2, np.nan))
        out.append(dict(
            regime=r, snapshots=len(sp), plans=len(w['pitch']),
            spread_ud=100.0 * rms(sp)[0], spread_ut=100.0 * rms(sp)[1],
            step_ud=100.0 * rms(stp)[0], step_ut=100.0 * rms(stp)[1],
            pitch_rms=math.degrees(math.sqrt(np.mean(np.square(w['pitch'])))),
            cost=float(np.mean(w['cost'])), ms=float(np.mean(w['ms']))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--set', action='append', default=[])
    ap.add_argument('--repeats', type=int, default=8)
    ap.add_argument('--every', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--runs', default=','.join(RUNS))
    ap.add_argument('--json', default=None)
    ap.add_argument('--label', default=None)
    args = ap.parse_args()

    rows: dict = {}
    tic = time.perf_counter()
    for name in args.runs.split(','):
        np.random.seed(args.seed)
        cfg = H.build_config(dict(controller='sampling', noise=1, flip=1,
                                  sets=list(args.set), seed=args.seed))
        with H.Quiet():
            drive(cfg, name, args.repeats, args.every, rows)
        print(f'  {name} done, {time.perf_counter() - tic:.0f} s',
              file=sys.stderr)
    out = table(rows)
    label = args.label or (' '.join(args.set) or 'defaults')
    print(f'\nLabels of the sampling controller: {label} '
          f'(seed {args.seed}, {args.repeats} repeats)\n')
    print('| Regime | Snapshots | Spread u_d / u_t (% of limit) | '
          'Step u_d / u_t (%) | Pitch RMS | Cost | Plan ms |')
    print('|---|---|---|---|---|---|---|')
    for r in out:
        print(f"| {r['regime']} | {r['snapshots']} | "
              f"{r['spread_ud']:.2f} / {r['spread_ut']:.2f} | "
              f"{r['step_ud']:.2f} / {r['step_ut']:.2f} | "
              f"{r['pitch_rms']:.1f}° | {r['cost']:.2f} | {r['ms']:.0f} |")
    if args.json:
        with open(args.json, 'w') as fh:
            json.dump(dict(label=label, seed=args.seed, sets=args.set,
                           rows=out), fh, indent=1)


if __name__ == '__main__':
    main()
