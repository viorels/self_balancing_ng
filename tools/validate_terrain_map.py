#!/usr/bin/env python3
"""
Validate the terrain map (controllers/terrain_map.py) against the simulator.

Drives the robot over a terrain, feeds every probe scan and the hub
odometry to a separate TerrainMap, and checks what the step planner reads
from such a map, at every scan, against ground truth:

  * where each riser or drop ahead is, relative to the hub, and how high;
  * the ground height ahead, relative to the ground under the hub;
  * the slope of each ramp ahead and where it starts and ends.

Everything is relative to the hub on purpose.  Wheel odometry cannot hold
an absolute position over a step (a blocked wheel spins, a loaded one
creeps), so the map does not try to: it locates the robot against the
terrain features in view.  The drift of the dead-reckoned hub position is
reported for information.

Run from the repository root:
    .venv/bin/python tools/validate_terrain_map.py [-v]
Exit code 1 if a case is outside tolerance: 1 cm for edges and heights,
1 deg for slopes, 3 cm for where a ramp starts or ends (a 4 mm fit
tolerance on a 10 deg slope is 2.3 cm along the ground).
"""

from __future__ import annotations

import math
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_headless as H                                  # noqa: E402
from controllers.mpc_plant import PITCH_SIGN, grounded_wheel_offset  # noqa: E402
from controllers.terrain_map import HubOdometry, TerrainMap          # noqa: E402
from robot_state import DriveMode                         # noqa: E402
from terrain import terrain_profile                       # noqa: E402

_PI_3 = math.pi / 3.0


def leg_angle(theta, phi_L, phi_R):
    """Leg angle of the lowest wheel, sides combined on the circle."""
    a_L = grounded_wheel_offset(theta, phi_L)
    a_R = grounded_wheel_offset(theta, phi_R)
    d = (a_R - a_L + _PI_3) % (2.0 * _PI_3) - _PI_3
    return -(a_L + 0.5 * d)


def true_features(truth, origin):
    """Edges [(x, step)] and ramps [(x0, x1, angle)] in the map frame."""
    edges, ramps = [], []
    for (d0, z0), (d1, z1) in zip(truth[:-1], truth[1:]):
        if abs(d1 - d0) < 1e-9 and abs(z1 - z0) > 1e-6:
            edges.append((d0 - origin, z1 - z0))
        elif abs(z1 - z0) > 1e-6:
            ramps.append((d0 - origin, d1 - origin, math.atan2(z1 - z0, d1 - d0)))
    return edges, ramps


def run_case(scenario, mode, speed, duration, seed=1, height=None, slope=None,
             probe_range=0.8, verbose=False, strategy='planned'):
    np.random.seed(seed)
    cfg = H.build_config(dict(controller='mpc', noise=1, flip=1,
                              sets=[f'mpc.stair_strategy={strategy}']))
    cfg.terrain.probe_range = probe_range
    spawn_d, _, _ = H.setup_terrain(cfg, scenario, height, slope)
    truth = terrain_profile(cfg)
    two_wd = scenario == 'ramp2' or (scenario in H.MODE_ARG and mode == '2wd')
    trip = _PI_3 if two_wd else 0.0
    with H.Quiet():
        model, data, robot = H.make_robot(cfg, triplet=trip, spawn_d=spawn_d,
                                          spawn_z=H.ground_at(truth, spawn_d))
        if trip:
            robot.drive_mode = DriveMode.TWO_WD
            robot.triplet_base_angle = trip
            robot.triplet_ctrl_L.drive_mode = robot.drive_mode
            robot.triplet_ctrl_R.drive_mode = robot.drive_mode
    ctrl = robot.controller
    tmap = TerrainMap()
    hub = HubOdometry(cfg.robot.triplet_radius)
    dt = cfg.sim.timestep
    last_scan = None
    n_scan = 0
    edges, ramps = true_features(truth, 0.0)
    view_lo, view_hi = 0.06, probe_range - 0.10

    e_edge = e_step = e_h = e_slope = e_kink = 0.0
    n_edge_obs = n_edge_missing = n_slope_obs = 0
    first_seen = {}
    drift = []
    fell = False
    for i in range(int(duration / dt)):
        t = i * dt
        if abs(t - 1.0) < dt / 2:
            ctrl.set_velocity_command(speed)
        with H.Quiet():
            robot.update(t, dt)
        mujoco.mj_step(model, data)
        s = robot.state
        theta = PITCH_SIGN * s.pitch
        lam_L = -grounded_wheel_offset(theta, s.triplet_angle_L)
        lam_R = -grounded_wheel_offset(theta, s.triplet_angle_R)
        x_hub = hub.update(s.position, lam_L, lam_R, tmap.slope(tmap.x))
        d_true = -float(data.qpos[0])            # hub, truth frame
        if i == 0:
            d0, x0 = d_true, x_hub
        drift.append((x_hub - x0) - (d_true - d0))
        if robot.check_fallen():
            fell = True
            break
        if s.terrain_heights is last_scan:
            continue                             # no new scan this step
        last_scan = s.terrain_heights
        n_scan += 1
        x_map = tmap.update(x_hub, s.terrain_offsets, s.terrain_heights)

        # --- Edges ahead: position relative to the hub, and height ---
        lm = tmap.landmarks()
        near_edge = False
        for n, (xe, step) in enumerate(edges):
            rel = xe - d_true
            near_edge |= abs(rel) < 0.02
            if not (view_lo <= rel <= view_hi):
                continue
            first_seen.setdefault(n, t)
            if t - first_seen[n] < 0.3:
                continue                         # still being established
            cand = [e for e in lm if e.step * step > 0
                    and abs((e.x - x_map) - rel) < 0.06]
            if not cand:
                n_edge_missing += 1
                continue
            best = min(cand, key=lambda e: abs((e.x - x_map) - rel))
            e_edge = max(e_edge, abs((best.x - x_map) - rel))
            e_step = max(e_step, abs(best.step - step))
            n_edge_obs += 1
        if n_scan % 5 or t < 0.3:
            continue

        # --- Ground ahead, relative to the ground under the hub ---
        if not near_edge:
            z_true0 = H.ground_at(truth, d_true)
            for d in np.arange(0.03, probe_range - 0.05, 0.01):
                if any(abs(d_true + d - xe) < 0.02 for xe, _ in edges) or \
                        any(abs(x_map + d - e.x) < 0.02 for e in tmap.edges):
                    continue
                err = abs((tmap.height(x_map + d) - tmap.z_hub)
                          - (H.ground_at(truth, d_true + d) - z_true0))
                e_h = max(e_h, err)

        # --- Ramps ahead: slope, start and end ---
        if ramps and t > 0.6:
            poly = tmap.profile(x_map, x_map + probe_range - 0.02)
            for xa, xb, ang in ramps:
                mid = d_true + 0.45
                if xa + 0.15 < mid < xb - 0.15:     # 30 cm of ramp around mid
                    e_slope = max(e_slope, abs(
                        tmap.slope(x_map + 0.45, half_window=0.12) - ang))
                    n_slope_obs += 1
                for xk in (xa, xb):
                    rel = xk - d_true
                    if 0.25 <= rel <= probe_range - 0.25:
                        kinks = [v[0] - x_map for v in poly[1:-1]]
                        e_kink = max(e_kink, min((abs(k - rel) for k in kinks),
                                                 default=probe_range))
    drift = np.array(drift)
    if verbose:
        print("      edges in the map:", [(round(e.x, 3), round(e.step, 3), e.n)
                                          for e in tmap.edges])
    return dict(fell=fell, travelled=-float(data.qpos[0]) - d0,
                e_edge=e_edge, e_step=e_step, n_edge_obs=n_edge_obs,
                n_edge_missing=n_edge_missing, e_h=e_h, e_slope=e_slope,
                n_slope_obs=n_slope_obs, e_kink=e_kink,
                drift_max=float(np.abs(drift).max()))


def main():
    verbose = '-v' in sys.argv
    cases = [
        # label, scenario, mode, speed, duration, kwargs
        ("approach to the stairs, 4WD -> 2WD shift", 'stairs', '4wd', 0.2, 3.0, {}),
        ("10 cm curb, planned step", 'curb', '2wd', 0.4, 20.0, {}),
        ("stairs up, planned steps, 4WD start", 'stairs', '4wd', 0.4, 32.0,
         dict(seed=3)),
        ("stairs down, planned steps", 'stairs_down', '2wd', 0.4, 32.0, {}),
        # The legacy manoeuvres spin the wheels against the riser: metres
        # of odometry drift, which the map has to see through.
        ("stairs, legacy manoeuvres (wheels spin)", 'stairs', '4wd', 0.4,
         12.0, dict(seed=3, strategy='legacy')),
        ("stairs up and down, legacy manoeuvres", 'stairs_updown', '4wd', 0.2,
         16.0, dict(strategy='legacy')),
        ("10 deg ramp, 4WD", 'ramp4', '4wd', 0.4, 12.0, dict(slope=10.0)),
        ("10 deg ramp, 2WD", 'ramp2', '2wd', 0.4, 12.0, dict(slope=10.0)),
        ("15 deg ramp, 2WD", 'ramp2', '2wd', 0.4, 12.0, dict(slope=15.0)),
        ("5 deg ramp then stairs, 4WD start", 'rampstairs', '4wd', 0.2, 12.0,
         dict(slope=5.0)),
    ]
    ok_all = True
    print("Worst error over every scan of the run, relative to the hub:")
    for label, scen, mode, speed, dur, kw in cases:
        r = run_case(scen, mode, speed, dur, verbose=verbose, **kw)
        good = (r['e_edge'] <= 0.01 and r['e_step'] <= 0.01
                and r['n_edge_missing'] == 0 and r['e_h'] <= 0.01
                and r['e_slope'] <= math.radians(1.0) and r['e_kink'] <= 0.03)
        ok_all &= good
        print(f"  {label}{' (fell)' if r['fell'] else ''}: "
              f"travelled {r['travelled']:.2f} m")
        parts = [f"ground height {r['e_h'] * 1000:4.1f} mm"]
        if r['n_edge_obs'] or r['n_edge_missing']:
            parts.append(f"edges: position {r['e_edge'] * 1000:4.1f} mm, height "
                         f"{r['e_step'] * 1000:4.1f} mm, not in the map "
                         f"{r['n_edge_missing']} of "
                         f"{r['n_edge_obs'] + r['n_edge_missing']} sightings")
        if r['n_slope_obs']:
            parts.append(f"ramps: slope {math.degrees(r['e_slope']):4.2f} deg, "
                         f"start/end {r['e_kink'] * 1000:4.1f} mm")
        print("    " + " | ".join(parts))
        print(f"    dead-reckoned hub position drifted up to "
              f"{r['drift_max'] * 100:.1f} cm   "
              f"{'ok' if good else 'OUT OF TOLERANCE'}")
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
