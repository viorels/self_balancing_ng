#!/usr/bin/env python3
"""
Build the stair-step trajectory library (controllers/step_library.py).

For each riser height the sweep-and-pull manoeuvre is solved as a direct
collocation problem on the planar model with the robot's actual plate
outline (from the MJCF collision mesh) kept clear of the step.  Heights
for which no feasible trajectory is found are recorded as infeasible so
the planner holds in front of them instead of trying.

Run from the repository root:
    .venv/bin/python tools/optimize_step.py [--heights 0.04:0.18:0.01]
                                            [--out models/step_library.npz]
"""

import argparse
import math
import os
import sys
import time

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config                                   # noqa: E402
from controllers.mpc_plant import PlanarPlant, PlantParams        # noqa: E402
from controllers.step_library import (                            # noqa: E402
    StepGeometry, StepLibrary, StepLimits, optimize_step, simplify_polygon,
)
from tribot_sim import _build_scene_xml                           # noqa: E402


def plate_outline(cfg):
    """Convex outline of the triplet collision mesh in the (forward, up) plane."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model = mujoco.MjModel.from_xml_string(
        _build_scene_xml(os.path.join(root, cfg.sim.mjcf_path), cfg))
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'l_triplet')
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == bid and model.geom_contype[g]:
            mid = model.geom_dataid[g]
            v0, nv = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            V = model.mesh_vert[v0:v0 + nv]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, model.geom_quat[g])
            Vb = V @ R.reshape(3, 3).T + model.geom_pos[g]
            P = np.column_stack([-Vb[:, 0], Vb[:, 2]])   # forward = -body x
            hull = ConvexHull(P)
            return simplify_polygon(P[hull.vertices])
    raise RuntimeError("triplet collision geom not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--heights', default='0.04:0.18:0.01',
                    help='start:stop:step in metres, or a comma list')
    ap.add_argument('--out', default='models/step_library.npz')
    ap.add_argument('--iter', type=int, default=300)
    ap.add_argument('--w-u', type=float, default=0.3, help='effort weight')
    ap.add_argument('--w-theta', type=float, default=2.0, help='body lean weight')
    ap.add_argument('--w-time', type=float, default=0.05, help='duration weight')
    ap.add_argument('-v', '--verbose', action='store_true')
    args = ap.parse_args()

    if ':' in args.heights:
        a, b, s = (float(v) for v in args.heights.split(':'))
        heights = list(np.round(np.arange(a, b + 0.5 * s, s), 4))
    else:
        heights = [float(v) for v in args.heights.split(',')]

    cfg = load_config()
    m = cfg.mpc
    plant = PlanarPlant(PlantParams.from_config(cfg))
    plate = plate_outline(cfg)
    geom = StepGeometry(R=plant.p.R, r=plant.p.r, plate=plate)
    lim = StepLimits(u_d_max=2.0 * cfg.motor.max_torque * (1.0 - m.yaw_reserve),
                     u_t_max=2.0 * m.triplet_torque_max * (1.0 - m.leg_reserve))
    print(f"plate outline: {len(plate)} vertices, tips at "
          f"{np.max(np.hypot(plate[:, 0], plate[:, 1])):.3f} m")
    print(f"limits: |u_d| <= {lim.u_d_max:.2f} Nm, |u_t| <= {lim.u_t_max:.2f} Nm")

    lib = StepLibrary()
    x0 = None
    for h in heights:
        t0 = time.perf_counter()
        tr = optimize_step(plant, geom, lim, h, max_iter=args.iter,
                           w_u=args.w_u, w_theta=args.w_theta,
                           w_time=args.w_time, verbose=args.verbose, x0=x0)
        dt = time.perf_counter() - t0
        lib.entries[h] = tr
        tag = 'ok  ' if tr.feasible else 'FAIL'
        print(f"[{tag}] h={h:.3f} m  standoff {tr.standoff:+.3f} m  landing "
              f"{tr.landing:.3f} m  sweep {tr.t_td:.2f} s  total {tr.duration:.2f} s"
              f"  |u_t|max {np.max(np.abs(tr.u[:, 1])):.2f}  |u_d|max "
              f"{np.max(np.abs(tr.u[:, 0])):.2f}  theta max "
              f"{math.degrees(np.max(np.abs(tr.z[:, 2]))):.1f} deg  "
              f"cost {tr.cost:.2f}  ({dt:.0f} s)")
        if tr.feasible:
            x0 = tr.x_opt
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    lib.save(args.out)
    n_ok = sum(tr.feasible for tr in lib.entries.values())
    print(f"saved {args.out}: {n_ok}/{len(heights)} heights feasible")


if __name__ == '__main__':
    main()
