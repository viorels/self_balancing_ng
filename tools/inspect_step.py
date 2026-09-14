#!/usr/bin/env python3
"""
Print a step-library trajectory and its constraint residuals.

    .venv/bin/python tools/inspect_step.py models/step_library.npz 0.10
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_config                                   # noqa: E402
from controllers.mpc_plant import PlanarPlant, PlantParams        # noqa: E402
from controllers.step_library import (                            # noqa: E402
    StepGeometry, StepLibrary, StepLimits, _Transcription,
)
from optimize_step import plate_outline                           # noqa: E402


def main():
    path, h = sys.argv[1], float(sys.argv[2])
    lib = StepLibrary.load(path)
    tr = lib.entries[min(lib.entries, key=lambda k: abs(k - h))]
    print(f"h={tr.h:.3f} feasible={tr.feasible} standoff={tr.standoff:+.3f} "
          f"landing={tr.landing:.3f} t_td={tr.t_td:.2f} T={tr.duration:.2f} cost={tr.cost:.3f}")
    print(f"  {'t':>5s} {'m':>2s} {'s':>7s} {'sd':>6s} {'theta':>6s} {'thd':>6s} "
          f"{'lam':>7s} {'lamd':>6s} {'u_d':>6s} {'u_t':>6s}")
    for k in range(len(tr.t)):
        z, u = tr.z[k], tr.u[k]
        print(f"  {tr.t[k]:5.2f} {tr.mode[k]:2d} {z[0]:+7.3f} {z[1]:+6.2f} "
              f"{math.degrees(z[2]):+6.1f} {z[3]:+6.2f} {math.degrees(z[4]):+7.1f} "
              f"{z[5]:+6.2f} {u[0]:+6.2f} {u[1]:+6.2f}")
    # residuals per block type
    cfg = load_config()
    plant = PlanarPlant(PlantParams.from_config(cfg))
    geom = StepGeometry(R=plant.p.R, r=plant.p.r, plate=plate_outline(cfg))
    m = cfg.mpc
    lim = StepLimits(u_d_max=2.0 * cfg.motor.max_torque * (1.0 - m.yaw_reserve),
                     u_t_max=2.0 * m.triplet_torque_max * (1.0 - m.leg_reserve))
    counts = [int(np.sum(tr.mode == m)) - 1 for m in (0, 1, 2)]
    NA, NB, NC = counts
    T = _Transcription(plant, geom, lim, tr.h, NA, NB, NC, 0.3, 2.0, 0.05)
    x = np.zeros(T.n)
    x[0] = tr.t[NA]
    x[1] = tr.t[NA + 1 + NB] - tr.t[NA + 1]
    x[2] = tr.t[-1] - tr.t[NA + NB + 2]
    x[3:] = np.hstack([tr.z, tr.u]).ravel()
    print("\nworst inequality entries (name, node, value):")
    g = T.ineq(x)
    r = 0
    worst = []
    for b in T.ineq_blocks:
        v = g[r:r + b.size]
        worst.append((float(v.min()), b.size, b.cols[0]))
        r += b.size
    for v, size, col in sorted(worst)[:8]:
        node = (col - 3) // 8
        kind = {1: 'wall/standoff', 2: 'band / friction / normals',
                3: 'touchdown / roll-in band', 6: 'clearance'}.get(size, str(size))
        print(f"  {kind:26s} node {node:3d}  {v:+.4f}")
    e = T.eq(x)
    print(f"max |eq| {np.abs(e).max():.2e}")


if __name__ == '__main__':
    main()
