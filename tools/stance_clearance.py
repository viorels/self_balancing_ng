#!/usr/bin/env python3
"""
Map where the triplet's collision mesh hits a stair edge.

A two-contact stance across a riser (rear wheel on the lower tread, front
wheel on the upper one) puts the arm between the rear wheel and the hub
close to the riser's top corner.  This scans riser height h and the front
wheel's distance in from the edge g', places the stance in MuJoCo and
reports whether the triplet mesh penetrates the step.  It then fits the
arm's effective half-width w so that

    collision  <=>  distance(corner, segment rear wheel -> hub) < w

which is the constraint the step trajectory library enforces.

Run from the repository root:
    .venv/bin/python tools/stance_clearance.py
"""

import math
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_config                       # noqa: E402
from controllers.mpc_plant import PlanarPlant, PlantParams  # noqa: E402
from validate_mpc_plant import load_on_stairs         # noqa: E402


def seg_dist(a, b, c):
    """Distance from point c to segment ab (2-D)."""
    ab = b - a
    t = float(np.clip(np.dot(c - a, ab) / np.dot(ab, ab), 0.0, 1.0))
    return float(np.linalg.norm(a + t * ab - c))


def main():
    cfg = load_config()
    cfg.imu.add_sensor_noise = False
    p = PlantParams.from_config(cfg)
    wall_x = -0.5
    heights = [0.05, 0.07, 0.08, 0.10, 0.13, 0.15, 0.17]
    offsets = np.arange(0.0, 0.16, 0.01)
    print("Triplet mesh vs riser corner, two-contact stance (x = collision):")
    print("  h\\g'  " + ' '.join(f"{g * 100:4.0f}" for g in offsets) + "   cm in from the edge")
    boundary = []
    for h in heights:
        beta = p.stance_angle(h)
        d_rear, d_front = p.support_arms(beta)
        row = []
        for g in offsets:
            front_x = wall_x - g                     # front wheel centre
            hub_x = front_x + d_front
            hub_z = p.r + p.d_4wd * math.sin(beta) + p.z_w4 * math.cos(beta) + 0.001
            model, data, robot = load_on_stairs(cfg, h, hub_x, hub_z,
                                                pitch=0.0, triplet=beta)
            hit = False
            for c in data.contact[:data.ncon]:
                names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                           model.geom_bodyid[c.geom1]),
                         mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                           model.geom_bodyid[c.geom2])}
                if c.dist < 0.0 and names & {'l_triplet', 'r_triplet', 'c_body'}:
                    hit = True
            row.append(hit)
            # corner -> arm distance in the (x backward, z) plane
            rear = np.array([hub_x + d_rear, p.r])
            hub = np.array([hub_x, hub_z])
            corner = np.array([wall_x, h])
            boundary.append((h, g, hit, seg_dist(rear, hub, corner)))
        print(f"  {h:.2f}  " + ' '.join('   x' if hit else '   .' for hit in row))
    # Effective arm half-width: largest clear distance among collisions vs
    # smallest distance among clear placements.
    hit_d = [d for _, _, hit, d in boundary if hit]
    clear_d = [d for _, _, hit, d in boundary if not hit]
    print(f"\n  corner-to-arm distance: collisions up to {max(hit_d) * 100:.1f} cm, "
          f"clear placements down to {min(clear_d) * 100:.1f} cm")
    print(f"  => arm half-width w ~ {0.5 * (max(hit_d) + min(clear_d)) * 100:.1f} cm")


if __name__ == '__main__':
    main()
