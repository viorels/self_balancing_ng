#!/usr/bin/env python3
"""
Checks of the iLQG polish (controllers/ilqg.py) at one state of a run.

The sampling controller with `mpc.sample_refine=ilqg` drives a scenario
for `--t` seconds; at the state reached, from the plan carried there:

  cost     the residuals iLQG differentiates add up to the state terms a
           rollout is scored with;
  model    a rollout from a slightly moved state with slightly moved
           setpoints, against what the linearised stage model predicts
           (relative error of the change in the stage-boundary states; the
           state is moved by 1e-7 only, the wheel contacts being stiff);
  descent  `--iters` iLQG steps in a row from the sampler's plan: the cost
           after each, the step size taken, the regularisation.

Usage:
    .venv/bin/python tools/check_ilqg.py [--scenario balance2] [--mode 2wd]
        [--t 2.0] [--speed 0.0] [--iters 6] [--seed 0] [--set ...]

Exit code 0 if the residuals match, the model predicts the change within
20 % and no step raised the cost.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_headless as H                                    # noqa: E402
from robot_state import DriveMode                           # noqa: E402


def reach(cfg, scenario, mode, t_end, speed):
    """Drive the scenario for t_end seconds; returns the controller, the
    state it is in and the simulated time."""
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
    dt = cfg.sim.timestep
    for i in range(int(round(t_end / dt))):
        t = i * dt
        if speed and abs(t - 1.0) < 0.5 * dt:
            ctrl.set_velocity_command(speed)
        robot.update(t, dt)
        mujoco.mj_step(model, data)
    state = np.zeros(ctrl.pm.nstate)
    mujoco.mj_getState(model, data, state, ctrl.pm.spec)
    return ctrl, state, float(data.time)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--scenario', default='balance2')
    ap.add_argument('--mode', default='2wd')
    ap.add_argument('--t', type=float, default=2.0)
    ap.add_argument('--speed', type=float, default=0.0)
    ap.add_argument('--iters', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--set', action='append', default=[])
    args = ap.parse_args()

    np.random.seed(args.seed)
    cfg = H.build_config(dict(
        controller='sampling', noise=1, flip=1, seed=args.seed,
        # The polish is not built for the split's third input.
        sets=['mpc.sample_refine=ilqg', 'mpc.sample_split=false']
        + list(args.set)))
    with H.Quiet():
        ctrl, state, t = reach(cfg, args.scenario, args.mode, args.t,
                               args.speed)
    sp, cost, pm = ctrl.sampler, ctrl.cost, ctrl.pm
    il, k, S = sp.ilqg, sp.servo.steps, sp.S
    f = pm.features(state)
    print(f"state at {t:.2f} s: d {float(f['d']):.3f} m, pitch "
          f"{math.degrees(float(f['theta'])):.1f} deg, speed "
          f"{float(f['d_dot']):.2f} m/s; sampler's sources so far "
          f"(kept, noise, fixed, iLQG): {sp.src_count.tolist()}")
    ok = True

    # The plan carried, rolled out.
    A = sp.A.copy()
    states, u = sp.roll(state, np.repeat(A[None], k, axis=1))
    c0 = float(cost(states, u)[0])

    # 1. Residuals against the scored terms.
    terms, _ = cost.terms(states, u)
    scored = sum(v for name, v in terms.items() if name != 'effort')[0]
    tau = (np.arange(states.shape[1]) + 1.0) * pm.dt
    r = cost.residuals(states[0], tau)
    mine = np.zeros(len(tau))
    for i, (w, p) in enumerate(cost.norms()):
        mine += w * (r[:, i] ** 2 if p is None
                     else np.sqrt(r[:, i] ** 2 + p * p) - p)
    err = float(np.abs(mine - scored).max())
    ok &= err < 1e-9
    print(f'cost     largest difference residuals - terms: {err:.2e}')

    # 2. The linearised stage model against a moved rollout.
    xb, _, Fx, Fa, *_ = il.linearise(state, A, states[0], u[0], cost)
    nx = il.tan.nx
    Fx, Fa = Fx[:, :nx, :nx], Fa[:, :nx]
    rng = np.random.default_rng(1)
    worst = 0.0
    for trial in range(4):
        dx0 = 1e-7 * rng.standard_normal(il.tan.nx)
        da = 1e-3 * rng.standard_normal((S, 2)) * sp.sigma
        if trial == 0:
            da[:] = 0.0
        if trial == 1:
            dx0[:] = 0.0
        moved = state.copy()
        q = state[1:1 + pm.model.nq].copy()
        mujoco.mj_integratePos(pm.model, q, dx0[:pm.model.nv], 1.0)
        moved[1:1 + pm.model.nq] = q
        moved[1 + pm.model.nq:] += dx0[pm.model.nv:]
        st2, _ = sp.roll(moved, np.repeat((A + da)[None], k, axis=1))
        xb2 = np.vstack([moved[None], st2[0][k - 1::k]])
        actual = il.tan.diff(xb2, xb)
        pred = np.empty_like(actual)
        pred[0] = dx0
        for i in range(S):
            pred[i + 1] = Fx[i] @ pred[i] + Fa[i] @ da[i]
        # Over the first quarter of the horizon: errors compound later.
        n4 = S // 4
        rel = np.linalg.norm(actual[1:n4] - pred[1:n4]) \
            / max(np.linalg.norm(actual[1:n4]), 1e-12)
        worst = max(worst, rel)
        what = ('state only', 'setpoints only', 'both', 'both')[trial]
        print(f'model    {what:15s} relative error over {n4} stages: '
              f'{rel:.3f}   (whole horizon: '
              f'{np.linalg.norm(actual - pred) / np.linalg.norm(actual):.3f})')
    ok &= worst < 0.2

    # 3. Steps in a row.
    print(f'descent  plan carried: cost {c0:.4f}')
    xs, us, cur = states[0], u[0], c0
    for it in range(args.iters):
        used, st, uu, cc = il.step(state, A, xs, us, cost)
        j = int(np.argmin(cc))
        line = ' '.join(f'{c:.4f}' for c in cc)
        if cc[j] < cur:
            il.adapt(float(il.tried[j]))
            A, xs, us, cur = used[j], st[j], uu[j], float(cc[j])
            took = f"step {il.tried[j]:g} " + \
                ('with gains' if j < len(il.alphas) else 'open loop')
        else:
            il.adapt(None)
            took = 'none'
        print(f'descent  {it + 1}: line search [{line}]  took {took}, '
              f'cost {cur:.4f}, mu now {il.mu:g}, {il.last_ms:.0f} ms')
    ok &= cur <= c0 + 1e-12
    # The sampler alone from the same plan, for scale.
    st = sp.get_state()
    best = []
    for m in range(4):
        sp.set_state(st)
        sp.refine_iters = 0
        sp.rng = np.random.default_rng(100 + m)
        best.append(sp.plan(t, state, cost, iterations=args.iters))
    print(f'descent  the sampler alone, {args.iters} rounds from the same '
          f'plan, 4 seeds: ' + ' '.join(f'{b:.4f}' for b in best))
    sp.close()
    print('OK' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
