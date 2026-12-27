#!/usr/bin/env python3
"""
A step, or a staircase, taken by the sampling planner alone
(controllers/sampling_planner.py).

The normal controller drives the robot to the stance point in front of a
riser, a drop or a staircase and holds it there; from the instant it would
start its own step, the sampling planner drives the actuators directly
until the robot stands on the far level, and for one more second after
that.

Usage:
    .venv/bin/python tools/sample_step.py [--height 0.10] [--cost track|waypoint|touch|goal|reach]
        [--samples N] [--horizon S] [--replan S] [--model-dt S] [--seed N]
        [--mass-scale K] [--friction MU] [--seeds A-B] [--takeover D]
        [--steps N] [--tread D] [--through] [--pause S] [--view]
        [--no-sync] [-v]

    --height      riser height (m); negative for a drop
    --cost        reach: a goal beyond the edge and a balance term, no path
                  (the MuJoCo MPC way; its own sampler settings, see
                  REACH_SETTINGS).  track / waypoint / touch / goal: the
                  earlier costs built on the stock controller's step plan
    --seeds       run several sampler seeds and print one line each
    --steps       a staircase of N steps (reach cost); with a negative
                  height the robot starts on top and goes down
    --tread       its tread depth (m, default 0.20)
    --through     one goal on the level past the staircase: the robot goes
                  through without stopping.  Without it every tread gets a
                  goal, standing in 2WD for --pause seconds; in tests the
                  robot never got to that stance (it parks astride a step)
    --view        watch the run in the MuJoCo viewer: green ball = the goal,
                  red ball on the ground = the capture point; close the
                  window to end
    --takeover    hand over this far (m) before the edge, still driving,
                  instead of at the stance
    --no-sync     without the left/right corrections on top of the sampler
    --mass-scale, --friction   change the SIMULATED plant only: the planner
                  keeps the nominal model
    --check-model compare a planner rollout with the simulator stepping the
                  same controls, and exit

A run with the reach cost counts if the robot did not fall and ends at
rest on the far level, upright, within 0.25 m of the goal, on one wheel
pair (2WD) or on two (4WD); the line printed says which.

Exit code 0 if every run ended standing on the far level.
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

import run_headless as H                                    # noqa: E402
from robot_state import DriveMode                           # noqa: E402
from terrain import terrain_profile                         # noqa: E402
from controllers.sampling_planner import (                  # noqa: E402
    PlannerModel, PredictiveSampler, ReachCost, SideSync, StepCost,
    TrackCost)
from controllers.step_planner import ExecPhase              # noqa: E402


# The sampler as MuJoCo MPC sets it up for its balancing tasks: a short
# horizon, few knots, few samples, frequent replans.  With a 0.3 s horizon
# the robot often balanced against the riser and never started the climb
# (a staircase: 0 of 10); 0.5 s lets a plan reach the next wheel landing.
# MuJoCo MPC also plans on a coarse time step; here none passed
# --check-model (4 ms is already 1.3 deg of pitch off after 0.3 s), so the
# planner keeps the simulator's.
REACH_SETTINGS = ['mpc.sample_horizon=0.5', 'mpc.sample_knots=3',
                  'mpc.sample_count=32', 'mpc.sample_replan=0.01']


class ViewerClosed(Exception):
    pass


class View:
    """The MuJoCo viewer on a run: camera on the robot, the sampler's goal
    (green) and the capture point on the ground (red), real time at most."""

    def __init__(self, model, data, robot):
        import mujoco.viewer
        self.data, self.robot = data, robot
        self.v = mujoco.viewer.launch_passive(model, data)
        self.v.cam.distance = 1.6
        self.v.cam.azimuth = 120
        self.v.cam.elevation = -15
        self.v.cam.lookat[:] = data.xpos[robot.body_id]
        self.v.opt.geomgroup[3] = 1          # terrain geoms
        self.next = float(data.time)
        self.sim0, self.wall0 = float(data.time), time.perf_counter()

    def frame(self, markers=()):
        """Call every simulation step; draws at 60 frames per simulated s.
        markers: (world position, radius, rgb)."""
        if not self.v.is_running():
            raise ViewerClosed
        t = float(self.data.time)
        if t < self.next:
            return
        self.next = t + 1.0 / 60.0
        scn = self.v.user_scn
        scn.ngeom = 0
        for pos, radius, rgb in markers:
            if scn.ngeom >= scn.maxgeom:
                break
            mujoco.mjv_initGeom(
                scn.geoms[scn.ngeom], type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=np.array([radius, 0.0, 0.0]), pos=np.asarray(pos, float),
                mat=np.eye(3).flatten(),
                rgba=np.array([*rgb, 1.0], dtype=np.float32))
            scn.ngeom += 1
        self.v.cam.lookat[:] = self.data.xpos[self.robot.body_id]
        self.v.sync()
        ahead = (t - self.sim0) - (time.perf_counter() - self.wall0)
        if ahead > 0.0:
            time.sleep(ahead)

    def hold(self):
        """Keep the window until it is closed."""
        while self.v.is_running():
            self.v.sync()
            time.sleep(0.05)
        self.v.close()


def build(args, seed):
    """Scene with a riser, a drop or a staircase; the robot in 2WD in front
    of it (on top of it, to go down)."""
    np.random.seed(seed)
    sets = ['mpc.stair_strategy=planned']
    if args.cost == 'reach':
        sets += REACH_SETTINGS
    sets += list(args.set)
    cfg = H.build_config(dict(controller='mpc', noise=1, flip=1, sets=sets))
    t = cfg.terrain
    t.terrain_type = 'box_stairs'
    t.stair_num_steps = args.steps
    t.stair_step_depth = args.tread
    t.stair_step_height = [abs(args.height), abs(args.height)]
    t.stair_top_length = 2.0
    # One drop: off the far end of the top.  Stairs down: a descent behind
    # a shorter top.
    t.stair_descend = args.height < 0.0 and args.steps > 1
    if t.stair_descend:
        t.stair_top_length = 1.0
    cfg.mpc.sample_tread_pause = args.pause
    cfg.mpc.sample_tread_goals = not args.through
    # The stock controller only has to reach the stance: let it approach
    # any height the planner under test is asked for.
    cfg.mpc.plan_max_height = max(cfg.mpc.plan_max_height, abs(args.height) + 0.005)
    if args.samples:
        cfg.mpc.sample_count = args.samples
    if args.horizon:
        cfg.mpc.sample_horizon = args.horizon
    if args.replan:
        cfg.mpc.sample_replan = args.replan
    if args.model_dt:
        cfg.mpc.sample_model_dt = args.model_dt
    cfg.mpc.sample_cost = args.cost
    spawn_d = 0.0
    if args.height < 0.0:
        spawn_d = (t.stair_start_x + t.stair_num_steps * t.stair_step_depth
                   + t.stair_top_length - 0.6)
    profile = terrain_profile(cfg)
    trip = math.pi / 3
    with H.Quiet():
        model, data, robot = H.make_robot(
            cfg, triplet=trip, spawn_d=spawn_d,
            spawn_z=H.ground_at(profile, spawn_d),
            friction=args.friction, mass_scale=args.mass_scale)
        robot.drive_mode = DriveMode.TWO_WD
        robot.triplet_base_angle = trip
        robot.triplet_ctrl_L.drive_mode = robot.drive_mode
        robot.triplet_ctrl_R.drive_mode = robot.drive_mode
    return cfg, model, data, robot, profile, spawn_d


def to_stance(cfg, model, data, robot, speed=0.4, limit=20.0, d_handover=None,
              view=None):
    """Run the stock controller until it would start its step, or, with
    d_handover, only until the hub passes that position (still driving)."""
    ctrl = robot.controller
    dt = cfg.sim.timestep
    for i in range(int(limit / dt)):
        tt = i * dt
        if abs(tt - 1.0) < dt / 2:
            ctrl.set_velocity_command(speed)
        with H.Quiet():
            robot.update(tt, dt)
        if d_handover is not None:
            if -float(data.qpos[0]) >= d_handover:
                return tt
        elif ctrl.executor.phase == ExecPhase.SWEEP:
            return tt
        mujoco.mj_step(model, data)
        if view is not None:
            view.frame()
        if robot.check_fallen() or ctrl.fallen:
            return None
    return None


def run(args, seed):
    cfg, model, data, robot, profile, spawn_d = build(args, seed)
    d_handover = None
    if args.takeover:
        edge = min(a0 for (a0, _), (a1, _) in zip(profile[:-1], profile[1:])
                   if a1 - a0 < 1e-9 and a0 > spawn_d)
        d_handover = edge - args.takeover
    view = View(model, data, robot) if args.view else None
    try:
        return _run(args, seed, cfg, model, data, robot, profile, spawn_d,
                    d_handover, view)
    except ViewerClosed:
        return dict(ok=False, why='the viewer was closed')


def _run(args, seed, cfg, model, data, robot, profile, spawn_d, d_handover,
         view):
    t_stance = to_stance(cfg, model, data, robot, d_handover=d_handover,
                         view=view)
    if t_stance is None:
        return dict(ok=False, why='the stance was not reached', view=view)
    if view is not None:
        print(f"t={t_stance:.1f} s: the sampler takes over", flush=True)
    pm = PlannerModel(cfg, cfg.mpc.sample_model_dt or None)
    sampler = PredictiveSampler(pm, cfg, seed=seed)
    sync = SideSync(pm, cfg) if args.sync else None
    state = np.zeros(pm.nstate)

    def read_state():
        mujoco.mj_getState(model, data, state, pm.spec)
        return state

    d_goal = None
    if cfg.mpc.sample_cost == 'reach':
        # Goal and balance only: nothing of the stock controller's plan.
        cost = ReachCost(pm, cfg, read_state())
        last = cost.goals[-1]
        h = last.level - H.ground_at(profile, float(pm.features(state)['d']))
        z_done, d_goal = last.z, last.d
    else:
        plan = robot.controller.executor.plan
        geo = plan.geometry
        h = geo.h
        if cfg.mpc.sample_cost == 'track':
            cost = TrackCost(pm, cfg, plan, read_state())
            # Start from the plan's own torques.
            sampler.P = cost.feedforward(sampler.tau)
            sampler.t0 = float(data.time)
        else:
            cost = StepCost(pm, cfg, h, plan.phases[0].theta_end,
                            plan.phases[1].theta_end, geo.lam_touch,
                            geo.wheel_dx, read_state(), kind=cfg.mpc.sample_cost)
        z_done = float(cost.ref[-1, 3]) if cfg.mpc.sample_cost == 'track' \
            else cost.waypoints[-1].z
    dt = cfg.sim.timestep
    replan = cfg.mpc.sample_replan
    t0 = float(data.time)
    next_plan = t0
    first = True
    tilt = 0.0
    t_done = None
    marks = []                      # (time, waypoint) as each one is reached
    t_goal = t0                     # when the cost last moved on
    fell = False
    wall0 = time.perf_counter()
    log = []
    while True:
        t = float(data.time)
        if t >= next_plan - 1e-9:
            s = read_state()
            idx, name_before = cost.index, cost.name
            cost.advance(s, replan)
            if cost.index != idx:
                marks.append((t - t0, name_before))
                t_goal = t
                if view is not None:
                    print(f"t={t:.1f} s: {name_before} reached, next "
                          f"{cost.name}", flush=True)
            # The first plan starts from nothing: let it converge.
            sampler.plan(t, s, cost, iterations=20 if first else 1)
            first = False
            next_plan += replan
            if t_done is None and cost.done:
                t_done = t - t0
                marks.append((t_done, 'DONE'))
        u = sampler.action(t)
        data.ctrl[:] = pm.controls(u)
        if sync is not None:
            data.ctrl[:] += sync.controls(read_state(), dt)
            np.clip(data.ctrl, model.actuator_ctrlrange[:, 0],
                    model.actuator_ctrlrange[:, 1], out=data.ctrl)
        mujoco.mj_step(model, data)
        f = pm.features(read_state())
        tilt = max(tilt, abs(float(f['theta'])))
        if view is not None:
            marks_3d = []
            if d_goal is not None:
                b = pm.balance(f, cfg.mpc.sample_fall_time)
                cap = float(b['com'] + cfg.mpc.sample_fall_time * b['com_dot'])
                marks_3d = [((-cost.d_goal, 0.0, cost.z_goal), 0.02, (0.1, 0.8, 0.2)),
                            ((-cap, 0.0, float(pm.ground(cap)) + 0.01), 0.012,
                             (0.9, 0.15, 0.1))]
            view.frame(marks_3d)
        if args.verbose and int(round((t - t0) / dt)) % 50 == 0:
            b = pm.balance(f, cfg.mpc.sample_fall_time)
            log.append((t - t0, cost.name, float(f['d']), float(f['z']),
                        math.degrees(float(f['theta'])),
                        math.degrees(float(f['c'])), u[0], u[1],
                        sampler.best_cost, float(b['com']), float(b['lo']),
                        float(b['hi'])))
        if abs(float(f['theta'])) > 1.3:
            fell = True
            break
        if t_done is not None and (t - t0) - t_done > 1.0:
            break
        if args.until and cost.name == args.until.upper():
            break
        # Each goal has `sample_timeout` to be reached.
        if t - t_goal > (cfg.mpc.sample_timeout
                         * getattr(getattr(cost, 'goal', None), 'steps', 1) + 1.0):
            break
    wall = time.perf_counter() - wall0
    s_end = read_state()
    apart = math.degrees(sync.apart if sync is not None
                         else abs(s_end[pm.i_phi[0]] - s_end[pm.i_phi[1]]))
    f = pm.features(read_state())
    d_final = float(f['d'])
    z_goal = H.ground_at(profile, spawn_d) + h
    stance = cost.stance(f, cost.goals[-1]) if d_goal is not None else None
    standing = (not fell and t_done is not None
                and abs(H.ground_at(profile, d_final) - z_goal) < 0.01
                and abs(float(f['theta'])) < 0.2
                and (stance is not None if d_goal is not None
                     else abs(float(f['z']) - z_done) < 0.02)
                and (d_goal is None or abs(d_final - d_goal) < 0.25))
    sim_time = float(data.time) - t0
    sampler.close()
    if args.until:
        # Only the phases before `until` were asked for.
        reached = cost.name == args.until.upper() and not fell
        return dict(ok=reached, fell=fell, t_done=sim_time if reached else None,
                    tilt=math.degrees(tilt), marks=marks,
                    plan_ms=sampler.total_ms / max(sampler.plans, 1),
                    rtf=wall / max(sim_time, 1e-9), h=h, log=log, apart=apart,
                    view=view,
                    why='' if reached else ('fell' if fell else 'not reached'))
    if stance:
        marks.append((sim_time, 'ends in ' + stance))
    return dict(ok=standing, fell=fell, t_done=t_done, tilt=math.degrees(tilt),
                marks=marks, plan_ms=sampler.total_ms / max(sampler.plans, 1),
                rtf=wall / max(sim_time, 1e-9), h=h, log=log, apart=apart,
                view=view,
                why='' if standing else (
                    'fell' if fell else
                    f'stopped before {cost.name}' if t_done is None
                    and getattr(args, 'steps', 1) > 1
                    else 'not finished' if t_done is None
                    else 'not standing on the far level'))


def check_model(args):
    """Planner rollout against the simulator stepping the same controls."""
    cfg, model, data, robot, _, _ = build(args, 0)
    to_stance(cfg, model, data, robot)
    pm = PlannerModel(cfg)
    n = int(round(0.5 / pm.dt))
    rng = np.random.default_rng(0)
    u = rng.uniform(-0.3, 0.3, (n, 2))
    ctrl = pm.controls(u)
    s0 = np.zeros(pm.nstate)
    mujoco.mj_getState(model, data, s0, pm.spec)
    from mujoco import rollout
    states, _ = rollout.rollout(pm.model, mujoco.MjData(pm.model), s0[None], ctrl[None])
    s = np.zeros(pm.nstate)
    for k in range(n):
        data.ctrl[:] = ctrl[k]
        mujoco.mj_step(model, data)
    mujoco.mj_getState(model, data, s, pm.spec)
    err = float(np.abs(states[0, -1, 1:] - s[1:]).max())
    print(f"planner rollout against the simulator over 0.5 s of the same "
          f"random controls: largest state difference {err:.2e}")
    ok = err < 1e-6

    # Coarser planner steps: 0.3 s of sampler-like controls (three knots)
    # from the stance, against the simulator's own step.
    def drift(dt_plan, trials=6):
        pmc = PlannerModel(cfg, dt_plan)
        nc, nf = int(round(0.3 / dt_plan)), int(round(0.3 / pm.dt))
        worst = np.zeros(3)
        r2 = np.random.default_rng(1)
        for _ in range(trials):
            knots = r2.normal(0.0, [0.3, 1.2], (3, 2))
            def u_at(tt):
                return np.stack([np.interp(tt, [0.0, 0.15, 0.3], knots[:, k])
                                 for k in range(2)], axis=-1)
            uc = pmc.controls(u_at(np.arange(nc) * dt_plan))
            uf = pm.controls(u_at(np.arange(nf) * pm.dt))
            a, _ = rollout.rollout(pmc.model, mujoco.MjData(pmc.model), s0[None], uc[None])
            b, _ = rollout.rollout(pm.model, mujoco.MjData(pm.model), s0[None], uf[None])
            fa, fb = pmc.features(a[0, -1]), pm.features(b[0, -1])
            worst = np.maximum(worst, [abs(fa['d'] - fb['d']), abs(fa['z'] - fb['z']),
                                       abs(fa['theta'] - fb['theta'])])
        return worst

    # (The implicit integrators give the same numbers: the model has no
    # joint damping.)
    for dt_plan in (0.004, 0.006, 0.010, 0.015):
        w = drift(dt_plan)
        good = max(w[0], w[1]) < 0.005 and w[2] < math.radians(1.0)
        print(f"planner step {dt_plan * 1e3:4.0f} ms: after 0.3 s the hub "
              f"is off by {max(w[0], w[1]) * 1e3:.1f} mm and the pitch by "
              f"{math.degrees(w[2]):.2f} deg  {'ok' if good else 'too far'}")

    # Geometry of the balance term against MuJoCo's own positions, at ten
    # states of a step taken by the stock controller.
    def bid(n):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
    tt = float(data.time)
    dts = cfg.sim.timestep
    e_w = e_c = e_v = 0.0
    st = np.zeros(pm.nstate)
    for k in range(10):
        for _ in range(int(0.5 / dts)):
            with H.Quiet():
                robot.update(tt, dts)
            mujoco.mj_step(model, data)
            tt += dts
        mujoco.mj_forward(model, data)
        mujoco.mj_subtreeVel(model, data)
        mujoco.mj_getState(model, data, st, pm.spec)
        bal = pm.balance(pm.features(st), 0.2)
        for j in (1, 2, 3):
            xl, xr = data.xpos[bid(f'l_wheel_{j}')], data.xpos[bid(f'r_wheel_{j}')]
            ref = np.array([-0.5 * (xl[0] + xr[0]), 0.5 * (xl[2] + xr[2])])
            e_w = max(e_w, float(np.abs(bal['wheels'][j - 1] - ref).max()))
        e_c = max(e_c, abs(float(bal['com']) + data.subtree_com[pm.body_id][0]))
        e_v = max(e_v, abs(float(bal['com_dot']) + data.subtree_linvel[pm.body_id][0]))
    print(f"balance geometry over a step by the stock controller: wheel "
          f"centres within {e_w * 1e3:.2f} mm, centre of mass within "
          f"{e_c * 1e3:.2f} mm, its speed within {e_v * 1e3:.1f} mm/s")
    return ok and e_w < 0.002 and e_c < 0.002 and e_v < 0.01


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--height', type=float, default=0.10)
    ap.add_argument('--cost', choices=('track', 'waypoint', 'touch', 'goal',
                                       'reach'), default='track')
    ap.add_argument('--steps', type=int, default=1,
                    help='number of steps: more than one makes a staircase '
                         '(reach cost)')
    ap.add_argument('--tread', type=float, default=0.20,
                    help='tread depth of a staircase (m)')
    ap.add_argument('--pause', type=float, default=0.5,
                    help='s at rest in 2WD on each tread before going on '
                         '(0: no stop)')
    ap.add_argument('--through', action='store_true',
                    help='no goals on the treads: one goal on the level past '
                         'the staircase, no stop on the way')
    ap.add_argument('--view', action='store_true',
                    help='show the run in the MuJoCo viewer (one seed)')
    ap.add_argument('--samples', type=int, default=0)
    ap.add_argument('--horizon', type=float, default=0.0)
    ap.add_argument('--replan', type=float, default=0.0)
    ap.add_argument('--model-dt', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seeds', default=None, help='e.g. 0-9')
    ap.add_argument('--mass-scale', type=float, default=1.0)
    ap.add_argument('--friction', type=float, default=None)
    ap.add_argument('--set', action='append', default=[],
                    help='config override, e.g. --set mpc.sample_w_pos=50')
    ap.add_argument('--no-sync', dest='sync', action='store_false',
                    help='leave out the left/right corrections (yaw PI and '
                         'hub difference PD) that run on top of the sampler')
    ap.add_argument('--takeover', type=float, default=0.0,
                    help='hand over to the sampler when the hub is this far '
                         '(m) before the edge, still driving, instead of at '
                         'the stance (reach cost)')
    ap.add_argument('--check-model', action='store_true')
    ap.add_argument('--until', default=None,
                    help="stop when this phase begins (track cost: 'rise' "
                         "measures the sweep and the weight transfer only)")
    ap.add_argument('-v', '--verbose', action='store_true')
    args = ap.parse_args()

    if args.check_model:
        sys.exit(0 if check_model(args) else 1)

    if args.steps > 1 and args.cost != 'reach':
        ap.error('a staircase (--steps) needs --cost reach')
    seeds = [args.seed]
    if args.seeds and not args.view:
        a, b = args.seeds.split('-')
        seeds = list(range(int(a), int(b) + 1))
    ok_all = True
    n_ok = 0
    for seed in seeds:
        r = run(args, seed)
        ok_all &= r['ok']
        n_ok += r['ok']
        view = r.get('view')
        if 'h' not in r:
            print(f"seed {seed}: {r['why']}")
            if view is not None:
                view.hold()
            continue
        for row in r['log']:
            print("  t=%5.2f %-8s d=%.3f z=%.3f pitch=%+6.1f c=%+7.1f "
                  "u_d=%+5.2f u_t=%+5.2f cost=%.3f com=%.3f support=%.3f..%.3f"
                  % row)
        what = 'riser' if r['h'] > 0 else 'drop'
        size = f"{abs(r['h']) * 100:.0f} cm"
        if args.steps > 1:
            what = 'stairs ' + ('up' if r['h'] > 0 else 'down')
            size = f"{args.steps} x {abs(args.height) * 100:.0f} cm"
        marks = ', '.join(f"{name} {t:.1f} s" for t, name in r['marks'])
        print(f"seed {seed}: {what} {size}  "
              f"{'OK  ' if r['ok'] else 'FAIL'} "
              f"{('step ' if args.steps == 1 else 'all in ') + format(r['t_done'], '.1f') + ' s' if r['t_done'] else r['why']}"
              f"  worst tilt {r['tilt']:.0f} deg  [{marks}]  "
              f"sides {r['apart']:.0f} deg apart  "
              f"plan {r['plan_ms']:.0f} ms, {r['rtf']:.0f}x slower than real time"
              + ('' if r['ok'] or not r['t_done'] else f"  ({r['why']})"),
              flush=True)
        if view is not None:
            view.hold()
    if len(seeds) > 1:
        print(f"{n_ok} of {len(seeds)} ended standing on the far level")
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
