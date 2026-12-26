#!/usr/bin/env python3
"""
Validate the planar MPC plant model against MuJoCo (headless).

Checks, in order:
  1. Sign conventions: which way the simulator's pitch and hub joint angle
     tilt the body / move the wheels relative to the driving direction.
  2. Instantaneous accelerations for unit inputs and small displacements in
     4WD and 2WD, compared with the linearised model.
  3. The terrain-aware model (controllers/hybrid_plant.py):
     a. it reproduces the flat-ground model above (same equations);
     b. accelerations and contact forces against MuJoCo in every contact
        mode: rolling on the flat and on a ramp, 4WD on the flat and on a
        ramp, the oblique stance on two treads, a wheel jammed under a
        riser, and double support at a riser.

Run from the repository root:
    .venv/bin/python tools/validate_mpc_plant.py [--hybrid-only] [-v]
Exit code 1 if a terrain-model case is outside its tolerance.
"""

import math
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config                       # noqa: E402
from controllers.mpc_plant import (                   # noqa: E402
    ContactMode, PITCH_SIGN, PlanarPlant, PlantParams, leg_angle,
)
from controllers.hybrid_plant import (                # noqa: E402
    HybridPlant, Segment, WHEEL_OFFSET,
)
from robot import TribotBalanceBot, _euler_to_mj_quat  # noqa: E402
from terrain import post_load_terrain                 # noqa: E402
from tribot_sim import _build_scene_xml               # noqa: E402


class _Quiet:
    """Silence the robot's constructor chatter."""
    def __enter__(self):
        self._stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')
        return self

    def __exit__(self, *exc):
        sys.stdout.close()
        sys.stdout = self._stdout
        return False


def load(config, pitch=0.0, triplet=0.0):
    with _Quiet():
        return _load(config, pitch, triplet)


def _load(config, pitch=0.0, triplet=0.0):
    script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    xml = _build_scene_xml(os.path.join(script_dir, config.sim.mjcf_path), config)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    config.sim.initial_triplet_angle = triplet
    data.qpos[3:7] = _euler_to_mj_quat(0, pitch, 0)
    mujoco.mj_forward(model, data)
    post_load_terrain(model, config)
    robot = TribotBalanceBot(model, data, config)
    return model, data, robot


def settle(model, data, robot, steps=250):
    """Let the contacts settle while pinning every DOF except vertical."""
    qpos0 = data.qpos.copy()
    keep = [2]  # z of the free joint
    for _ in range(steps):
        mujoco.mj_step(model, data)
        for i in range(model.nq):
            if i not in keep and i != 2:
                pass
        # Reset everything but z (qpos index 2) and its velocity (qvel 2)
        z, vz = data.qpos[2], data.qvel[2]
        data.qpos[:] = qpos0
        data.qvel[:] = 0.0
        data.qpos[2] = z
        data.qvel[2] = vz
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def apply(robot, u_d, u_t):
    """Apply total torques with the same convention as TribotBalanceBot.update."""
    data = robot.data
    data.ctrl[:] = 0.0
    for wheel_acts, trip_act in ((robot.act_l_wheels, robot.act_l_triplet),
                                 (robot.act_r_wheels, robot.act_r_triplet)):
        motor = u_d / 2.0
        data.ctrl[trip_act] = -motor + u_t / 2.0
        for wa in wheel_acts:
            data.ctrl[wa] = -motor / 3.0


def measure(model, data, robot, u_d, u_t, dt_window=0.01):
    """Return (hub_fwd_ddot, theta_ddot, lam_ddot) from a short torque window."""
    apply(robot, u_d, u_t)
    def state():
        _, prate = robot._get_true_state()
        phid = 0.5 * (data.qvel[robot._qvel_addr[robot.l_triplet_jnt]]
                      + data.qvel[robot._qvel_addr[robot.r_triplet_jnt]])
        theta_d = PITCH_SIGN * prate
        # Hub (body origin) forward velocity; forward = world -X at yaw 0.
        hub_fwd = -float(data.qvel[0])
        # lam = theta - phi + const  ->  lam_dot = theta_dot - phi_dot
        lam_d = theta_d - phid
        return np.array([hub_fwd, theta_d, lam_d])
    v0 = state()
    n = int(round(dt_window / model.opt.timestep))
    for _ in range(n):
        mujoco.mj_step(model, data)
    v1 = state()
    return (v1 - v0) / dt_window


def model_accel(plant, mode, lam0, theta0, u_d, u_t, dlam=0.0, dtheta=0.0):
    """Model (hub_fwd_ddot, theta_ddot, lam_ddot) at the given state/input."""
    A, B, c = plant.linearize(mode, lam0, theta0)
    z = np.zeros(6)
    z[2] = theta0 + dtheta
    z[4] = lam0 + dlam
    zd = A @ z + B @ np.array([u_d, u_t]) + c
    hub_ddot = zd[1]
    if mode == ContactMode.SINGLE_CONTACT:
        hub_ddot += plant.p.R * math.cos(lam0 + dlam) * zd[5]
    return np.array([hub_ddot, zd[3], zd[5]])


# ============================================================================
# Terrain-aware model (controllers/hybrid_plant.py) against MuJoCo
# ============================================================================

# Planar wheel index (hybrid_plant.WHEEL_OFFSET) -> MJCF wheel body suffix.
_WHEEL_BODY = {0: 'wheel_2', 1: 'wheel_1', 2: 'wheel_3'}


def place(model, data, robot, q):
    """Put the simulator in floating-base planar pose q = [x, z, psi, theta, W]."""
    x, z, psi, theta, W = q
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.qpos[0] = -x                       # forward is world -X
    data.qpos[2] = z
    data.qpos[3:7] = _euler_to_mj_quat(0, PITCH_SIGN * theta, 0)
    for jnt in (robot.l_triplet_jnt, robot.r_triplet_jnt):
        data.qpos[robot._qpos_addr[jnt]] = psi + theta
    for jnt in robot.l_wheel_jnts + robot.r_wheel_jnts:
        data.qpos[robot._qpos_addr[jnt]] = -W - psi
    mujoco.mj_forward(model, data)


def read_planar(data, robot):
    """Simulator state -> floating-base planar (q, v)."""
    pitch, pitch_rate = robot._get_true_state()
    theta, theta_d = PITCH_SIGN * pitch, PITCH_SIGN * pitch_rate
    phi = 0.5 * (data.qpos[robot._qpos_addr[robot.l_triplet_jnt]]
                 + data.qpos[robot._qpos_addr[robot.r_triplet_jnt]])
    phi_d = 0.5 * (data.qvel[robot._qvel_addr[robot.l_triplet_jnt]]
                   + data.qvel[robot._qvel_addr[robot.r_triplet_jnt]])
    jw = np.mean([data.qpos[robot._qpos_addr[j]]
                  for j in robot.l_wheel_jnts + robot.r_wheel_jnts])
    jw_d = np.mean([data.qvel[robot._qvel_addr[j]]
                    for j in robot.l_wheel_jnts + robot.r_wheel_jnts])
    psi, psi_d = phi - theta, phi_d - theta_d
    q = np.array([-data.qpos[0], data.qpos[2], psi, theta, -(psi + jw)])
    v = np.array([-data.qvel[0], data.qvel[2], psi_d, theta_d, -(psi_d + jw_d)])
    return q, v


def planar_to_z(hp, mode, seg, q, v):
    """Floating-base (q, v) -> tracking state z of a mode (primary wheel i)."""
    lam = -(q[2] + WHEEL_OFFSET[mode.i])
    lam = (lam + math.pi) % (2.0 * math.pi) - math.pi
    s = s_d = 0.0
    if mode.kind in ('S', 'D'):
        c = hp.wheel_centres(q)[:, mode.i]
        s = float(seg.t @ (c - np.array([seg.x0, seg.z0])))
        s_d = hp.p.r * v[4]
    z = np.array([s, s_d, q[3], v[3], lam, -v[2]])
    for k in mode.locked:
        z[2 * k + 1] = 0.0
    return z


def quasi_settle(model, data, steps=200):
    """Let the soft contacts take the load without building up motion."""
    for _ in range(steps):
        mujoco.mj_step(model, data)
        data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def wheel_contact_forces(model, data):
    """
    Planar contact forces on the wheels from the terrain, both sides summed:
    {planar wheel index: [(force (f, z), normal (f, z)), ...]}.
    """
    out = {0: [], 1: [], 2: []}
    f6 = np.zeros(6)
    for k in range(data.ncon):
        con = data.contact[k]
        hit = None
        for geom, other, sign in ((con.geom2, con.geom1, +1.0),
                                  (con.geom1, con.geom2, -1.0)):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                     model.geom_bodyid[geom]) or ''
            if 'wheel' in name and model.geom_group[other] == 3:
                hit = (name, sign)
        if hit is None:
            continue
        mujoco.mj_contactForce(model, data, k, f6)
        frame = con.frame.reshape(3, 3)
        fw = hit[1] * (frame.T @ f6[:3])          # world force on the wheel
        nw = hit[1] * frame[0]                    # normal, terrain -> wheel
        idx = next(i for i, sfx in _WHEEL_BODY.items() if hit[0].endswith(sfx))
        out[idx].append((np.array([-fw[0], fw[2]]), np.array([-nw[0], nw[2]])))
    return out


def sim_forces(mode, seg, seg_j, contacts):
    """MuJoCo contact forces in the layout of Mode.forces."""
    def total(i):
        return sum((f for f, _ in contacts[i]), np.zeros(2))

    def tangential(i):
        # t is n rotated by -90 deg: (n_z, -n_x)
        return sum(float(np.array([n[1], -n[0]]) @ f) for f, n in contacts[i])
    Fi = total(mode.i)
    if mode.kind in ('S', 'D'):
        out = [float(seg.n @ Fi), float(seg.t @ Fi)]
        if mode.kind == 'D':
            Fj = total(mode.j)
            out[1] += float(seg_j.t @ Fj)          # model books all of T on wheel i
            out.append(float(seg_j.n @ Fj))
    else:
        out = [Fi[0], Fi[1], -HP_R * tangential(mode.i)]
        if mode.kind == 'PD':
            # Belt-coupled: friction on the second wheel also holds the
            # spin, and its horizontal part adds to the resultant.
            Fj = total(mode.j)
            Tj = float(seg_j.t @ Fj)
            out[0] += Tj * seg_j.t[0]
            out[1] += Tj * seg_j.t[1]
            out[2] -= HP_R * Tj
            out.append(float(seg_j.n @ Fj))
    return np.array(out)


HP_R = 0.0   # wheel radius, set in validate_hybrid
# Accelerations below this are compared in absolute terms: near an
# equilibrium a relative error says nothing (1 Nm of hub torque gives
# several tens of rad/s2).
ACC_FLOOR = 5.0


def run_case(cfg, hp, mode, par, seg, seg_j, z0, u, preload=0.03, window=0.03,
             mass_scale=1.0):
    """
    Place the robot in a contact mode, apply constant torques, settle the
    contacts under that load, run freely for `preload` seconds, then
    compare the mean accelerations of (s, theta, lam) and the mean contact
    forces over the next `window` seconds with the model started from the
    simulator's state at the beginning of that window.

    The preload matters: MuJoCo's contacts are soft, so right after a torque
    step the wheel creeps a little on the ground until the friction force
    has built up, and that transient is not part of the rigid model.
    Returns (acc_sim, acc_model, f_sim, f_model, slip) with slip the wheel's
    rim speed relative to the ground at the end (m/s).

    `mass_scale` scales the SIMULATED body mass and inertia only; the model
    follows through hp.kappa (set by the caller).
    """
    model, data, robot = load(cfg)
    if mass_scale != 1.0:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'c_body')
        model.body_mass[bid] *= mass_scale
        model.body_inertia[bid] *= mass_scale
    q0, _ = mode.kin(z0, par)
    place(model, data, robot, q0)
    apply(robot, u[0], u[1])
    quasi_settle(model, data)       # contacts take the load, torques on
    for _ in range(int(round(preload / model.opt.timestep))):
        mujoco.mj_step(model, data)

    t_dir = seg.t if seg is not None else np.array([1.0, 0.0])

    def rates(q, v):
        # s-rate from the wheel CENTRE (a wheel that should be pinned but
        # moves, or one that slips, then shows up as an error).
        c_dot = np.array(hp._jc[mode.i](q)) @ v
        return np.array([float(t_dir @ c_dot), v[3], -v[2]])

    q, v = read_planar(data, robot)
    z = planar_to_z(hp, mode, seg, q, v)
    z[1] = rates(q, v)[0] if 0 in mode.free else 0.0
    r_a = rates(q, v)
    n = int(round(window / model.opt.timestep))
    forces = []
    for _ in range(n):
        mujoco.mj_step(model, data)
        forces.append(sim_forces(mode, seg, seg_j,
                                 wheel_contact_forces(model, data)))
    q1, v1 = read_planar(data, robot)
    r_b = rates(q1, v1)
    acc_sim = (r_b - r_a) / window
    f_sim = np.mean(forces, axis=0)
    slip = hp.p.r * v1[4] - r_b[0]

    # Model: RK4 over the same window, mean force along it.
    zm, h = z.copy(), window / 8.0
    f_mod = []
    for _ in range(8):
        f_mod.append(mode.forces(zm, u, par))
        k1 = mode.f(zm, u, par)
        k2 = mode.f(zm + 0.5 * h * k1, u, par)
        k3 = mode.f(zm + 0.5 * h * k2, u, par)
        k4 = mode.f(zm + h * k3, u, par)
        zm = zm + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    acc_mod = (zm[[1, 3, 5]] - z[[1, 3, 5]]) / window
    return acc_sim, acc_mod, f_sim, np.mean(f_mod, axis=0), slip


def validate_hybrid(cfg, plant, verbose=False):
    """Section 3 of the checks; returns True when every case is in tolerance."""
    global HP_R
    P = plant.p
    HP_R = P.r
    hp = HybridPlant(P)
    r, h = P.r, 0.10
    ok_all = True

    print("\n=== 5. Terrain-aware model vs the flat-ground model ===")
    flat = Segment(0.0, 0.0, 0.0)
    S = hp.mode('S', 0)
    A0, B0, c0 = plant.linearize(ContactMode.SINGLE_CONTACT, 0.0, 0.0)
    A1, B1, c1 = S.lin(np.zeros(6), np.zeros(2), flat.params)
    e_single = max(np.abs(A0 - A1).max(), np.abs(B0 - B1).max(),
                   np.abs(c0 - c1).max())
    rng = np.random.default_rng(0)
    e_nl = 0.0
    for _ in range(100):
        lam, th = rng.uniform(-1.0, 1.0, 2)
        uu = rng.uniform(-2.0, 2.0, 2)
        Bq = plant._input_map_single()
        Bq[0, 0] = 1.0 / P.r
        acc = np.linalg.solve(plant.mass_matrix_single(lam, th),
                              -plant.gravity_grad_single(lam, th) + Bq @ uu)
        zd = S.f(np.array([0.3, 0, th, 0, lam, 0]), uu, flat.params)
        e_nl = max(e_nl, abs(zd[1] - acc[0]), abs(zd[3] - acc[2]),
                   abs(zd[5] - acc[1]))
    D = hp.mode('D', 0, 2)
    lam4 = hp.leg_angle_double(0, 2, flat, flat, -math.pi / 3)
    A0, B0, c0 = plant.linearize(ContactMode.FOUR_WD, 0.0, 0.0)
    A1, B1, c1 = D.lin(np.array([0, 0, 0, 0, lam4, 0.0]), np.zeros(2),
                       flat.params + flat.params)
    e_4wd = max(np.abs(A0 - A1).max(), np.abs(B0 - B1).max(),
                np.abs(c0 - c1).max())
    good = max(e_single, e_nl, e_4wd) < 1e-6
    ok_all &= good
    print(f"  2WD linearisation at upright : max abs difference {e_single:.1e}")
    print(f"  2WD nonlinear accelerations  : max abs difference {e_nl:.1e} "
          f"(100 random states and inputs)")
    print(f"  4WD linearisation at upright : max abs difference {e_4wd:.1e}")
    print(f"  -> {'identical' if good else 'DIFFERENT'}")

    print("\n=== 6. Terrain-aware model vs MuJoCo, per contact mode ===")
    print("  accel error = worst difference / largest acceleration (at least "
          f"{ACC_FLOOR:.0f} m/s2 or rad/s2)\n"
          "  force error = worst difference / robot weight (moments / weight "
          "x wheel radius)")
    ramp = Segment(0.5, 0.0, math.radians(10.0))

    def zz(s, th, lam):
        return np.array([s, 0.0, th, 0.0, lam, 0.0])

    def stairs(hh):
        """Tread, corner under the riser, and the two double stances."""
        tread = Segment(0.5, hh, 0.0)
        corner = [0.5 - r, r]
        lam_obl = hp.leg_angle_double(2, 0, flat, tread, 0.55)
        lam_pd = hp.leg_angle_pinned(2, 0, corner, tread, 0.55)
        # Oblique stance: rear wheel on the floor, front wheel centre 3 cm
        # past the nose.
        s_obl = 0.5 + 0.03 - math.sqrt(3.0 * P.R ** 2 - hh ** 2)
        return tread, corner, lam_obl, lam_pd, s_obl

    lam_ramp4 = hp.leg_angle_double(0, 2, ramp, ramp, -math.pi / 3)
    tread, corner, lam_obl, _, s_obl = stairs(0.10)
    # Double support with the rear wheel in the corner only exists for low
    # risers: above ~6 cm the cluster plate meets the stair nose first.
    tread5, corner5, _, lam_pd5, _ = stairs(0.05)

    cases = [
        # label, terrain, slope, riser, mode, params, seg, seg_j, z0, inputs, tol
        ("2WD on the flat", 'flat', 0, 0.10, hp.mode('S', 2), flat.params,
         flat, None, zz(0.0, 0.05, 0.03), [(0.2, 0.0), (0.0, 0.3)], 0.05),
        ("2WD on a 10 deg ramp", 'ramp', 10, 0.10, hp.mode('S', 2), ramp.params,
         ramp, None, zz(0.4, 0.05, 0.03), [(0.0, 0.0), (0.6, 0.3)], 0.10),
        ("4WD on the flat", 'flat', 0, 0.10, hp.mode('D', 0, 2),
         flat.params + flat.params, flat, flat,
         zz(0.0, 0.05, lam4), [(0.5, 0.0), (0.0, 0.5)], 0.05),
        ("4WD on a 10 deg ramp", 'ramp', 10, 0.10, hp.mode('D', 0, 2),
         ramp.params + ramp.params, ramp, ramp,
         zz(0.4, 0.10, lam_ramp4), [(0.0, 0.0), (0.5, 0.5)], 0.10),
        ("oblique stance, floor + 10 cm tread", 'box_stairs', 0, 0.10,
         hp.mode('D', 2, 0), flat.params + tread.params, flat, tread,
         zz(s_obl, 0.20, lam_obl), [(0.0, 0.0), (0.5, 0.3)], 0.10),
        ("wheel jammed under a 10 cm riser", 'box_stairs', 0, 0.10,
         hp.mode('P', 2), corner, None, None,
         zz(0.0, 0.10, 0.0), [(0.4, 0.0), (0.8, 0.0), (0.8, 0.5)], 0.10),
        ("double support at a 5 cm riser", 'box_stairs', 0, 0.05,
         hp.mode('PD', 2, 0), corner5 + tread5.params, None, tread5,
         zz(0.0, 0.20, lam_pd5), [(0.4, 0.0), (0.4, 0.8)], 0.10),
    ]
    weight = P.m_total * P.g
    for (label, terrain, slope, riser, mode, par, seg, seg_j, z0, inputs,
         tol) in cases:
        cfg.terrain.terrain_type = terrain
        cfg.terrain.ramp_angle_deg = float(slope)
        cfg.terrain.stair_step_height = [riser, riser]
        # One step with a long tread: on the 20 cm treads of the default
        # staircase the landed wheel already touches the next riser.
        cfg.terrain.stair_num_steps = 1
        cfg.terrain.stair_top_length = 1.0
        print(f"  {label}  (mode {mode.kind}, tolerance {tol * 100:.0f}%)")
        for u in inputs:
            a_s, a_m, f_s, f_m, slip = run_case(cfg, hp, mode, par, seg, seg_j,
                                                z0, np.array(u))
            e_a = np.abs(a_s - a_m).max() / max(ACC_FLOOR, np.abs(a_s).max())
            scale = np.array([weight * r if nm.startswith('tau') else weight
                              for nm in mode.force_names])
            e_f = (np.abs(f_s - f_m) / scale).max()
            good = e_a <= tol and e_f <= tol
            ok_all &= good
            print(f"    u_d={u[0]:+.1f} u_t={u[1]:+.1f}  accel error "
                  f"{e_a * 100:5.1f}%  force error {e_f * 100:5.1f}%  "
                  f"wheel slip {slip * 100:+5.1f} cm/s  "
                  f"{'ok' if good else 'OUT OF TOLERANCE'}")
            if verbose or not good:
                print(f"      accel (s, theta, lam)  sim {np.round(a_s, 2)}  "
                      f"model {np.round(a_m, 2)}")
                print(f"      forces {mode.force_names}  sim {np.round(f_s, 2)}  "
                      f"model {np.round(f_m, 2)}")

    print("\n=== 7. Body mass scale: simulated body x k, model with kappa = k ===")
    print("  (and, for contrast, the error of the model left at kappa = 1)")
    by_label = {c[0]: c for c in cases}
    for label, u in (("2WD on the flat", (0.0, 0.3)),
                     ("oblique stance, floor + 10 cm tread", (0.5, 0.3))):
        (_, terrain, slope, riser, mode, par, seg, seg_j, z0, _,
         tol) = by_label[label]
        cfg.terrain.terrain_type = terrain
        cfg.terrain.ramp_angle_deg = float(slope)
        cfg.terrain.stair_step_height = [riser, riser]
        cfg.terrain.stair_num_steps = 1
        cfg.terrain.stair_top_length = 1.0
        print(f"  {label}  (mode {mode.kind}, tolerance {tol * 100:.0f}%)")
        for k in (0.9, 1.1):
            errs = []
            for kappa in (k, 1.0):
                hp.set_body_scale(kappa)
                a_s, a_m, f_s, f_m, _ = run_case(cfg, hp, mode, par, seg, seg_j,
                                                 z0, np.array(u), mass_scale=k)
                scale = np.array([weight * r if nm.startswith('tau') else weight
                                  for nm in mode.force_names])
                errs.append((np.abs(a_s - a_m).max()
                             / max(ACC_FLOOR, np.abs(a_s).max()),
                             (np.abs(f_s - f_m) / scale).max()))
            hp.set_body_scale(1.0)
            good = errs[0][0] <= tol and errs[0][1] <= tol
            ok_all &= good
            print(f"    body x {k:.1f}: accel error {errs[0][0] * 100:5.1f}%  "
                  f"force error {errs[0][1] * 100:5.1f}%  "
                  f"{'ok' if good else 'OUT OF TOLERANCE'}   "
                  f"(kappa = 1: {errs[1][0] * 100:.1f}% / {errs[1][1] * 100:.1f}%)")
    return ok_all


def main():
    hybrid_only = '--hybrid-only' in sys.argv
    verbose = '-v' in sys.argv
    cfg = load_config()
    cfg.imu.add_sensor_noise = False
    cfg.motor.torque_noise_std = 0.0
    cfg.terrain.terrain_type = 'flat'
    plant = PlanarPlant(PlantParams.from_config(cfg))
    if hybrid_only:
        sys.exit(0 if validate_hybrid(cfg, plant, verbose) else 1)

    print("=== 1. Sign conventions ===")
    model, data, robot = load(cfg, pitch=0.2, triplet=0.0)
    mujoco.mj_forward(model, data)
    body = robot.body_id
    cog_world = data.xipos[body]
    base = data.xpos[body]
    fwd = np.array([-data.xmat[body].reshape(3, 3)[0, 0],
                    -data.xmat[body].reshape(3, 3)[1, 0], 0.0])
    lean_fwd = float(np.dot(cog_world - base, fwd))
    print(f"  measured pitch +0.2 -> CoG forward offset {lean_fwd:+.4f} m "
          f"({'forward lean' if lean_fwd > 0 else 'BACKWARD lean'})")
    print(f"  => theta = PITCH_SIGN * pitch with PITCH_SIGN = {PITCH_SIGN:+.0f} "
          f"is {'consistent' if (lean_fwd > 0) == (PITCH_SIGN > 0) else 'WRONG'}")

    model, data, robot = load(cfg, pitch=0.0, triplet=0.3)
    mujoco.mj_forward(model, data)
    # lowest wheel of the left triplet after +0.3 rad hub rotation
    names = ['l_wheel_1', 'l_wheel_2', 'l_wheel_3']
    zs = [data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)][2]
          for n in names]
    k = int(np.argmin(zs))
    wpos = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, names[k])]
    hub = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'l_triplet')]
    fwd = np.array([-1.0, 0.0, 0.0])
    off = float(np.dot(wpos - hub, fwd))
    print(f"  hub joint +0.3 -> lowest wheel ({names[k]}) is {off:+.4f} m "
          f"{'ahead of' if off > 0 else 'behind'} the hub")
    lam = leg_angle(0.0, 0.3)
    print(f"  model: leg_angle(0, 0.3) = {math.degrees(lam):+.1f} deg "
          f"(positive = hub ahead of contact) -> "
          f"{'consistent' if (lam > 0) == (off < 0) else 'WRONG'}")

    print("\n=== 2. 4WD accelerations (hub joint 0) ===")
    tests = [("u_d = +0.5 Nm", 0.5, 0.0, 0.0),
             ("u_t = +0.5 Nm", 0.0, 0.5, 0.0),
             ("theta0 = +0.05 rad, no input", 0.0, 0.0, 0.05)]
    for label, u_d, u_t, th0 in tests:
        # Keep the triplet locked to the ground: hub joint = -pitch.
        model, data, robot = load(cfg, pitch=PITCH_SIGN * th0,
                                  triplet=-PITCH_SIGN * th0)
        settle(model, data, robot)
        sim = measure(model, data, robot, u_d, u_t)
        mod = model_accel(plant, ContactMode.FOUR_WD, 0.0, 0.0, u_d, u_t, dtheta=th0)
        print(f"  {label:32s} sim: hub''={sim[0]:+7.3f} th''={sim[1]:+7.3f} | "
              f"model: hub''={mod[0]:+7.3f} th''={mod[1]:+7.3f}")

    print("\n=== 3. 2WD accelerations (hub joint +60 deg) ===")
    phi0 = math.pi / 3
    tests = [("u_d = +0.5 Nm", 0.5, 0.0, 0.0, 0.0),
             ("u_t = +0.5 Nm", 0.0, 0.5, 0.0, 0.0),
             ("theta0 = +0.05, no input", 0.0, 0.0, 0.05, 0.0),
             ("phi = +60deg+0.05, no input", 0.0, 0.0, 0.0, 0.05)]
    for label, u_d, u_t, th0, dphi in tests:
        model, data, robot = load(cfg, pitch=PITCH_SIGN * th0, triplet=phi0 + dphi)
        # raise to 2WD ground height so the contact settles quickly
        data.qpos[2] = plant.p.r + plant.p.R + 0.001
        settle(model, data, robot)
        sim = measure(model, data, robot, u_d, u_t)
        lam = leg_angle(th0, phi0 + dphi)
        mod = model_accel(plant, ContactMode.SINGLE_CONTACT, 0.0, 0.0,
                          u_d, u_t, dlam=lam, dtheta=th0)
        print(f"  {label:32s} sim: hub''={sim[0]:+7.3f} th''={sim[1]:+7.3f} "
              f"lam''={sim[2]:+7.3f} | model: hub''={mod[0]:+7.3f} "
              f"th''={mod[1]:+7.3f} lam''={mod[2]:+7.3f}")

    print("\n=== 4. Divergence rates ===")
    print(f"  4WD  : {plant.unstable_rate(ContactMode.FOUR_WD):.2f} rad/s")
    print(f"  2WD  : {plant.unstable_rate(ContactMode.SINGLE_CONTACT):.2f} rad/s")
    print(f"  tipping torque (4WD): {plant.p.tipping_torque:.2f} Nm")

    sys.exit(0 if validate_hybrid(cfg, plant, verbose) else 1)


if __name__ == '__main__':
    main()
