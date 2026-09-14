#!/usr/bin/env python3
"""
Validate the planar MPC plant model against MuJoCo (headless).

Checks, in order:
  1. Sign conventions: which way the simulator's pitch and hub joint angle
     tilt the body / move the wheels relative to the driving direction.
  2. Instantaneous accelerations for unit inputs and small displacements in
     4WD and 2WD, compared with the linearised model.

Run from the repository root:
    .venv/bin/python tools/validate_mpc_plant.py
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
    return _hub_accel(plant, mode, z, zd)


def _hub_accel(plant, mode, z, zd):
    """(hub_fwd_ddot, theta_ddot, lam_ddot) from a state derivative."""
    hub_ddot = zd[1]
    if mode in (ContactMode.SINGLE_CONTACT, ContactMode.PIVOT):
        # hub = wheel centre + R sin(lam): second derivative at this instant
        hub_ddot += plant.p.R * (math.cos(z[4]) * zd[5]
                                 - math.sin(z[4]) * z[5] ** 2)
    return np.array([hub_ddot, zd[3], zd[5]])


def nonlinear_accel(plant, mode, z, u_d, u_t):
    """Same from the full nonlinear dynamics (keeps Coriolis terms)."""
    zd = plant.dynamics(mode, z, np.array([u_d, u_t]))
    return _hub_accel(plant, mode, z, zd)


def load_on_stairs(cfg, h, hub_x, hub_z, pitch=0.0, triplet=0.0):
    """
    Robot placed at (hub_x, hub_z) in front of / on a box staircase whose
    first riser wall is at x = -0.5.  The tread is made long enough that
    the next riser cannot touch the robot (the configured 0.20 m tread is
    shorter than the 0.21 m wheel spacing).
    """
    cfg.terrain.terrain_type = 'box_stairs'
    cfg.terrain.stair_step_height = [h, h]
    cfg.terrain.stair_start_x = 0.5
    cfg.terrain.stair_step_depth = 0.4
    model, data, robot = load(cfg, pitch=pitch, triplet=triplet)
    data.qpos[0] = hub_x
    data.qpos[2] = hub_z
    mujoco.mj_forward(model, data)
    return model, data, robot


def fmt3(v):
    return f"hub''={v[0]:+7.3f} th''={v[1]:+7.3f} lam''={v[2]:+7.3f}"


def main():
    cfg = load_config()
    cfg.imu.add_sensor_noise = False
    cfg.motor.torque_noise_std = 0.0
    plant = PlanarPlant(PlantParams.from_config(cfg))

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

    p = plant.p
    riser_x = -0.5                     # riser wall of the "neg" staircase

    print("\n=== 5. PIVOT: 2WD wheel jammed against a 0.10 m riser ===")
    # The wall only blocks forward motion, so the wheel is held in the
    # corner by a small forward drive press (as during a climb).  Each case
    # is compared with the press-only baseline: the increments isolate the
    # response to u_t and to the offsets from the press's own effects
    # (the spinning wheel's friction against the wall lifts it a little,
    # which the planar model does not represent).
    press = 0.3
    tests = [("press only", press, 0.0, 0.0, 0.0),
             ("press + u_t = +0.5 Nm", press, 0.5, 0.0, 0.0),
             ("press + u_t = -0.5 Nm", press, -0.5, 0.0, 0.0),
             ("press, theta0 = +0.05", press, 0.0, 0.05, 0.0),
             ("press, phi = +60deg+0.05", press, 0.0, 0.0, 0.05),
             ("no press, u_t = -1.0 (wheel rolls back)", 0.0, -1.0, 0.0, 0.0)]
    base_sim = base_mod = None
    for label, u_d, u_t, th0, dphi in tests:
        lam = leg_angle(th0, phi0 + dphi)
        # Grounded wheel centre one radius behind the wall (touching it);
        # the hub is R sin(lam) ahead of it (forward = -x).
        hub_x = riser_x + p.r + 0.0003 - p.R * math.sin(lam)
        model, data, robot = load_on_stairs(
            cfg, 0.10, hub_x, p.r + p.R * math.cos(lam) + 0.001,
            pitch=PITCH_SIGN * th0, triplet=phi0 + dphi)
        settle(model, data, robot)
        sim = measure(model, data, robot, u_d, u_t)
        z = np.zeros(6)
        z[2], z[4] = th0, lam
        mod = nonlinear_accel(plant, ContactMode.PIVOT, z, u_d, u_t)
        free = nonlinear_accel(plant, ContactMode.SINGLE_CONTACT, z, u_d, u_t)
        print(f"  {label:40s} sim:   {fmt3(sim)}")
        print(f"  {'':40s} PIVOT: {fmt3(mod)}   free: {fmt3(free)}")
        if base_sim is None:
            base_sim, base_mod = sim, mod
        elif u_d == press:
            print(f"  {'  increment over press only':40s} sim:   "
                  f"{fmt3(sim - base_sim)}")
            print(f"  {'':40s} PIVOT: {fmt3(mod - base_mod)}")

    print("\n=== 6. OBLIQUE: 4WD stance across a riser (rear wheel in the corner) ===")
    for h in (0.05, 0.10):
        beta = p.stance_angle(h)
        d_rear, d_front = p.support_arms(beta)
        lo, hi, kappa = p.tipping_bounds(ContactMode.OBLIQUE, beta)
        print(f"  h = {h:.2f} m: beta = {math.degrees(beta):.1f} deg, arms rear "
              f"{d_rear:.3f} / front {d_front:.3f} m, tipping bounds "
              f"[{lo:+.2f}, {hi:+.2f}] Nm")
        # Rear wheel centre one radius behind the wall, on the lower floor.
        rear_x = riser_x + p.r + 0.0005
        hub_x = rear_x - d_rear
        hub_z = p.r + p.d_4wd * math.sin(beta) + p.z_w4 * math.cos(beta) + 0.001
        tests = [("u_t = +0.5 Nm", 0.0, 0.5, 0.0),
                 ("u_t = -0.5 Nm", 0.0, -0.5, 0.0),
                 ("u_d = +0.5 Nm", 0.5, 0.0, 0.0),
                 ("theta0 = +0.05, no input", 0.0, 0.0, 0.05),
                 (f"u_t = {hi + 1.0:+.1f} Nm (past the bound)", 0.0, hi + 1.0, 0.0)]
        for label, u_d, u_t, th0 in tests:
            # Cluster tilted front-up by beta in the world: the absolute
            # cluster rotation is phi - theta, so the hub joint is beta + theta.
            model, data, robot = load_on_stairs(
                cfg, h, hub_x, hub_z, pitch=PITCH_SIGN * th0,
                triplet=beta + th0)
            settle(model, data, robot)
            sim = measure(model, data, robot, u_d, u_t)
            z = np.zeros(6)
            z[2] = th0
            mod = nonlinear_accel(plant, ContactMode.OBLIQUE, z, u_d, u_t)
            print(f"    {label:34s} sim: {fmt3(sim)} | model: th''={mod[1]:+7.3f}")

    print("\n=== 7. Coriolis: 2WD leg rolling at 2 rad/s (flat ground) ===")
    for lam_dot in (2.0, -2.0):
        model, data, robot = load(cfg, pitch=0.0, triplet=phi0)
        data.qpos[2] = p.r + p.R + 0.001
        settle(model, data, robot)
        # lam_dot = theta_dot - phi_dot; keep the grounded wheel from
        # slipping: its absolute spin (hub + wheel joint) stays zero.
        for jnt in (robot.l_triplet_jnt, robot.r_triplet_jnt):
            data.qvel[robot._qvel_addr[jnt]] = -lam_dot
        for jnt in robot.l_wheel_jnts + robot.r_wheel_jnts:
            data.qvel[robot._qvel_addr[jnt]] = lam_dot
        mujoco.mj_forward(model, data)
        sim = measure(model, data, robot, 0.0, 0.0)
        z = np.zeros(6)
        z[4] = leg_angle(0.0, phi0)
        z[5] = lam_dot
        z[1] = p.R * math.cos(z[4]) * lam_dot * 0.0   # wheel centre at rest
        nl = nonlinear_accel(plant, ContactMode.SINGLE_CONTACT, z, 0.0, 0.0)
        A, B, c = plant.linearize(ContactMode.SINGLE_CONTACT, z[4], 0.0)
        lin = _hub_accel(plant, ContactMode.SINGLE_CONTACT, z, A @ z + c)
        print(f"  lam_dot = {lam_dot:+.1f}: sim {fmt3(sim)}")
        print(f"  {'':14s} nonlinear {fmt3(nl)}")
        print(f"  {'':14s} rest-linearised {fmt3(lin)}")


if __name__ == '__main__':
    main()
