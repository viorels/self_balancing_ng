"""
Typed configuration for the tribot simulation.

Replaces the flat CONFIG dict with namespaced dataclasses.
All consumer code uses typed attribute access::

    from config import load_config
    CONFIG = load_config()

    CONFIG.sim.gravity         # → -9.81
    CONFIG.lqr.r               # → 2.0
    CONFIG.motor.max_torque    # → 1.0
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List


# ============================================================================
# Sub-configs (one per subsystem)
# ============================================================================

@dataclass
class SimConfig:
    """Simulation-level parameters and initial conditions."""
    gravity: float = -9.81
    timestep: float = 1.0 / 500.0       # 500 Hz physics
    sim_duration: float = 600.0
    controller: str = 'mpc'             # 'mpc' (default), 'lqr', or 'pid'
    mjcf_path: str = 'tribot_description/mjcf/tribot.xml'
    initial_pitch: float = -0.03        # rad (~1.7°)
    initial_height: float = 0.118       # m
    initial_triplet_angle: float = 0.0  # rad (0° = 4WD)


@dataclass
class RobotConfig:
    """Robot geometry, contact properties, and mechanical parameters."""
    wheel_radius: float = 0.058         # m — small drive wheel
    triplet_radius: float = 0.12        # m — circumradius of wheel triangle
    wheel_friction: float = 0.7
    triplet_friction: float = 0.3
    belt_max_force: float = 100.0       # N — gear constraint max force
    triplet_joint_damping: float = 0.05 # Nm·s/rad
    wheel_imbalance_torque: float = 0.002  # Nm
    triplet_2wd_angle: float = math.pi / 3  # 60° target for 2WD mode


@dataclass
class MotorConfig:
    """Brushless motor electrical / mechanical model."""
    max_torque: float = 1.0             # Nm stall torque per side
    tau: float = 0.003                  # s — electrical time constant
    back_emf_k: float = 0.005          # Nm per rad/s
    cogging_amplitude: float = 0.005   # Nm
    cogging_poles: int = 14
    deadband: float = 0.01             # Nm
    torque_noise_std: float = 0.005    # Nm


@dataclass
class IMUConfig:
    """IMU sensor model + complementary filter."""
    add_sensor_noise: bool = True
    angle_noise_std: float = 0.003
    gyro_noise_std: float = 0.01
    gyro_drift_rate: float = 0.001     # rad/s²
    accel_vib_noise_std: float = 0.15
    sample_rate_hz: int = 500
    quantization_bits: int = 16
    accel_range_g: int = 2
    gyro_range_dps: int = 500
    comp_filter_alpha: float = 0.02


@dataclass
class ControlConfig:
    """Shared control-loop timing and parameters."""
    control_rate_hz: int = 200          # PD tracking loop rate
    control_jitter_std: float = 0.0005  # s — timing jitter σ
    yaw_damping_k: float = 0.5


@dataclass
class PlantConfig:
    """Plant physical constants (shared by LQR and MPC), from the MJCF."""
    body_mass: float = 2.7167          # kg
    wheel_mass: float = 0.6698         # kg — 2 triplets + 6 wheels (LQR)
    cog_height: float = 0.247          # m — CoG above hub axis
    body_inertia: float = 0.056436     # kg·m² — Iyy
    # Per-part constants used by the planar MPC model
    hub_mass: float = 0.253511         # kg — one triplet hub
    hub_inertia: float = 0.002097      # kg·m² — one hub, Iyy about hub axis
    wheel_mass_each: float = 0.027132  # kg — one wheel
    wheel_inertia: float = 0.000068    # kg·m² — one wheel, Iyy about axle
    wheelbase_half_4wd: float = 0.10414  # m — grounded wheel x offset in 4WD
    wheel_depth_4wd: float = 0.060125    # m — grounded wheel axle below hub


@dataclass
class PIDConfig:
    """PID controller gains (inner pitch + outer position loops)."""
    kp: float = 15.0
    kd: float = 0.8
    ki: float = 3.0
    pos_kp: float = 0.15
    pos_kd: float = 0.03
    pos_ki: float = 0.01
    pos_max_pitch: float = 0.15        # rad (~8.6°)
    pos_rate_hz: int = 50


@dataclass
class LQRConfig:
    """LQR gain tuning and gain-scheduling parameters."""
    q_diag: List[float] = field(
        default_factory=lambda: [20.0, 12.0, 45.0, 6.0])
    r: float = 2.0
    aggressive_q_diag: List[float] = field(
        default_factory=lambda: [40.0, 16.0, 35.0, 5.0])
    aggressive_r: float = 1.5
    switch_threshold: float = 0.20     # m
    switch_hysteresis: float = 0.05    # m


@dataclass
class MPCConfig:
    """Mode-scheduled MPC (controllers/control_mpc.py) + event layer."""
    # --- Prediction model / horizon ---
    horizon: int = 20                  # steps
    dt_pred: float = 0.02              # s per step (0.4 s lookahead)
    # State weights [s, s_dot, theta, theta_dot, lam, lam_dot]
    q_diag: List[float] = field(
        default_factory=lambda: [20.0, 4.0, 150.0, 2.0, 60.0, 0.4])
    # Input weights [u_d, u_t] and input-rate weights
    r_diag: List[float] = field(default_factory=lambda: [1.0, 0.3])
    rd_diag: List[float] = field(default_factory=lambda: [2.0, 0.5])
    # Soft pitch limit and slack penalties
    theta_soft_limit: float = 0.35     # rad (~20°)
    slack_linear: float = 500.0
    slack_quadratic: float = 5000.0
    # Solver
    max_iter: int = 400
    solver_eps: float = 1e-4
    # --- Time-varying prediction on the terrain-aware model
    #     (controllers/hybrid_plant.py) ---
    ltv_enabled: bool = True           # linearise along the previous plan, one
                                       # model per stage (False: one frozen
                                       # flat-ground model, as before)
    ltv_rate_clip: float = 6.0         # rad/s — clamp on the rates of the
                                       # linearisation points
    slope_enabled: bool = True         # estimate the ground slope and put it
                                       # in the model (gravity feedforward)
    slope_filter_tau: float = 0.10     # s
    slope_max_deg: float = 30.0        # readings beyond this are ignored
    contact_rows: bool = True          # soft limits on the contact forces
                                       # (lift-off, friction) from the model
    normal_force_min: float = 0.10     # fraction of the weight a single
                                       # contact must keep carrying
    friction_safety: float = 0.8       # fraction of ground friction assumed
    # --- Planned steps (controllers/step_planner.py) ---
    stair_strategy: str = 'planned'    # 'planned': statically balanced step
                                       #   plans on the terrain-aware model;
                                       # 'legacy': the hand-written step
                                       #   manoeuvres further down
    plan_min_height: float = 0.03      # m — smaller edges are driven over
    plan_max_height: float = 0.105     # m — risers and drops over 10 cm are not
                                       #     stepped (the robot stops in front).
                                       #     At 12 cm the step works 23 times in
                                       #     30 and the other runs race off out
                                       #     of control; from 13 cm the landed
                                       #     wheel slides off in the transfer
    plan_plate_offset: float = 0.0111  # m — cluster plate edge beyond the line
                                       #     between two wheel centres
    plan_plate_margin: float = 0.005   # m — clearance kept to the stair nose
    plan_land_margin: float = 0.02     # m — wheel contact past the nose
    plan_land_prefer: float = 0.04     # m — landing aimed at when the stance
                                       #     can still be chosen (approach)
    plan_rate: float = 0.5             # rad/s — mean rate of a plan phase
    # Dynamic weight transfer: the transfer phase is optimised on the model
    # for the shortest duration that keeps both wheels loaded (CasADi +
    # IPOPT, about 1 s per riser height, cached), using the drive wheels
    # to shift the base.  The statically balanced phase is the fallback.
    plan_dynamic: bool = False
    plan_dyn_normal_min: float = 1.0   # N kept on each wheel inside the phase
    plan_dyn_travel: float = 0.015     # m the base may move during it
    plan_dyn_drive_frac: float = 0.5   # share of the drive torque it may plan
    plan_dyn_hub_frac: float = 0.9     # ... and of the hub torque
    # Per-phase rates (rad/s); 0 = use plan_rate
    plan_rate_sweep: float = 1.0       # leg angle, stance wheel (the first
                                       #   sweep runs at plan_rate, until
                                       #   the body mass has been measured)
    plan_rate_transfer: float = 0.0    # body pitch, both wheels down: at
                                       #   0.75 the steps fail (37 of 80)
    plan_rate_rise: float = 1.0        # leg angle, landed wheel
    plan_phase_min: float = 0.4        # s
    plan_lean_margin: float = -0.025   # rad — where the weight transfer stops
                                       #       relative to "all weight on the
                                       #       new wheel" (negative: just short
                                       #       of it, so the old wheel still
                                       #       bears and the cluster can brake)
    plan_q_position: float = 100.0     # position weight while a plan runs
    plan_q_velocity: float = 10.0      # (the wheel must stay where it stands)
    plan_approach_speed: float = 0.1   # m/s — slowest approach to the stance
    plan_settle_time: float = 0.25     # s at rest at the stance before starting
    plan_approach_ki: float = 1.0      # 1/s — integral gain on the stance error
    plan_normal_min: float = 0.5       # N kept on each wheel of the double stance
                                       #     by the tracker (soft).  Raising it
                                       #     to the model's force error (2 to
                                       #     3 N) stalls the transfer: the
                                       #     landed wheel starts with no load
    plan_lift_angle_deg: float = 0.0   # deg the cluster turns back in the double
                                       #     stance before it counts as lost and
                                       #     the wheel is landed again (0 = off;
                                       #     experimental: at 3 deg it rescued two
                                       #     runs and broke one of five tried)
    plan_brake_lag: float = 0.3        # s — response lag allowed for when braking
                                       #     for the stance point
    plan_lag_tolerance: float = 0.12   # rad — the plan's clock waits beyond this
    plan_cooldown: float = 0.3         # s after a step before the next
    # Sampled steps (stair_strategy = 'sampling', controllers/
    # sampling_planner.py): predictive sampling on the full MuJoCo scene,
    # as in DeepMind's MuJoCo MPC, from the stance point to the end of a
    # step.
    sample_count: int = 48             # rollouts per replan
    sample_horizon: float = 0.8        # s
    sample_knots: int = 5              # spline knots over the horizon
    sample_noise: List[float] = field(  # Nm, std of the knot noise [u_d, u_t]
        default_factory=lambda: [0.15, 0.6])
    sample_replan: float = 0.02        # s of simulated time between replans
    sample_model_dt: float = 0.0       # s, planner model timestep (0 = the
                                       #    simulator's)
    sample_threads: int = 0            # rollout threads (0 = all but one
                                       #    core; 1 inside a sweep)
    sample_cost: str = 'track'         # 'track' (follow the static plan on the
                                       #    full scene), 'waypoint' / 'touch'
                                       #    (its key poses, no timetable),
                                       #    'goal' (the end pose only) or
                                       #    'reach' (goal and balance, no path)
    sample_w_theta: float = 20.0       # cost weights: body pitch (rad^2)
    sample_w_c: float = 20.0           # cluster rotation (rad^2)
    sample_w_pos: float = 600.0        # hub position (m^2): 3 cm off costs
                                       #    as much as 10 deg of pitch
    sample_w_rate: float = 1.0         # motion left at the end of the horizon
    sample_w_u: List[float] = field(   # inputs [u_d, u_t] (Nm^2)
        default_factory=lambda: [0.02, 0.002])
    sample_w_du: float = 0.02          # input change between steps (same units,
                                       #    per second)
    sample_tilt_limit: float = 1.0     # rad, a rollout past this has fallen
    sample_lag_tolerance: float = 0.10  # rad the robot may lag the tracked plan
                                       #    before its clock waits
    sample_timeout: float = 10.0       # s, a step not finished by then failed
    # 'reach' cost: a goal and a balance term, no path (ReachCost).
    sample_goal_past: float = 0.25     # m, goal for the hub beyond the edge
                                       #    (both wheel pairs clear of it)
    sample_tread_long: float = 0.45    # m, a level at least this long has
                                       #    room to rest on two wheel pairs;
                                       #    a shorter tread is stood on in 2WD
    sample_tread_goals: bool = True    # a goal on every short tread (else only
                                       #    on the long level past the stairs)
    sample_tread_pause: float = 0.5    # s at rest on a tread before the goal
                                       #    moves on (0: as soon as it is there)
    sample_goal_4wd: bool = True       # goal height: resting on two wheel
                                       #    pairs instead of standing on one
    sample_goal_com: bool = True       # cost the centre of mass, not the hub,
                                       #    against the goal position
    sample_fall_time: float = 0.2      # s, the capture point looks this far
                                       #    ahead of the centre of mass
    sample_smooth: float = 0.03        # m, where the smooth absolute value
                                       #    turns from quadratic to linear
    sample_w_goal: float = 100.0       # hub forward position (per m)
    sample_w_height: float = 100.0     # hub height (per m)
    sample_w_balance: float = 100.0    # capture point outside the support (per m)
    sample_w_upright: float = 20.0     # body pitch (rad^2)
    sample_w_vel: float = 5.0          # centre-of-mass speed ((m/s)^2)
    sample_w_spin: float = 0.2         # cluster rotation rate ((rad/s)^2): the
                                       #    cluster is not to be a reaction wheel
    # Body mass estimate (controllers/mass_estimator.py): the scale on the
    # configured body mass and inertia is read from the hub torque and the
    # terrain-aware model, its equilibria and the step plans follow it.
    mass_estimate: bool = True
    mass_bin: float = 0.025            # the model follows in steps of this
    mass_deadband: float = 0.035       # ... once the estimate is this far off
                                       #     (it reads 2 to 3% high while the
                                       #     leg sweeps)
    # Speed reference: the commanded speed is approached at this
    # acceleration (0 = at once).  A step to 1 m/s from rest makes the base
    # roll back 3 cm to throw the body forward, which is off the tread when
    # the wheel has just landed on one.  Slowing down is not limited.
    accel_limit: float = 1.0           # m/s²
    # Edge guard: while balancing on one wheel per side next to a mapped
    # edge, the wheel may not roll off the tread or into a riser (soft
    # position rows in the QP, from the terrain map).
    edge_guard: bool = True
    edge_guard_reach: float = 0.20     # m — edges nearer than this count
    edge_guard_margin: float = 0.005   # m — contact kept this far on the tread
    edge_guard_clearance: float = 0.005  # m — rim kept this far from a riser
    # In front of a drop the guard holds the wheel at the nearest stance a
    # step down can start from (plan_land_margin plus the stance tolerance):
    # closer than that the robot can neither step nor back away.
    edge_guard_full_accel: float = 0.08  # m of room at which accel_limit applies
                                       # in full (less room: gentler start)
    edge_guard_gain: float = 100.0     # row scale: weight of 1 m past the bound
                                       # against 1 N of contact-force violation
    plan_level_tolerance_deg: float = 2.0  # ground flatter than this counts
                                       # as level (the 4WD -> 2WD shift before
                                       # a step only starts on level ground)
    # --- Limits and scheduling ---
    triplet_torque_max: float = 5.0    # Nm per side
    yaw_reserve: float = 0.15          # drive torque fraction kept for yaw
    leg_reserve: float = 0.3           # hub torque fraction kept for the leg PD
    tipping_safety: float = 0.7        # fraction of the 4WD tipping moment
    theta_cutoff: float = 0.9          # rad, torque cut-off (fallen)
    linearisation_clip: float = 0.45   # rad, clamp on the linearisation point
    four_wd_tolerance_deg: float = 4.0 # both wheels within this of the tie
    # --- Yaw PI (kp comes from control.yaw_damping_k) ---
    yaw_ki: float = 3.0
    # --- Antisymmetric leg PD (mode transitions) ---
    leg_kp: float = 12.0               # Nm/rad
    leg_kd: float = 0.6                # Nm·s/rad
    transition_time: float = 0.8       # s for a 4WD<->2WD transition
    # --- Emergency flip (DCM trigger, see docs/DCM_AUTHORITY_FLIP_TRIGGER.md) ---
    flip_enabled: bool = True
    flip_time: float = 0.25            # s for the 120° rotation
    flip_time_margin: float = 0.05     # s
    flip_settle_time: float = 0.4      # s
    flip_cooldown: float = 0.8         # s
    flip_authority: float = 0.3        # fraction of drive torque assumed usable (DCM telemetry)
    flip_theta_crash: float = 0.785    # rad (~45°)
    flip_theta_trigger: float = 0.7    # rad (~40°): predicted/measured pitch that arms a flip
    flip_min_fall_rate_deg_s: float = 15.0
    flip_kp: float = 25.0              # Nm/rad
    flip_kd: float = 0.8               # Nm·s/rad
    # --- Stair step manoeuvre (4WD): lean over the blocked front wheel, then
    #     roll the cluster so the upper wheel lands on the tread ---
    step_enabled: bool = True
    step_min_height: float = 0.03      # m — smaller bumps are just driven over
    step_max_height: float = 0.09      # m — taller risers are climbed in 2WD
    step_trigger_gap: float = 0.04     # m — front wheel edge to riser distance
    step_approach_speed: float = 0.2   # m/s — velocity cap when a riser is near
    step_approach_distance: float = 0.45  # m — from the hub, where the cap applies
    step_lean_margin: float = -0.05    # kg·m — CoG first-moment margin vs the pivot (negative: just behind)
    step_roll_margin: float = 0.02     # kg·m — CoG margin ahead of the pivot while rolling
    step_roll_lead: float = 0.5        # rad — leg reference lead past the top of the roll
    step_theta_rate: float = 1.2       # rad/s — max rate of the pitch reference while rolling
    step_theta_floor: float = 0.05     # rad — pitch reference floor while rolling
    step_lean_time: float = 0.7        # s
    step_lean_extra: float = 0.5       # s — extra wait for the body to reach the lean
    step_rest_time: float = 0.25       # s — cluster and body at rest before a step starts
    drop_hold: bool = True             # stop at a drop-off instead of driving over it
    step_down_enabled: bool = True     # roll down a drop with the same manoeuvre
    step_max_drop: float = 0.12        # m — largest drop the step-down attempts
    step_roll_time: float = 0.7        # s for a full 120° roll (scaled by the actual sweep)
    step_roll_timeout: float = 1.5     # s — give up on a roll after this
    step_impact_rate: float = 1.5      # rad/s — leg-rate drop in one tick that marks the landing
    step_land_margin: float = 0.09     # rad (~5°) past the geometric landing angle
    step_settle_time: float = 0.4      # s
    step_pitch_limit: float = 0.8      # rad — soft pitch limit while stepping
    step_drive_limit: float = 0.6      # Nm — drive torque cap while stepping
    step_press_torque: float = 0.0     # Nm — drive bias while rolling (0: pivot wheel rolls freely)
    step_lean_press: float = 0.3       # Nm — max drive while leaning to climb, applied only
                                       #      against backward drift of the base (the lean's
                                       #      reaction pushes the pivot wheel off the riser)
    step_lean_damping: float = 2.0     # Nm per m/s of backward base velocity
    step_hub_limit: float = 5.0        # Nm — total hub torque cap while rolling
    step_lin_clip: float = 1.35        # rad — linearisation clip while rolling
    step_brake_decel: float = 0.25     # m/s² — approach speed taper toward any step
                                       #        (probe range 0.42 m bounds the runway)
    # --- 2WD step manoeuvre: partial flip onto the tread.  In 2WD the two
    #     flying wheels sit 1.5*R above ground, so risers up to ~0.18 m are
    #     reachable; rotate the hubs by 120° - asin(h / (sqrt(3) R)) and the
    #     front flying wheel lands on the tread in a clean 2WD stance ---
    step2_enabled: bool = True
    step2_min_height: float = 0.07     # m — smaller risers: 4WD roll or hold
    step2_max_height: float = 0.15     # m — ceiling is 1.5*R = 0.18; keep margin
    step2_trigger_gap: float = 0.03    # m — riser distance from the wheel edge (r)
    step2_lean: float = 0.25           # rad — forward lean banked before the sweep
                                       #       (its reaction pitches the body back)
    step2_lean_time: float = 0.35      # s
    step2_rotate_time: float = 0.8     # s — much slower than the 0.25 s emergency
                                       #     flip: less reaction torque on the body
    step2_pull_time: float = 0.8       # s — leg pull over the landed wheel
    step2_timeout: float = 1.2         # s — give up on a rotation after this
    step2_settle_time: float = 0.5     # s
    step2_press: float = 0.4           # Nm — forward drive-reference bias during
                                       #      the catch (see press_drive)
    step2_auto_transition: bool = True  # 4WD with a climbable riser ahead: go 2WD
    step2_auto_distance: float = 0.7   # m — riser distance that triggers the shift


@dataclass
class TripletConfig:
    """Triplet lean PD controller + nonlinear balance assist."""
    lean_kp: float = 8.0               # Nm/rad
    lean_kd: float = 0.4               # Nm·s/rad
    grav_comp_4wd: float = 2.0         # Nm
    grav_comp_2wd: float = 2.0         # Nm
    lean_scale_4wd: float = 1.0 / 1.7  # ≈ 0.59
    cog_dist_2wd: float = 0.19         # m — hub-to-CoG
    foot_length_2wd: float = 0.12      # m — hub-to-wheel
    assist_gain: float = 4.0           # Nm/rad²
    assist_deadzone: float = 0.15      # rad (~8.6°)
    assist_max: float = 3.0            # Nm
    assist_tau: float = 0.1            # s — EMA time constant


@dataclass
class GamepadConfig:
    """Gamepad axis/button mapping and scaling."""
    device: str = '/dev/input/js0'
    deadzone: float = 0.08
    speed_axis: int = 4                # Right stick Y
    yaw_axis: int = 3                  # Right stick X
    lean_axis: int = 1                 # Left stick Y
    max_speed: float = 1.0             # m/s
    max_yaw_rate: float = 2.0          # rad/s
    max_lean: float = math.radians(30)
    mode_button: int = 4               # LB on F710 (XInput)
    target_marker_height: float = 0.3  # m


@dataclass
class TerrainConfig:
    """Terrain type and stair geometry."""
    # 'flat', 'heightfield', 'box_stairs', 'ramp', 'ramp_stairs' or 'course'
    terrain_type: str = 'box_stairs'
    ground_friction: float = 0.7
    stair_num_steps: int = 2
    stair_step_depth: float = 0.20     # m
    stair_step_height: List[float] = field(
        default_factory=lambda: [0.1, 0.1])
    stair_width: float = 0.6           # m
    stair_start_x: float = 0.5         # m
    stair_top_length: float = 0.0      # m — extra length of the top tread
    stair_descend: bool = False        # steps down again behind the top tread
                                       # (False: a cliff back to the floor)
    # Ramp ('ramp', and the approach of 'ramp_stairs')
    ramp_angle_deg: float = 10.0       # deg, uphill positive
    ramp_length: float = 1.0           # m along the slope
    ramp_start_x: float = 0.5          # m
    ramp_plateau_length: float = 0.6   # m of level ground at the top
    ramp_descend: bool = True          # mirror ramp down behind the plateau
    # Course ('course': ramp, curb with a drop behind it, stairs up and down)
    course_gap: float = 1.0            # m of level ground between features
    course_curb_length: float = 1.0    # m on top of the curb
    # Forward-looking terrain probe (ToF model, see TribotBalanceBot._probe_terrain)
    probe_rate_hz: int = 50
    probe_range: float = 0.80          # m ahead of the hub, one ray per cm
    probe_detect_range: float = 0.42   # m — reach of the "nearest height
                                       #     change" reading used by the
                                       #     hand-written step manoeuvres
    probe_step_threshold: float = 0.02  # m — ground height change that counts
    probe_noise_std: float = 0.0       # m — range noise on every ray


# ============================================================================
# Root configuration
# ============================================================================

@dataclass
class Config:
    """Root configuration — contains all sub-configs.

    Access via typed attributes::

        config.sim.gravity
        config.lqr.r
        config.motor.max_torque
    """
    sim: SimConfig = field(default_factory=SimConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    motor: MotorConfig = field(default_factory=MotorConfig)
    imu: IMUConfig = field(default_factory=IMUConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    plant: PlantConfig = field(default_factory=PlantConfig)
    pid: PIDConfig = field(default_factory=PIDConfig)
    lqr: LQRConfig = field(default_factory=LQRConfig)
    mpc: MPCConfig = field(default_factory=MPCConfig)
    triplet: TripletConfig = field(default_factory=TripletConfig)
    gamepad: GamepadConfig = field(default_factory=GamepadConfig)
    terrain: TerrainConfig = field(default_factory=TerrainConfig)


# ============================================================================
# Factory
# ============================================================================

def load_config() -> Config:
    """Create a Config with all defaults.

    Usage::

        cfg = load_config()
        cfg.sim.gravity       # → -9.81
        cfg.lqr.r             # → 2.0
    """
    return Config()
