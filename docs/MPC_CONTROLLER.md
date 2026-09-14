# MPC Balance Controller

Implementation of `docs/plans/DYNAMIC_CONTROLLER_RECOMMENDATION.md`: a
mode-scheduled, constrained, two-input model predictive controller that
balances the tribot in 4WD and 2WD, drives it, executes 4WD/2WD
transitions, carries an emergency-flip reflex and climbs stairs by
tracking pre-computed step trajectories. It is the default controller
(`config.sim.controller = 'mpc'`). The stair redesign is described in
`docs/plans/MPC_STAIR_REDESIGN.md`.

## Files

| File | Role |
|------|------|
| `controllers/control_mpc.py` | `MPCBalanceController`: state assembly, model scheduling, QP call, yaw PI, hub torque split, safety cut-off |
| `controllers/mpc_plant.py` | Planar Lagrangian model of the robot in four contact modes, nonlinear dynamics, linearisation (closed form at rest, numerical anywhere), discretisation, hub-angle geometry helpers |
| `controllers/mpc_qp.py` | Sparse QP with a fixed sparsity pattern and a per-stage (time-varying) model, solved by OSQP with warm start |
| `controllers/triplet_planner.py` | Event layer: per-side hub references, asymmetric mode transitions, flip state machine, stair-step executor |
| `controllers/step_library.py` | Stair-step trajectory library: geometry, touchdown impact, direct-collocation optimiser, storage |
| `tools/optimize_step.py` | Builds `models/step_library.npz` for a range of riser heights (offline, minutes) |
| `tools/inspect_step.py` | Prints a library trajectory and its constraint residuals |
| `tools/validate_mpc_plant.py` | Compares model accelerations and sign conventions against MuJoCo, on flat ground, against a riser and across one |
| `tools/stance_clearance.py` | Maps where the triplet plate hits a stair edge in a two-contact stance |
| `tools/run_headless.py` | Scripted scenarios without the viewer; `--heights`/`--seeds` sweep the staircase; exit code 1 unless every run climbs |
| `robot.py` (`_probe_terrain`) | Forward-looking terrain probe (ToF model): ground height change ahead of the hub, from ray casts against terrain geoms (group 3) |

## Plant model

State `z = [s, ṡ, θ, θ̇, λ, λ̇]`, inputs `u = [u_d, u_t]` (total drive
torque, total hub torque, both sides summed).

- `s` forward position of the contact wheel centre (odometry).
- `θ` body pitch, **forward lean positive**. The simulator's measured
  pitch is backward-positive (rotation about body +Y with forward = body
  −X), so `θ = −pitch`. This was checked numerically, not assumed.
- `λ` leg angle: direction from the contact wheel centre to the hub
  axis, hub-forward positive. It is derived from the encoders by
  `α = wrap120(φ − θ + 60°)`, `λ = −α`, where `wrap120` folds the angle
  into ±60° (the triplet's 120° symmetry). During a stair step the
  executor tracks the contact wheel explicitly instead, so `λ` runs
  continuously through the 120° roll.

One Lagrangian in `q = (s, λ, θ)` (mass matrix from point-mass
Jacobians, gravity from the potential, Coriolis terms from the
Christoffel symbols) serves four contact modes, which differ only in
which coordinates are free:

| Mode | Free | Situation |
|------|------|-----------|
| `SINGLE_CONTACT` | s, λ, θ | 2WD and any intermediate hub angle: double inverted pendulum on a rolling wheel |
| `FOUR_WD` | s, θ | two wheels per side on level ground, leg locked; tipping constraint `\|u_t + (z_w/r) u_d\| ≤ m g d` (3.46 Nm) |
| `PIVOT` | λ, θ | one wheel per side jammed against a riser: fixed axle, the drive torque only reacts on the body |
| `OBLIQUE` | s, θ | two wheels per side on treads of different height, rolling, leg locked at the stance angle; asymmetric tipping bounds from the support arms |

`PlanarPlant.dynamics` is the nonlinear model, `linearize_at` its
numerical Jacobian at any state and input, `lock_torque` the generalised
torque holding the leg in a two-contact mode (divided by the wheel
spacing it is the other wheel's normal force). The closed-form
linearisations of the flat modes are kept; they agree with the numerical
one at the upright equilibrium to 1e-9 and differ away from it by the
neglected derivative of the mass-matrix inverse, which the old controller
had been missing throughout every lean.

Validation against MuJoCo (`tools/validate_mpc_plant.py`): instantaneous
accelerations for unit inputs and small displacements agree to within a
few percent in 4WD and within roughly 10% in 2WD; the `PIVOT` response to
hub torque against a 0.10 m riser agrees within 5%; the Coriolis terms
at a 2 rad/s leg roll are visible in the sim and absent from the
rest-linearised model.

## QP

Horizon N = 20 steps of 20 ms (0.4 s), re-solved every control tick
(200 Hz). Cost: weighted state error to a per-stage reference, input
error to a per-stage input reference, an input-rate penalty, a DARE
terminal cost on the controllable states, and a soft pitch limit with
linear plus quadratic slack. Hard bounds on both inputs with margin
reserved for the yaw loop and the leg PD. The model `(A_k, B_k, c_k)`,
the input bounds and the two-contact moment constraint
`tip_lo,k ≤ u_t,k + κ_k u_d,k ≤ tip_hi,k` may all vary per stage; on flat
ground they are constant, during a step they come from the library.
OSQP solves in 0.3 to 0.7 ms on flat ground and up to about 4 ms with a
time-varying model.

## Event layer

- **Mode transitions** are asymmetric: the left hub rotates backward and
  the right hub forward by 60° on a minimum-jerk profile over 0.8 s, so
  one front and one rear wheel stay grounded and the support line passes
  under the hub axis throughout. The MPC only sees the symmetric leg; a PD
  with gravity feedforward tracks the antisymmetric part.
- **Flip**: armed when the MPC's own predicted trajectory (or the measured
  pitch) exceeds `flip_theta_trigger` while falling in that direction, and
  fired when the DCM time-to-crash drops under the flip budget. Both hubs
  then rotate 120° toward the fall on a 0.25 s profile under a stiff PD
  while the MPC keeps balancing with the drive only. Disabled while a
  step is being executed.
- **Re-latch**: if the MPC rolls the triplets onto another wheel by itself
  (it does this under hard pushes), the planner re-snaps its references and
  mode once the hubs rest near a new 60° multiple.

## Stairs

A 5 cm riser is 86% of the wheel radius, so no drive torque rolls a wheel
up it; the cluster has to step. Every riser is climbed the same way, in
2WD, by replaying the library trajectory for its height:

1. **Sweep**: standing on wheel W0 a standoff behind the riser, the
   cluster rotates forward (the body leans a few degrees with it) until
   the next wheel W1 touches the upper tread.
2. **Touchdown** into the two-contact stance: W0 on the floor, W1 on the
   tread, leg locked. The impact is inelastic in generalised coordinates
   (W1 sticking and the belt-coupled spin both reduce to `λ̇ = 0`).
3. **Roll-in**: both wheels roll and the body leans forward until the
   rear wheel's normal force reaches zero. This phase is what makes the
   step work: right after touchdown W0 still carries two thirds of the
   weight, and pulling on the hub before W0 has unloaded only spins W1.
4. **Pull**: on W1 alone, the hub torque swings the leg up and over the
   landed wheel, ending at rest in the 2WD stance on the tread. The hub
   references are shifted by −120° so parity is kept.

What is stair specific is geometry, and all of it is computed, not tuned:

- the leg angle at which W1 touches a tread `h` above W0's ground,
  `R (cos λ + cos(λ + 60°)) = h`: 46° at 0.05 m, 31° at 0.10 m, 4° at
  0.17 m (the 1.5 R = 0.18 m ceiling);
- where W1 may land: the triplet plate between W0 and the hub passes
  the riser corner, so the landing wheel must be within about 13 cm of
  the edge at 0.07 m, 8 cm at 0.10 m, 5 cm at 0.13 m and 2 cm at 0.17 m
  (`tools/stance_clearance.py`, from the MJCF collision mesh). The
  optimiser checks the plate's convex outline against the step at every
  node, plus the free wheels, the floor, and W0 behind the wall;
- the rear wheel's normal force during the roll-in (`lock_torque`) and
  the friction cone at the contact;
- the torque bounds, a soft-landing limit on W1's vertical speed and a
  landing band that keeps W1 at least 3 cm onto the tread.

`tools/optimize_step.py` solves a direct-collocation problem per height
(three phases, trapezoidal defects on the nonlinear model, block-wise
finite-difference Jacobians, Gauss-Newton penalty continuation) and stores
the node states, feed-forward inputs, per-node continuous linearisations
and the linearised impact map. Heights with no feasible solution are
stored as infeasible and the planner holds in front of them.

Online, the executor (`StepExecutor`):

- parks the contact wheel at the trajectory's standoff with the position
  loop, the wall located in the odometry frame from the probe and
  filtered (the probe's range is quantised to 1 cm);
- starts the replay once the robot has been at rest there for
  `step_rest_time`, in steady 2WD (from 4WD it requests the transition on
  the approach);
- hands the MPC, every tick, the horizon's state and input references,
  the per-stage discrete model (the touchdown stage is the impact map),
  the two-contact moment bounds on roll-in stages, and the leg angle to
  the contact wheel;
- detects the touchdown from the encoders (leg angle reaching the
  geometric touchdown angle, or the leg-rate collapse) and re-times the
  replay on it, locating the landed wheel from W0's odometry and the
  measured reach so a short landing makes the MPC drive the wheel in;
- holds the landed stance for `step_settle_time` and releases.

Headless results (`tools/run_headless.py --heights ... --seeds ...`,
sensor noise on, 0.3 m/s command, two risers of the given height, a run
passes only if both are climbed and the robot stays up for 14 s):

| Riser (m) | 2WD start, seeds 0-4 | 4WD start, seeds 0-2 |
|-----------|----------------------|----------------------|
| 0.05 | 5/5 | 3/3 |
| 0.07 | 5/5 | |
| 0.08 | | 3/3 |
| 0.09 | 5/5 | |
| 0.10 | 5/5 (2 seeds) | 3/3 |
| 0.11 | 5/5 | 3/3 |
| 0.12 | 2/2 | |
| 0.13 | 5/5 | |
| 0.14 | 2/2 | 2/3 |
| 0.15 | 0/5 | |
| 0.16 | 0/5 | |
| 0.17 | 0/5 | 0/3 |

The feasibility edge is the plate, not the controller: from 0.15 m up
the library can only land the wheel about 3 cm onto the tread (2 cm at
0.17 m, with the inset relaxed), the sweep positions the robot to within
1 to 2 cm, and the pull's reaction on a wheel that far out slides it off
the edge. Reaching 0.17 m needs the triplet plate's edge between two
wheels brought about 2 cm closer to the wheel-centre chord (it sits 7.1
cm from the hub, the chord 6.0 cm), or a larger wheel spacing; the
library then extends without any controller change.

Drops are held in front of (`drop_hold`); descending is not implemented
in this version (the previous 4WD roll-down was removed with the 4WD
step). Note also that the wheel spacing (0.208 m) is longer than the
configured 0.20 m tread: the robot never stands level on a tread, and
after a step the next riser is already within a standoff.

## Sign conventions for outputs

Positive drive torque drives forward; positive hub torque increases the
hub joint angle (bottom wheel moves forward). Yaw follows the existing
convention: `left = u_d/2 − corr`, `right = u_d/2 + corr`.

## Results (headless, sensor noise on, 6 s runs, flat ground)

| Scenario | Outcome |
|----------|---------|
| Balance 4WD / 2WD | peak pitch 1.8° (initial offset), no saturation |
| Drive 0.5 m/s + yaw 1 rad/s, 4WD / 2WD | tracks, yaw rate reaches setpoint |
| 4WD → 2WD → drive → 4WD | peak pitch 3.9°, ends at hub angle 0 |
| Pushes 1.5 to 2.5 N·s (4WD), 0.8 to 1.5 N·s (2WD) | peak pitch ≤ 6° |
| Forward push 3 N·s in 2WD with the flip enabled | recovers without a flip |

## Not implemented from the plan

- The EKF for pitch and velocity: the sim's IMU complementary filter and
  wheel odometry are used directly.
- Slope handling and descending stairs.
- Code generation for an embedded target; the OSQP problem is the
  reference formulation to port. The time-varying model during a step
  costs a KKT refactorisation per tick (about 3 to 4 ms in Python).

## Tuning knobs (`config.py`, `MPCConfig`)

`q_diag`, `r_diag`, `rd_diag` set the actuator allocation; raising the
leg weight makes the hub hold the leg stiffer, raising `r_diag[1]` pushes
pitch correction onto the wheels. `theta_soft_limit` bounds the lean the
MPC will plan on flat ground. `tipping_safety` limits hub torque in 4WD.
`transition_time`, `flip_time`, `flip_theta_trigger` shape the event layer.

Stair parameters are the approach and sensing only: `step_library`
(path), `step_min_height` (smaller bumps are driven over),
`step_approach_speed` and `step_brake_decel` (parking profile),
`step_rest_time`, `step_settle_time`, `step_impact_rate` and
`step_touchdown_wait` (touchdown sensing), `drop_hold`. The manoeuvre
itself (standoff, lean, timing, landing spot, feed-forward torques)
comes from the library; to change it, change the physical limits in
`StepLimits` or the cost weights of `tools/optimize_step.py` and rebuild.
