# MPC Balance Controller

A constrained, two-input model predictive controller that balances the
tribot in 4WD and 2WD, drives it on flat ground and on slopes, executes
4WD/2WD transitions, steps up and down risers, and carries an
emergency-flip reflex. It is the default controller
(`config.sim.controller = 'mpc'`).

```
terrain probe ─► TerrainMap (ground profile, risers and drops, hub located on it)
                     │
                     ▼
            StepPlanner + ManoeuvreExecutor   (one plan per riser, three phases)
                     │  reference z(t), feedforward u(t), contact mode
                     ▼
            Tracking MPC   (200 Hz, one model per prediction stage)
                     │  u_d (drive), u_t (hub), both sides summed
                     ▼
     yaw PI + left/right hub difference PD  ─►  4 motor torques
```

## Files

| File | Role |
|------|------|
| `controllers/control_mpc.py` | `MPCBalanceController`: state assembly, model per stage, QP call, yaw PI, hub torque split, safety cut-off |
| `controllers/hybrid_plant.py` | Terrain-aware planar model (CasADi): any set of wheel contacts, dynamics, exact linearisation, contact forces, equilibria |
| `controllers/mpc_qp.py` | Sparse QP with a fixed sparsity pattern, one model per stage, soft contact rows; solved by OSQP with warm start |
| `controllers/terrain_map.py` | Ground profile from the probe scans; hub position located against the terrain |
| `controllers/step_planner.py` | `StepPlanner` (statically balanced step plans) and `ManoeuvreExecutor` (runs them on what the robot does) |
| `controllers/triplet_planner.py` | Event layer: per-side hub references, 4WD/2WD transitions, emergency flip; also the older hand-written step manoeuvres (`stair_strategy = 'legacy'`) |
| `controllers/mpc_plant.py` | The original flat-ground model with two modes; kept as the regression reference and used while a flip runs |
| `tools/run_headless.py` | Scripted scenarios without the viewer (flat, stairs, curbs, ramps); `--sweep` for success rates; `--friction`, `--mass-scale` to perturb the simulated plant only |
| `tools/validate_mpc_plant.py` | Both models against MuJoCo, per contact mode |
| `tools/validate_terrain_map.py` | The terrain map against the configured geometry |
| `tools/plan_step.py` | Print a step plan and replay it in the simulator |
| `robot.py` (`_probe_terrain`) | Forward-looking terrain probe (ToF model): ground height every centimetre up to 0.8 m ahead of the hub |

## Models

State `z = [s, ṡ, θ, θ̇, λ, λ̇]`, inputs `u = [u_d, u_t]` (total drive
torque, total hub torque, both sides summed).

- `s` position of the grounded wheel centre along its surface (odometry).
- `θ` body pitch, **forward lean positive**. The simulator's measured
  pitch is backward-positive, so `θ = −pitch` (`PITCH_SIGN`).
- `λ` leg angle: direction from the grounded wheel centre to the hub axis,
  from the vertical, hub-forward positive. From the encoders:
  `α = wrap120(φ − θ + 60°)`, `λ = −α`.

### Terrain-aware model (`hybrid_plant.py`)

One symbolic model serves the tracker and the step planner. It is written
in floating-base coordinates `q = [x, z, ψ, θ, W]` (hub position, absolute
cluster rotation, body pitch, absolute wheel spin; the three wheels of a
side are belt-coupled, so one spin serves all). Terrain is a polyline of
straight segments; a contact is a wheel on a segment. Each contact mode
is reduced to the coordinates it leaves free, in the layout of `z`:

| Mode | Contacts | Free |
|------|----------|------|
| `S` | one wheel rolling on a tread or a ramp | `s, θ, λ` |
| `D` | one wheel rolling, a second bearing on a parallel surface (4WD, or two treads at different heights) | `s, θ` |
| `P` | one wheel jammed in the corner under a riser | `θ, λ` |
| `PD` | a wheel in the corner plus one on the tread | `θ` |

Contact forces come out of the same model, so lift-off and friction
limits are plain functions of state and input. On flat ground modes `S`
and `D` are the two modes of `mpc_plant.py`, to 1e-8.

Against MuJoCo (`tools/validate_mpc_plant.py`: place the robot in a mode,
let the soft contacts take the load, compare accelerations and contact
forces over 30 ms): within 8% for accelerations and 7% of the weight for
forces in every mode, on the flat, on a 10° ramp, in the oblique stance
on two treads, with a wheel jammed under a 10 cm riser and in double
support at a 5 cm riser. Two things the comparison showed:

- MuJoCo's soft friction lets a loaded wheel creep: about 1 to 3 cm/s per
  0.5 Nm of drive torque. Wheel odometry over-reads under load.
- A wheel pressed into a riser corner holds the full drive torque but
  keeps creeping at 3 to 9 cm/s.

## QP (`mpc_qp.py`)

Horizon N = 20 steps of 20 ms (0.4 s), re-solved every control tick
(200 Hz). Each stage has its own model `z_{k+1} = Ad_k z_k + Bd_k u_k + cd_k`.
Cost: weighted state error to a per-stage reference, input error to a
per-stage reference input, an input-rate penalty, a DARE terminal cost,
and a soft pitch limit. Hard bounds on both inputs with margin reserved
for the yaw loop and the leg PD. Up to five soft rows per stage,
`G_k z_k + H_k u_k ≥ g_k`, carry the contact limits: normal force above a
floor, friction inside its cone, and how far the stance wheel may roll.
OSQP solves in about 0.4 ms (median during a step, idle machine), with
spikes to about 2 ms.

## Normal operation

- **Time-varying prediction.** The stages are linearised along the
  previous prediction shifted to now, on the terrain-aware model, instead
  of one frozen flat-ground linearisation. The linearisation is reused
  while the prediction has barely moved, so steady balance costs nothing
  extra.
- **Slope.** In 4WD both lower wheels are on the ground, so the cluster's
  absolute rotation is the slope. In 2WD the first probe rays ahead of the
  contact give it. The slope goes into the model, and the reference is
  the model's equilibrium there: the leg leans into the slope and the
  input carries the weight.
- **Contact rows.** Normal force and friction from the model replace the
  old 4WD tipping rule.

While a flip or one of the legacy step manoeuvres runs, the frozen
flat-ground model is used as before (they are tuned against it).

## Terrain map (`terrain_map.py`)

Probe scans are accumulated into a height grid (5 mm cells) plus an
explicit list of vertical edges (risers and drops), and the hub is located
on it. Wheel odometry cannot hold a position over a step: on the legacy
manoeuvres the wheels spin against the riser and odometry runs 0.3 to 5 m
ahead of the robot. So while an edge is in view the hub's motion is read
off the terrain itself (an edge that shifts 3 cm between two scans means
the hub moved 3 cm), and edges already in the map pull out the remaining
error. Without an edge in view the map dead-reckons from wheel odometry
plus the leg angle.

`tools/validate_terrain_map.py`, worst case over every scan of ten runs
(planned steps up and down, a curb, the legacy manoeuvres, ramps of 10°
and 15°, a ramp into stairs), relative to the hub: risers and drops
located within 8 mm, ground height within 4 mm, ramp slope within 0.1°,
ramp ends within 1 cm. The absolute position is not held: dead reckoning
drifts 3 to 5 cm through planned steps, about 6 cm over 4 m of ramp, and
5 to 6 m where the legacy manoeuvres spin the wheels.

## Planned steps (`step_planner.py`, `stair_strategy = 'planned'`)

Steps are taken in 2WD (a 4WD robot shifts down on the way in). A plan is
built from the measured riser height, and every reference point in it is
an equilibrium of the model in the contact mode of its phase: the robot
can stop anywhere along the plan, and nothing depends on arriving with
the right momentum. For a riser, with A the wheel on the floor and B the
wheel in front of and above the hub:

| Phase | Mode | What happens (10 cm riser) |
|-------|------|----------------------------|
| SWEEP | `S` on A | The cluster rotates forward until B rests on the tread (leg +31°). The body leans back 18° to keep the centre of mass over A. 1.1 s |
| TRANSFER | `D`, A + B | Cluster locked on two wheels. The body leans forward from −18° to +36° until the weight is nearly all on B. 1.9 s |
| RISE | `S` on B | The cluster rotates on, lifting the hub over B (leg −89° to 0°); the body comes back upright. 3.1 s |

The robot ends in a normal 2WD stance one wheel on, on the tread. Going
down is the same sequence with the same code: the cluster rotates forward
until B rests on the lower ground, the weight moves onto B, and the hub
comes down over it. Almost all the work is done by the hub motors (peak
4 Nm of the 7 Nm available); the drive torque stays under 0.1 Nm.

Where the stance wheel stands is decided by two geometric conditions:

- **The cluster plate must clear the stair nose.** The plate's collision
  hull is a triangle whose edges run 11 mm outside the line between two
  wheel centres. With A against a riser taller than about 6 cm, that edge
  passes below the nose, and the plate lands on the nose before B reaches
  the tread. A must stand back from the riser: at least 5.2 cm for a
  10 cm riser.
- **B must land on the tread** with a margin past the nose, which needs A
  close enough: at most 10.4 cm for a 10 cm riser.

| Riser | Allowed gap between A's rim and the riser |
|-------|-------------------------------------------|
| 5 cm | 1.0 to 12.4 cm |
| 10 cm | 5.2 to 10.4 cm |
| 15 cm | 5.3 to 6.6 cm |
| 17 cm | 4.0 to 4.2 cm: reported infeasible |

What the executor decides from the robot, not from the plan:

- **Stance.** It drives to a stance inside the allowed range (edge
  position from the terrain map) and waits there at rest before starting.
  A wheel that already stands in range after the previous step stays put.
- **Landing.** SWEEP ends when the leg has come to rest near the planned
  touch angle; the angle it rests at fixes the locked leg angle of the
  double stance, which measures the real riser.
- **Handover.** RISE starts when the body has reached its lean and the
  base is at rest, and the landed wheel is kept from rolling back off its
  tread.
- **Clock.** A phase's clock waits while the robot lags its reference and
  jumps ahead when it leads.

One thing the plan does not model: B lands unloaded, because the robot is
balanced on A, so the weight transfer starts with the contacts rolling
back 2 to 3 cm under the body before the hub torque can turn it. That is
left to the tracking MPC, and it is why B should not land too close to
the nose.

## Results

All from `tools/run_headless.py <scenario> --sweep`: sensor noise on, seeds
0 to 9 unless noted, approach speeds 0.2 / 0.4 / 1.0 m/s, 2WD and 4WD
starts. A run succeeds when the robot has not fallen (80° of pitch, or
past the controller's own tilt cut-off) and stands where the scenario
ends. The configured staircase is two 10 cm risers with 20 cm treads.

### Steps: planned against legacy

Successes out of 10 at 0.2 / 0.4 / 1.0 m/s, 25 December 2026.

| Scenario | Start | Legacy | Planned |
|----------|-------|--------|---------|
| `stairs` (up two steps, hold the top) | 2WD | 0 / 0 / 0 | 8 / 10 / 10 |
| | 4WD | 0 / 3 / 0 | 8 / 10 / 10 |
| `stairs_down` (down two steps) | 2WD | 0 / 0 / 9 | 10 / 10 / 6 |
| | 4WD | 9 / 9 / 9 | 10 / 10 / 10 |
| `stairs_updown` (up, 0.6 m top, down) | 2WD | 0 / 0 / 0 | 7 / 10 / 10 |
| | 4WD | 0 / 0 / 0 | 9 / 10 / 8 |
| `curb` 10 cm | 2WD | 0 / 10 / 0 | 9 / 10 / 10 |
| | 4WD | 0 / 10 / 0 | 8 / 10 / 0 |
| `rampstairs` (10° ramp, level stretch, stairs) | 2WD | 0 / 0 / 0 | 7 / 8 / 5 |
| | 4WD | 0 / 0 / 0 | 10 / 2 / 6 |
| **Total** | | **59 of 300** | **251 of 300** |
| `curb` 5 cm (seeds 0 to 4, of 30) | both | 0 | 26 |
| `curb` 15 cm (seeds 0 to 4, of 30) | both | 0 | 24 |

Planned stairs: 56 of 60, with 2 falls (4WD start at 0.2 m/s) and 2 runs
that needed more than the 32 s allowed. The `rampstairs` 4WD row was
measured after the level-ground rule below was added; the other 4WD rows
were re-checked with it on seeds 0 to 4 and match (stairs 15 of 15, curb
9 of 15, up and down 14 of 15). Where the planned strategy still fails:

- **A drop reached at speed.** `curb` from a 4WD start at 1.0 m/s climbs
  the curb, then falls at the drop at the far end of the plateau (0 of
  10); `stairs_down` from a 2WD start at 1.0 m/s falls 4 times in 10.
- **Ramp into stairs**: 38 of 60. From a 4WD start the robot used to shift
  to 2WD on the ramp crest and fall there (0 of 30); the shift now waits
  for level ground, and the failures that remain are on the steps
  themselves, mostly the second one.
- **15 cm risers**: 24 of 30. The allowed stance is 1.3 cm wide and the
  new wheel lands under 3 cm past the nose.

### Flat ground and ramps

Flat scenarios (balance, drive, transition, pushes, flip) are unchanged
from before the terrain-aware prediction: 120 of 120 over five seeds,
same peak pitch and position error.

Ramps: 30 of 30 runs before and after, at 10° and at 15°. What changed is
the tracking, 10° ramp, 0.4 m/s:

| | Old prediction | Terrain-aware prediction |
|---|---|---|
| 4WD: position error after a 2 s hold mid-slope | 8.4 cm (rolled back) | 0.2 cm |
| 4WD: rms position error over the run | 7.0 cm | 4.1 cm |
| 2WD: position error after a 2 s hold mid-slope | 18.5 cm | 4.1 cm |
| 2WD: rms position error over the run | 10.9 cm | 8.1 cm |

### Wrong plant (planned steps, 0.4 m/s, 20 runs each)

The simulated plant is changed; the controller keeps its model.

| Change | Stairs (of 10) | Curb (of 10) |
|--------|----------------|--------------|
| Friction 0.5 (modelled 0.7) | 10 | 10 |
| Friction 1.0 | 10 | 10 |
| Probe noise 3 mm rms | 10 | 10 |
| Body 10% heavier | 1 | 10 |
| Body 10% lighter | 0 | 6 |

### What the baseline showed about the old step logic

- The cluster plate strikes the stair nose in every sweep of the legacy
  2WD step, because the stance wheel is driven to within 3 cm of the
  riser.
- In the legacy manoeuvres the wheels spin against the riser: wheel
  odometry runs 0.3 to 5 m ahead of the robot.
- At 1.0 m/s the legacy runs that looked like "held in front of the
  stairs" were lying at 78° of pitch, under the 80° fall threshold. The
  fall test now also counts the controller's own tilt cut-off.
- The simulated probe's ray spacing shrank with body pitch (the forward
  direction was not normalised: at a 25° lean distances read 10% long).
  Fixed in `robot.py`.
- An earlier version of this document reported 32 of 32 traverses in 4WD
  on 5 cm risers (September 2026). That does not reproduce: the legacy
  logic gives 0 of 60 on `stairs --height 0.05`, ending stuck on the
  stair nose with the wheels spinning.


## Event layer (`triplet_planner.py`)

- **Mode transitions** are asymmetric: the left hub rotates backward and
  the right hub forward by 60° on a minimum-jerk profile over 0.8 s, so
  one front and one rear wheel stay grounded and the support line passes
  under the hub axis throughout. The MPC only sees the symmetric leg; a PD
  with gravity feedforward tracks the antisymmetric part.
- **Flip**: armed when the MPC's own predicted trajectory (or the measured
  pitch) exceeds `flip_theta_trigger` while falling in that direction, and
  fired when the DCM time-to-crash drops under the flip budget. Both hubs
  then rotate 120° toward the fall on a 0.25 s profile under a stiff PD
  while the MPC keeps balancing with the drive only. The flip is held off
  while a planned step leans the body on purpose.
- **Re-latch**: if the triplets end up on another wheel (after a hard
  push, or a step), the planner re-snaps its references and mode once the
  hubs rest near a new 60° multiple.

## Legacy step manoeuvres (`stair_strategy = 'legacy'`)

The hand-written state machines (4WD lean and roll, 2WD partial flip) are
still in `triplet_planner.py` and selectable. They steer the MPC through
override flags (pinned odometry, pinned or pressed drive, forced contact
model, relaxed limits) and hand the hub torque to a PD during sweeps. The
baseline below shows why they were replaced: in 2WD the stance wheel is
driven to within 3 cm of the riser, where the plate cannot clear the nose
of a 10 cm step, and the manoeuvre lifts off before the weight is on the
new wheel, so it depends on momentum to stay on the tread.

## Sign conventions for outputs

Positive drive torque drives forward; positive hub torque increases the
hub joint angle (bottom wheel moves forward). Yaw follows the existing
convention: `left = u_d/2 − corr`, `right = u_d/2 + corr`.

## Limits and open points

- **Speed.** A planned step takes about 7 s; a two-step staircase up and
  down takes about 50 s. The plan is statically balanced on purpose. A
  dynamic plan (trajectory optimisation over the same model, started from
  this one) is the way to make it faster; it is not implemented.
- **Mass error.** The plan's leans and torques come from the model. A
  body 10% off its modelled mass breaks the staircase (see the table);
  there is no load estimate and no integral action yet.
- **The start of the weight transfer** is not planned (the new wheel lands
  unloaded). Attempts to handle it explicitly (landing detection from the
  leg stopping, a hub torque cap that follows the leg, a slower transfer)
  helped climbing slightly and broke descents, and were dropped.
- **Riser height.** 15 cm works most of the time; 17 cm leaves 2 mm
  between the plate limit and the landing limit and is reported
  infeasible. That is geometry: a plate that does not protrude past the
  wheel centres, or a larger cluster, would move the limit.
- **Drops reached at 1.0 m/s** and **the second step after a ramp** fail
  more often than the rest (see Results).
- **Planar only.** A curb approached at an angle, or anything that rolls
  the robot, is outside the model.
- **Steps on a slope** are not planned; steps on a level stretch after a
  ramp are.
- **Plan time.** 0.1 to 0.6 s per riser height depending on machine load
  (cached per 5 mm), which the simulation does not charge for.
- **The legacy step code is still in the tree.** `stair_strategy`
  defaults to `'planned'`; `--set mpc.stair_strategy=legacy` selects the
  old manoeuvres for comparison. Removing them and their override flags
  is the remaining cleanup.
- No EKF, and no embedded code generation.

## Tuning knobs (`config.py`, `MPCConfig`)

`q_diag`, `r_diag`, `rd_diag` set the actuator allocation; raising the
leg weight makes the hub hold the leg stiffer, raising `r_diag[1]` pushes
pitch correction onto the wheels. `theta_soft_limit` bounds the lean the
MPC will plan. `ltv_enabled`, `slope_enabled`, `contact_rows` switch the
time-varying prediction, the slope model and the contact rows.

Planned steps: `plan_rate` (phase speed), `plan_plate_offset`,
`plan_plate_margin`, `plan_land_margin` (where to stand),
`plan_lean_margin` (where the weight transfer stops), `plan_q_position`,
`plan_q_velocity` (how firmly the stance wheel is held),
`plan_lag_tolerance` (phase clock), `plan_max_height`,
`plan_level_tolerance_deg`.
