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
| `controllers/mass_estimator.py` | Body mass scale from the hub torque; the model, its equilibria and the step plans follow it |
| `controllers/triplet_planner.py` | Event layer: per-side hub references, 4WD/2WD transitions, emergency flip |
| `controllers/sampling_planner.py` | Experimental: predictive sampling on the full MuJoCo scene (see "Sampling planner") |
| `controllers/control_sampling.py` | Experimental: that sampler as the whole controller, `config.sim.controller = 'sampling'` (see "Sampling controller") |
| `controllers/ilqg.py` | Experimental: an iLQG step on the sampler's plan, kept when it scores lower (see "Teacher and student") |
| `controllers/policy_obs.py`, `controllers/control_policy.py` | Experimental: the network trained on the sampling controller, its inputs, and the `policy` and `dagger` controllers |
| `controllers/mpc_plant.py` | The original flat-ground model with two modes; kept as the regression reference and used while a flip runs |
| `tools/run_headless.py` | Scripted scenarios without the viewer (flat, stairs, curbs, ramps, the mixed course); `--sweep` for success rates; `--friction`, `--mass-scale` to perturb the simulated plant only |
| `tools/validate_mpc_plant.py` | Both models against MuJoCo, per contact mode, and with the body mass scaled |
| `tools/validate_terrain_map.py` | The terrain map against the configured geometry |
| `tools/plan_step.py` | Print a step plan and replay it in the simulator; fails unless the replay stays on the plan |
| `tools/sample_step.py` | A step or a staircase taken by the sampling planner alone; `--view` to watch it |
| `tools/label_noise.py`, `tools/check_ilqg.py`, `tools/train_policy.py` | The sampling controller's actions as training labels; checks of the iLQG step; training of the network |
| `tribot_sim.py --terrain NAME` | The viewer on any of the demo terrains (see `docs/DEPLOYMENT.md`) |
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
- **Edge guard.** While the robot balances on one wheel per side next to
  a mapped edge, soft rows on the wheel position keep the contact on its
  tread and the rim off a riser. They only forbid going further, they
  never push. For the edge the robot has just stepped, the bound comes
  from the step itself (where the wheel landed, known from the stance and
  the geometry), not from the map, whose hub position is 1 to 2 cm off
  right after a step. Position rows are scaled (`edge_guard_gain`) so
  that a centimetre past the bound weighs like a newton of contact-force
  violation; unscaled they have no effect. No emergency flip is started
  within 6 cm of such a bound.
- **Acceleration limit.** The speed reference approaches the command at
  `accel_limit` (1 m/s²), and more gently with an edge close behind: a
  balancing base first rolls backward to lean forward, by a distance that
  grows with the acceleration. A step to 1.0 m/s from rest rolled the
  wheel 3 cm back, off the tread it had just landed on.
- **Body mass estimate** (`mass_estimator.py`). The body hangs on the hub
  joint, so its pitch equation contains only the body, the hub's motion
  and the joint torques. The scale κ on the configured body mass and
  inertia is the least-squares ratio of the measured side to the modelled
  side. It is learned only from slow, smooth motion with the body leaning
  (the first phase of a step leans it 18°), and the model follows it in
  steps of 2.5%.

While a flip runs, the frozen flat-ground model is used (the flip is
tuned against it).

## Terrain map (`terrain_map.py`)

Probe scans are accumulated into a height grid (5 mm cells) plus an
explicit list of vertical edges (risers and drops), and the hub is located
on it. Wheel odometry cannot hold a position over a step: a wheel that
spins against a riser runs odometry far ahead of the robot (0.3 to 5 m
with the earlier hand-written manoeuvres). So while an edge is in view the hub's motion is read
off the terrain itself (an edge that shifts 3 cm between two scans means
the hub moved 3 cm), and edges already in the map pull out the remaining
error. Without an edge in view the map dead-reckons from wheel odometry
plus the leg angle.

`tools/validate_terrain_map.py`, worst case over every scan of eight
runs (planned steps up and down, a curb, ramps of 10° and 15°, a ramp
into stairs), relative to the hub: risers and drops located within 7 mm,
ground height within 4 mm, ramp slope within 0.1°, ramp ends within
9 mm. The absolute position is not held: dead reckoning drifts 2 to 6 cm
through planned steps and 6 to 7 cm over 4 m of ramp.

## Planned steps (`step_planner.py`)

Steps are taken in 2WD (a 4WD robot shifts down on the way in). A plan is
built from the measured riser height, and every reference point in it is
an equilibrium of the model in the contact mode of its phase: the robot
can stop anywhere along the plan, and nothing depends on arriving with
the right momentum. For a riser, with A the wheel on the floor and B the
wheel in front of and above the hub:

| Phase | Mode | What happens (10 cm riser) |
|-------|------|----------------------------|
| SWEEP | `S` on A | The cluster rotates forward until B rests on the tread (leg +31°). The body leans back 18° to keep the centre of mass over A. 0.5 s (1.1 s the first time, see Mass below) |
| TRANSFER | `D`, A + B | Cluster locked on two wheels. The body leans forward from −18° to +36° until the weight is nearly all on B. 1.9 s |
| RISE | `S` on B | The cluster rotates on, lifting the hub over B (leg −89° to 0°); the body comes back upright. 1.5 s |

The robot ends in a normal 2WD stance one wheel on, on the tread. Going
down is the same sequence with the same code: the cluster rotates forward
until B rests on the lower ground, the weight moves onto B, and the hub
comes down over it. Almost all the work is done by the hub motors (peak
4 Nm of the 7 Nm available); the planned drive torque is zero, and the
tracker uses under 0.1 Nm.

The plan is 4.0 s long and a step takes about 4.7 s in the simulator
(landing detection, the rest test before the rise, and the phase clock
waiting on lag add the difference). The sweep and the rise are planned at
1.0 rad/s (`plan_rate_sweep`, `plan_rate_rise`), the transfer at 0.5 rad/s
(`plan_rate`).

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
| 12 cm | 5.8 to 9.2 cm: geometrically possible, but see below |
| 15 cm | 5.3 to 6.6 cm: geometrically possible, but see below |
| 17 cm | 4.0 to 4.2 cm: reported infeasible |

Steps are only taken for risers and drops of 3 to 10 cm
(`plan_min_height`, `plan_max_height`); in front of anything taller the
robot stops (10 cm short of a drop) and does not try. The geometry would
allow more, the weight transfer does not: the taller the riser, the
steeper the double stance and the more easily the landed wheel comes off
its tread while it still carries no load. A single replay follows its
plan up to 12 cm in both directions, but over 30 runs a 12 cm curb is
climbed 23 times and in 6 of the others the robot scrambles over and
races off out of control. From 13 cm the wheel slides off every time.

What the executor decides from the robot, not from the plan:

- **Stance.** It drives to a stance inside the allowed range (edge
  position from the terrain map) and waits there at rest before starting.
  Climbing, it stands close enough for B to land 4 cm on to the tread
  (`plan_land_prefer`) where the range allows: at the far end of the
  range B lands 2 cm past the nose, and a centimetre of map error leaves
  it on the very edge. The approach brakes for the stance point allowing
  for the base's response lag, and adds integral action on the stance
  error (the balancing base otherwise rests 1 to 2 cm short of its target
  and waits there, once for 20 s).
- **Landing.** SWEEP ends when the leg has come to rest near the planned
  touch angle; the angle it rests at fixes the locked leg angle of the
  double stance, which measures the real riser.
- **Handover.** RISE starts when the body has reached its lean and the
  base is at rest, and the landed wheel is kept from rolling back off its
  tread.
- **Clock.** A phase's clock waits while the robot lags its reference and
  jumps ahead when it leads.
- **Mass.** Between phases the model takes the latest body mass estimate
  and the phases still to come are planned again. The lean at which the
  transfer ends is what depends on it: a body 10% heavier balances over B
  about 3° earlier, against a margin of 1.4°.
- **After the step.** The edge just stepped is remembered: it is never
  taken for the next one (the wheel stands only centimetres past it, and
  the map position jitters by the 1 cm ray spacing), and the wheel is
  kept from rolling back past it until it is 25 cm clear.

### What limits the speed of a step

Measured over 80 runs each (four scenarios, both start modes, 0.4 m/s):

| Sweep / transfer / rise rate (rad/s) | Step time | Successes of 80 |
|---|---|---|
| 0.5 / 0.5 / 0.5 (before) | 7.1 s | 79 |
| 1.0 / 0.5 / 1.0 (default) | 4.7 s | 80 |
| 1.5 / 0.5 / 1.5 | 3.9 s | 77 |
| 0.75 / 0.75 / 0.75 | 5.0 s | 37 |
| 1.5 / 0.75 / 1.5 | 3.3 s | 75 |

The sweep and the rise tolerate being run faster. The transfer does not,
and the reason is physical, not a tuning matter. B lands with no load on
it (the robot is balanced on A), and A ends with none. In between, the
hub torque that leans the body reacts on the cluster and lifts whichever
wheel is light, so the body can only be accelerated as fast as gravity
brings its weight over. An optimiser confirms it
(`plan_dynamic`, `StepPlanner._phase_D_dynamic`: time-optimal transfer by
trapezoidal collocation with IPOPT on the double-support dynamics, using
the drive wheels to shift the base by up to 1.5 cm): the shortest transfer
that keeps 1 N on both wheels takes 1.5 s, against 1.9 s for the static
one, and there is no solution at all that keeps 2 N or more on both
throughout. The model's contact forces are only good to about 2 N, and
the optimised transfer, replayed, loses the landed wheel on climbs. It is
therefore off by default. A faster step needs a different manoeuvre (land
with the hub pressing the wheel down, or go from one phase into the next
without stopping), not a faster version of this one.

The same weakness is behind the one fall traced at the default settings
and behind the heavier body failing on stairs: the landed wheel lifts off
again half a second into the transfer. `plan_lift_angle_deg` enables
detecting that from the leg angle and landing the wheel again; it is off,
because at 3° it rescued two runs and broke one of five tried.

## Results

All from `tools/run_headless.py <scenario> --sweep`: sensor noise on,
approach speeds 0.2 / 0.4 / 1.0 m/s, 2WD and 4WD starts. A run succeeds
when the robot has not fallen (80° of pitch, or past the controller's own
tilt cut-off), stands where the scenario ends, and has not run away
(travelled further than the commanded speed allows). The configured
staircase is two 10 cm risers with 20 cm treads.

### Steps

Successes out of 10 at 0.2 / 0.4 / 1.0 m/s, 26 December 2026. "Round 1"
is the code of 25 December (commit `b81f9e7`) re-run on the same seeds
with the same scoring.

| Scenario | Start | Round 1, seeds 0 to 9 | Now, seeds 0 to 9 | Now, seeds 10 to 19 |
|----------|-------|-----------------------|-------------------|---------------------|
| `stairs` (up two steps, hold the top) | 2WD | 8 / 10 / 10 | 10 / 10 / 10 | 10 / 10 / 10 |
| | 4WD | 8 / 10 / 10 | 10 / 10 / 10 | 10 / 9 / 9 |
| `stairs_down` (down two steps) | 2WD | 10 / 10 / 6 | 10 / 10 / 10 | 10 / 10 / 10 |
| | 4WD | 10 / 10 / 10 | 10 / 10 / 10 | 10 / 10 / 10 |
| `stairs_updown` (up, 0.6 m top, down) | 2WD | 7 / 10 / 10 | 10 / 10 / 10 | 10 / 9 / 10 |
| | 4WD | 9 / 10 / 8 | 10 / 10 / 10 | 10 / 9 / 9 |
| `curb` 10 cm (up, 2 m top, down) | 2WD | 9 / 10 / 10 | 10 / 10 / 10 | 10 / 10 / 10 |
| | 4WD | 8 / 10 / 0 | 10 / 9 / 9 | 10 / 10 / 10 |
| `rampstairs` (10° ramp, level stretch, stairs) | 2WD | 7 / 8 / 5 | 9 / 10 / 8 | 10 / 10 / 10 |
| | 4WD | 10 / 2 / 6 | 10 / 10 / 10 | 10 / 10 / 9 |
| **Total** | | **251 of 300**, 39 falls | **295 of 300**, 5 falls | **294 of 300**, 6 falls |

Over the 20 seeds: stairs 118 of 120 (2 falls), stairs down 120 of 120,
up and down 117 of 120, curb 118 of 120, ramp into stairs 116 of 120;
589 of 600. A step takes 5.0 s on average in these runs (first sweep of
a run at the slow rate), against 7.0 s in round 1.

| Other heights and the course | Round 1 | Now |
|---|---|---|
| `curb` 5 cm (seeds 0 to 4, of 30) | 26 | 29 |
| `curb` 12 cm (seeds 0 to 4, of 30), with the height limit raised to allow it | 11 | 23, and 6 runaways |
| `course` (ramp, curb up and down, two steps up and two down; seeds 0 to 4, of 30) | not available | 25 |

The course is six steps and a ramp in one run: 2WD start 5 / 5 / 4 of 5,
4WD start 4 / 5 / 2 of 5.

These are results on the course as it was until 31 December 2026 (a 10°
ramp, two 10 cm steps up and down). The course is now harder: a 20° ramp
and four 12 cm steps each way (`course_ramp_angle_deg`,
`course_stair_steps`, `course_stair_height` in `TerrainConfig`). Its
stairs are above `plan_max_height`, so this controller drives the ramp
and the curb and then stops in front of them. The earlier course is
`--set terrain.course_ramp_angle_deg=10 --set terrain.course_stair_steps=2
--set terrain.course_stair_height=0.1` in `tools/run_headless.py`.

What changed since round 1, each measured on a 100-run subset (seeds 0 to
4, 0.4 and 1.0 m/s; round 1 scores 79):

- **The edge just stepped is never taken for the next one**, and the
  speed reference is acceleration limited: 89. Before, the executor
  could pick the riser it had just climbed as its next step (the wheel
  stands centimetres past it and the map position jitters), set its
  stance 13 cm backward and roll off: that was the "second step after a
  ramp". And a 1.0 m/s command from rest on a tread rolled the wheel back
  off it: that, not the drop at the far end, was the curb failing from a
  4WD start at 1.0 m/s.
- **Landing 4 cm on to the tread** where the stance range allows: 93.
- **Edge guard**: 95. It is what fixed the drops reached at speed.
- **The rest** (stance approach with integral action and braking that
  allows for the base's lag, the guard taking the stepped edge from the
  step geometry instead of the map, a gentler start next to an edge, no
  flip on an edge, the mass estimate): 100.

Where it still fails: 11 falls in 600 runs (7 from a 4WD start, 10 of
them at 0.4 or 1.0 m/s), and 5 of 30 on the course. The one failure
traced (curb, 4WD start, seed 7) is the landed wheel lifting off again
early in the weight transfer.

### Flat ground and ramps

Flat scenarios (balance, drive, transition, pushes, flip): 120 of 120
over five seeds, as before.

Ramps: 30 of 30 at 10° and at 15°, as before. Tracking on the 10° ramp
at 0.4 m/s is unchanged from round 1: after a 2 s hold mid-slope the
position error is 0.2 cm in 4WD and 4.0 cm in 2WD (8.4 cm and 18.5 cm
with the old flat-ground prediction).

### Wrong plant (0.4 m/s, seeds 0 to 4, both start modes)

The simulated plant is changed; the controller keeps its configuration.

| Change | Stairs (of 10), round 1 | Stairs, now | Curb (of 10), round 1 | Curb, now |
|--------|------|------|------|------|
| Body 10% lighter | 0 | 10 | 2 | 10 |
| Body 10% heavier | 1 | 3 | 10 | 10 |
| Friction 0.5 (modelled 0.7) | 10 | 10 | 10 | 10 |
| Friction 1.0 | 10 | 10 | 10 | 10 |
| Probe noise 3 mm rms | 10 | 9 | 10 | 10 |

(The round 1 friction and noise rows are taken from its own document;
the mass rows were re-run with the current scoring.) The mass
estimate reads 0.90 and 1.10 for the two bodies by the end of the first
weight transfer, and within 2 to 3% of that by the end of the first
sweep. The lighter body is solved. The heavier one is not, on stairs:
with the right mass in the model the landed wheel still lifts off early
in the transfer, the same failure as above, and far more often than at
the nominal mass.

### What the checks got wrong in round 1

- **15 cm risers never worked.** Round 1 reported 24 of 30 on a 15 cm
  curb. In those runs the robot got over the edge and then raced off out
  of control (41 m in 20 s at a 0.2 m/s command); the curb scenario only
  asked whether it had been on top. Runs like that now count as failures
  (`RAN`), and `tools/plan_step.py` fails a replay that reaches the far
  side without staying within 6° and 6 cm of its plan (the 15 cm replay
  "completed" 22° and 85 cm off it).
- **Single runs mislead.** Faster phase rates passed the seeds they
  were first tried on and then lost between 4% and 54% of 80 runs.

### What the baseline showed about the old step logic

The hand-written step manoeuvres (4WD lean and roll, 2WD partial flip,
`stair_strategy = 'legacy'`) and the PID balance controller were removed
in December 2026; they are in the git history up to commit `6efbbab`.
What they showed, for the record:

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
  stair nose with the wheels spinning. On the terrain set above it
  scores 59 of 300.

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

## Sampling planner (`sampling_planner.py`, experimental)

A second way to take a step, after DeepMind's MuJoCo MPC, run by
`tools/sample_step.py`: the stock controller drives to the stance in
front of the first riser, and from there the sampler drives the actuators
directly. (The same sampler as the whole controller is the next section.)

- **Method: predictive sampling.** The plan is a spline of the two inputs
  `[u_d, u_t]` (3 knots over 0.5 s). Every 10 ms of simulated time, 32
  noisy copies are rolled out on the full MuJoCo scene (`mujoco.rollout`)
  from the current state, and the cheapest becomes the plan. Nothing
  inside a rollout is closed-loop; feedback comes from replanning.
- **Cost: a goal and a balance term, no path** (`ReachCost`). The goal is
  the centre of mass 25 cm beyond the edge of the first level long enough
  to rest on two wheel pairs, with the hub at its resting height there.
  The balance term is the distance of the capture point (centre of mass
  plus 0.2 s of its velocity) from the support, the span between the
  wheels on the ground. Small costs on body tilt, speed, cluster spin and
  torque complete it. Distances use a smooth absolute value.
- **Left/right corrections** (`SideSync`): the sampler commands both sides
  equally, so the controller's yaw PI and hub difference PD run on top.
  Without them the two clusters drift 120° apart within seconds.

Results (10 sampler seeds per case, no falls unless stated):

| Case | Success | Time |
|---|---|---|
| 10 cm riser | 10 of 10 | 1.6 to 4.1 s |
| 10 cm drop | 9 of 10 | 1.3 to 3.1 s |
| 4 steps up, 20 cm treads | 10 of 10 | 5.3 to 22.5 s for the flight |
| 2 steps down, 20 cm treads | 10 of 10 | 1.4 to 2.1 s for the flight |

With a 0.3 s horizon (before the staircase runs showed it too short): a
5 cm riser 7 of 10, 12 cm 10 of 10, 15 cm 9 of 10 (one fall), body 10%
lighter 6 of 10, 10% heavier 9 of 10, friction 0.5 7 of 10. The misses
balance against the riser and never start the climb.

Limits:

- **It plans from the simulator's true state on the exact terrain**, with
  the nominal model. It is an upper bound, not a controller for the robot.
- **Not real time:** 70 to 86 ms per plan on 7 threads, 7 to 9 times
  slower than real time. No planner time step coarser than the
  simulator's passed `sample_step.py --check-model`.
- **Every run ends resting on two wheel pairs (4WD).** Standing on one
  pair on a 20 cm tread was not achieved (0 of 10): the robot parks
  astride the step, which is statically stable.
- **It keeps injecting torque noise at rest**; the one drop miss was a
  body tipped 14° at the final check after it had come to rest.
- Tried and removed: costs that follow the static step plan or its key
  poses with a 0.8 s horizon (no completed step), and a cost rewarding a
  wheel on the next level (the robot holds a wheel up and stalls).

## Sampling controller (`control_sampling.py`, experimental)

The same sampler as the whole controller, `config.sim.controller =
'sampling'` (`--controller sampling`): balancing, driving, ramps, steps
and stairs with one planner and one cost, no step plan, no contact mode
and no manoeuvre. State of the work and what is next:
`docs/plans/SAMPLING_CONTROLLER_PLAN.md`.

- **What is commanded moves the goal of the cost** (`DriveCost`): the
  velocity command moves a goal point for the centre of mass (never more
  than 0.4 m from the robot, and not past a riser or drop taller than
  15 cm); the drive mode sets the standing height asked for. The other
  terms are those of `ReachCost`.
- **Feedback inside the rollouts** (`Servo`). The plan is a drive torque
  and a hub angle, `[u_ff, phi_ref]`; every rollout, and the robot
  between plans, runs `u_d = u_ff + k_b * off` (`off`: how far the
  capture point lies outside the support) and a position servo on the
  hub. Without it the sampler could not stand on one wheel pair. With it
  the horizon is 0.8 s: at 0.5 s no riser was climbed (0 of 20 on every
  scenario with one), because the servo that holds 2WD also stops the
  cluster tumbling over an edge and the plan must see the far side.
- **Stance.** 4WD is asked of the planner only where the level under the
  robot and under the goal is at least 0.45 m long; on shorter treads the
  stance is 2WD whatever the drive mode. While 4WD is asked, the support
  of the balance term reaches to the wheel that would land next, so the
  feedback does not hold the robot up on one pair.
- **Candidates.** Noise at widths 0.3, 1, 1 and 2, some on one setpoint
  only (with full noise on both in every candidate the robot wandered
  4.5° RMS at rest). While the robot is not in the stance asked for, fixed
  candidates are added: for the rise from 4WD to 2WD, the hub turned back
  0.2 rad and then on by 60°. The last step of a rollout counts once more,
  so that a move that ends well beats staying put.

Results (5 seeds, 0.4 m/s, both start modes; "open loop" is the same
controller without the feedback and the points above):

| | Sampling controller | Open loop |
|---|---|---|
| Terrain: `curb`, `stairs_updown`, `stairs_down`, `rampstairs`, `stairs`, `course`, `random`, `ramp4`, `ramp2` | 78 of 80, two falls | 70 of 80, no falls |
| `stairs` (hold the 20 cm top tread) | 10 of 10, standing in 2WD | 0 of 10, parked astride the last riser |
| Flat: the eight scenarios | 39 of 40, no falls | 20 of 40, no falls: it does not hold 2WD |
| `transition` (4WD, 2WD, 4WD) | 5 of 5 | 0 of 5: it never leaves 4WD |
| Curb of 5, 12 and 15 cm (3 seeds) | 6 of 6 each | |
| Body 10% lighter / heavier, friction 0.5: `curb`, `stairs_updown`, `stairs` (3 seeds) | 16 / 18 / 17 of 18 | |
| `stairs_updown` at 0.2 / 1.0 m/s (3 seeds) | 6 / 2 of 6 | |

Limits:

- **It plans from the simulator's true state on the exact terrain**, with
  the nominal model, like the step tool.
- **Not real time:** 76 ms per plan every 10 ms on 7 laptop threads,
  about 8 times slower than real time. Replanning every 20 ms lost stairs
  runs and fell.
- **On one wheel pair it stands tilted and restless:** about 9° RMS body
  pitch in the 2WD flat scenarios, against 0.3° to 2° for the MPC; in 4WD
  1° to 3°. Peak pitch on steps is 25° to 45°.
- **It falls now and then** (2 of 80 terrain runs; 4 of 6 on stairs at
  1.0 m/s), which the open-loop version, never balancing on one pair, did
  not.
- Planar: the yaw command works through `SideSync` only.

## Teacher and student (experimental)

The sampling controller is to be distilled into a small network that does
the same job in real time. The sampling controller is the teacher: it
need not be real time, and its actions are recorded as training data.
Measurements, and what is decided and what is not:
`docs/plans/SAMPLING_CONTROLLER_PLAN.md`, "Teacher and student".

For the teacher (off by default and set with `--set`, except the split,
which is on):

- **Torque continuity** (`mpc.sample_du_applied`, with `mpc.sample_w_du`
  raised). The cost's input-change term then also counts the change from
  the torques being applied to a plan's first ones. Without it nothing
  ties one plan to the last and the torques jump at every replan. At a
  weight that smooths the torques well the robot is held up at a curb;
  see the plan doc for the numbers.
- **iLQG polish** (`controllers/ilqg.py`, `mpc.sample_refine = 'ilqg'`).
  After each sampling round one step of iLQG from the sampler's winner,
  kept only if its rollout scores lower on the same cost. It works in the
  sampler's plan space (the `Servo` setpoints, one pair per 10 ms stage,
  the feedback law part of the dynamics), with MuJoCo's finite-difference
  derivatives and a Gauss-Newton model of `DriveCost`
  (`DriveCost.residuals`). The plan is then held per stage instead of as
  three spline knots. `tools/check_ilqg.py` checks its model against
  rollouts.
- **More sampling rounds per replan** (`mpc.sample_iters`).
- **Prompt changes of stance** (`mpc.sample_w_stance`, 4 in the data
  recorded from 29 December). On open floor, while the stance is not the
  one asked, the hub height at a rollout's end counts that many times
  more, and the swing candidates are one move anchored when first
  offered instead of started again at every replan. Without it the
  sampler rises from rest only once the robot is moving (about 4 s in
  `transition`) and, asked down, can stay balanced on one pair; a
  network trained on that learns to stay.
- **Changes of stance without leaning** (`mpc.sample_split`, on by
  default since 29 December; the iLQG polish is not built for it and
  needs it off). The
  planner commands both sides equally, and `SideSync` holds the two hubs
  at the same angle, so the one way it had to change stance on level
  ground was the swing: lean the body over one wheel pair and turn both
  clusters up under it. With this option the two clusters can also turn
  opposite ways, 60 degrees each (a "split move"). The two hub torques'
  reactions on the body cancel, so the body stays upright and the robot
  rises or comes down where it stands; the clusters then differ by 120
  degrees more, which is the same stance.
  - There is a third input, a hub torque added on the left and taken on
    the right. `Servo` gives it, as a PD on half the left/right hub
    difference (in place of `SideSync`'s), also inside rollouts.
  - The move is a fixed 0.4 s ramp of that setpoint (`split_ramp`),
    owned by the controller. At every replan one candidate, the plan
    itself with the move started now, is rolled out, and the move starts
    when it is the cheapest; it then runs to its end.
  - It may start only where the controller allows
    (`GoalDrivenController.split_allowed`): the stance is not the one
    asked, open floor (no edge within `sample_lead`), the robot straight
    (body pitch and cluster angle within `sample_split_straight` of a
    stance), no move on, and 0.5 s after the last. A move keeps whatever
    lean there is, so for a tilted robot the swing is the move.
  - The balance term takes the support in the robot's midplane, the
    mean of the two sides' spans: half way through the move the left
    cluster stands on its front wheel and the right one on its rear
    wheel, and the support is the point between them, under the hub.
  - Nothing forces the change: the stance asked stays a preference of
    the cost (the hub height term). At rest and straight the move costs
    nothing and is taken at once (0.16 s up with 1 degree of pitch;
    the swing with `sample_w_stance` takes 0.42 s and leans 20 degrees);
    driving at 0.4 m/s it is taken in about half the runs.
  - `tools/run_headless.py shift` asks for changes of stance while
    driving and just after pushes.
  - With it the sampler's standard sweeps are flat 40/40 and terrain
    80/80, and on one wheel pair it stands upright (0.3 degrees RMS
    against 10).
- **The linear MPC's law on open floor** (`mpc.sample_nominal`,
  `NominalLaw` in `sampling_planner.py`). The sampler is a random search
  redone 100 times a second, so its torques are restless even where the
  answer is simple, and a network that copies it wobbles. The linear MPC
  does not. `NominalLaw` is the law that MPC reduces to while no limit
  is active: an LQR on the MPC's own state
  `[s, s_dot, theta, theta_dot, lambda, lambda_dot]` and the last
  torques, with the MPC's weights (`q_diag`, `r_diag`, and `rd_diag` on
  the change of torque), one gain for 4WD and one for one wheel pair,
  from `PlanarPlant.linearize` at the 10 ms period of the feedback. It
  is clipped to the torque limits and, in 4WD, the tipping limit. Its
  reference is the sampling controller's goal point and the speed that
  point moves at.
  - `'only'`: the law drives alone, with no search (faster than real
    time; flat ground only, it knows nothing of edges).
  - `'on'`: one rollout of every replan runs the law over the whole
    horizon and is scored on the same `DriveCost` as the plans. The law
    drives unless the best plan is cheaper by more than
    `sample_nominal_margin` (0.7) of the law's cost and by more than
    `sample_nominal_floor` (0.5), and takes over again at half that.
    It is on offer only on open floor (no edge within `sample_lead`),
    in the stance asked, and with no split move on: near edges and for
    changes of stance the teacher is the sampler as before. While the
    law drives, the robot's torques are the law on the state as it is,
    every 10 ms.
  - `sample_nominal_every`: while the law drives and stays on offer the
    search runs only every that many replans (10 measured: the flat
    sweep takes 5 minutes instead of about 20, with the same results).
  - `sample_nominal_drop` (0.8 m): resting on two wheel pairs, the law
    is also withheld that near an edge the robot stands on the high side
    of. Handed over only 0.4 m before a drop, `stairs_down` from 4WD
    fell 3 times in 35; with this rule, as without the law, never.
  - `mpc.sample_edge_anchor` (off by default): the law follows its goal
    point about 0.15 m behind while the command speeds up, and when the
    sampler takes over 0.4 m before an edge it chases that lag (hub
    speed 0.9 to 1.3 m/s, 15 to 20 degrees of lean) and can fall at the
    edge. With the option the goal and its target start again at the
    robot's centre of mass when an edge comes within `sample_lead`. It
    is part of the goal logic (`GoalDrivenController._move_goal`), which
    teacher and network share: a recording notes it (`anchor` in its
    meta), `tools/train_policy.py` writes it into the network's file,
    and the `policy` controller sets it from that file.
  - With `'off'` the controller is the committed one to the digit.
  - The law's rollout reads the stance from each cluster on its own
    (after a split move the two stand 120 degrees apart, and their mean
    reads as the other stance).
  - Not built into the iLQG polish.
- `tools/label_noise.py` measures the teacher's actions as labels: their
  spread when the same state is asked again with other noise, and their
  change from one plan to the next, by regime.

The data and the student:

- **Record.** `GoalDrivenController` (the base of the sampling controller,
  in `control_sampling.py`) keeps every action: simulator state, the
  network's inputs, goal, stance asked, the sampler's setpoints and
  torques. `tools/run_headless.py --record DIR` writes one `.npz` per
  run; the `mixed` scenario is a random terrain driven with speeds,
  stops, pushes and mode changes drawn from the seed, and `roam` is the
  same on flat ground. `surge` is hard acceleration and braking on flat
  ground: for 20 s the command jumps every 1 to 2.5 s between 0, the
  speed given (`--speed`, the gamepad's limit is 1.0 m/s), half of it
  backward and speeds between; the commands depend only on the seed, so
  every controller gets the same ones. Every run reports `turn`, the
  furthest a cluster turned from where it started (120 degrees is one
  flip of the triplet); the sweep table shows the largest.
- **Inputs** (`controllers/policy_obs.py`, 20 numbers): body pitch and
  rate, speed (both in the robot's own vertical plane, whichever way it
  has turned), cluster angle (as `sin 3c`, `cos 3c`) and rate, hub height,
  goal offset, speed and stance asked, the two nearest edges ahead and
  behind (distance and height), ground slope under the hub and at the
  goal. From the simulator's true state and the configured terrain, as
  the teacher's. A network for `mpc.sample_split` has three more (the
  left/right hub difference as `sin 6psi`, `cos 6psi`, and its rate),
  its cluster angle is the left cluster's, and it has a third output:
  above 0.5 it starts a split move, under the controller's rules (the
  ramp and the torque that follows it are the controller's, not the
  network's). Its label is 1 where the sampler would start a move or
  has one on with the hub not yet at the height asked. `tools/train_policy.py`
  trains such a network when any run in its data was recorded with the
  option (older runs are brought along; `--pending` leaves out their
  changes of stance on open floor, `--boost` weights the rows with the
  label on), and the `policy` controller reads from the weights' file
  which kind it runs.
- **Network.** MLP, ELU, tanh output: the torques `[u_d, u_t]` as
  fractions of their limits, every 10 ms. `tools/train_policy.py` trains
  it with PyTorch (`requirements-train.txt`) and writes an `.npz` that
  `policy_obs.Policy` runs with numpy. `--legacy` and `--waiting` name
  the directories recorded before the heading and stance fixes of 29
  December, whose stale rows are left out. A recording notes whether
  its teacher had the linear law (`nominal` in its meta); when any run
  in the data did, the other runs keep only the rows that teacher
  leaves to the sampler (within 0.4 m of an edge, or not in the stance
  asked; `--keep-floor` keeps all). A network's run seeds mostly
  repeat one outcome: compare networks over training seeds (`--seed`).
- **Controllers** (`control_policy.py`). `policy`: the network drives;
  the goal logic and `SideSync` are the sampling controller's. `dagger`:
  the sampler labels every tick while the network drives a share of the
  time (`mpc.dagger_beta`), to record the states the network gets into.

## Sign conventions for outputs

Positive drive torque drives forward; positive hub torque increases the
hub joint angle (bottom wheel moves forward). Yaw follows the existing
convention: `left = u_d/2 − corr`, `right = u_d/2 + corr`.

## Limits and open points

- **Speed.** A step takes about 4.7 s (7.1 s before); the mixed course
  (ramp, curb up and down, two steps up and two down, 7.5 m) takes about
  60 s at a 0.4 m/s command. The weight transfer sets the floor, see
  "What limits the speed of a step".
- **Riser height: 3 to 10 cm**, up and down. Taller edges are not
  attempted: the robot stops in front. An earlier version of this
  document said 15 cm worked most of the time. It did not: those runs got
  over the edge and then ran away out of control, which the scoring then
  counted as a pass (see Results). 12 cm works 23 times in 30.
- **The start of the weight transfer** is not planned (the new wheel lands
  unloaded). The landed wheel lifting off again there is the failure
  behind the one fall traced at nominal mass and behind the heavier body
  failing on stairs.
- **Mass.** The estimate is right for a body 10% lighter or heavier, and
  the lighter body then climbs like the nominal one; the heavier one
  still fails 7 times in 10 on stairs (see Results). The estimate reads
  2 to 3% high while the leg sweeps (ignored inside a 3.5% deadband) and
  is not learned while driving. Until it has been measured once, the
  first sweep runs at the slow rate.
- **Map position after a step** is 1 to 2 cm off until the next edge
  comes into view (dead reckoning through the step), and it jitters by
  the 1 cm ray spacing. The stance approach and the edge guard are built
  to tolerate that; a 1 cm stance window would not be.
- **A robot that has fallen back off a step** on to two wheels per side
  is not recovered: the event layer still believes it is in 2WD.
- **Planar only.** A curb approached at an angle, or anything that rolls
  the robot, is outside the model.
- **Steps on a slope** are not planned; steps on a level stretch after a
  ramp are.
- **Plan time.** 0.1 to 0.6 s per riser height and mass bin depending on
  machine load (cached), about 1 s more with `plan_dynamic`; the
  simulation does not charge for it.
- No EKF, and no embedded code generation.

## Tuning knobs (`config.py`, `MPCConfig`)

`q_diag`, `r_diag`, `rd_diag` set the actuator allocation; raising the
leg weight makes the hub hold the leg stiffer, raising `r_diag[1]` pushes
pitch correction onto the wheels. `theta_soft_limit` bounds the lean the
MPC will plan. `ltv_enabled`, `slope_enabled`, `contact_rows` switch the
time-varying prediction, the slope model and the contact rows.

Planned steps: `plan_rate`, `plan_rate_sweep`, `plan_rate_transfer`,
`plan_rate_rise` (phase speeds), `plan_plate_offset`, `plan_plate_margin`,
`plan_land_margin`, `plan_land_prefer` (where to stand),
`plan_lean_margin` (where the weight transfer stops), `plan_q_position`,
`plan_q_velocity` (how firmly the stance wheel is held),
`plan_lag_tolerance` (phase clock), `plan_approach_ki`, `plan_brake_lag`
(stance approach), `plan_min_height`, `plan_max_height`,
`plan_level_tolerance_deg`, `plan_normal_min` (load kept on both wheels
in the double stance), `plan_lift_angle_deg` (re-landing, off),
`plan_dynamic` and `plan_dyn_*` (optimised transfer, off).

Around steps: `edge_guard`, `edge_guard_reach`, `edge_guard_margin`,
`edge_guard_clearance`, `edge_guard_gain`, `edge_guard_full_accel`;
`accel_limit`; `mass_estimate`, `mass_bin`, `mass_deadband`.
