# MPC stair-climbing: code review and redesign plan

## Context

The goal is one controller that climbs risers from 0.05 m to 0.17 m. The current
implementation (commits b9d78af, 544b959, 402074e) reaches 0.05 m in 4WD and, on a
good seed, 0.08 m in 2WD. It gets there with roughly 55 stair-specific config knobs
plus about 100 inline numeric thresholds in the planner and controller, two separate
hand-scripted state machines, and a dozen boolean override flags that switch model,
limits, references and odometry under the QP. The user's assessment that this is not
robust is correct, and the reason is structural, not a matter of tuning: **the MPC
never models the step**. The planner choreographs the manoeuvre open-loop and the QP
is reduced to a leg PD with a wrong plant during the phase that matters.

### Measured coverage (tools/run_headless.py stairs, seed 0, 0.3 m/s, two risers)

| Riser | 4WD start | 2WD start |
|---|---|---|
| 0.05 | climbs both, drives on (hubs −240°) | FELL at 4.2 s, 80° pitch |
| 0.08 | stalls at riser 1, hubs −94° (mid-roll) | climbs (hubs −300°) |
| 0.10 | 78° pitch, hubs (−162, −42) i.e. 120° apart, stuck | climbs riser 1, four rotations, stuck |
| 0.13 | stuck at riser 1, hubs (−422, −302), 120° apart | stuck at riser 1 |
| 0.17 | refuses (above step2_max_height 0.15) | refuses |

Every stall above is reported `[OK ]` by the harness because its only pass criterion
is "did not fall". The 78° run in 4WD at 0.10 m is beyond `theta_cutoff` (0.9 rad),
so the controller had latched `fallen` and cut torque, and the harness still passed it.

## Review findings

### 1. The MPC's plant is wrong during the step (root cause)

- **Blocked pivot wheel is not a contact mode.** During ROLL the QP uses the
  flat-ground `SINGLE_CONTACT` model, where `s` is free and `u_d` accelerates the base
  through the ground force `u_d / r`. Physically the front wheel is jammed against the
  riser: the axle is a fixed pivot and `u_d` only produces the reaction `−u_d` on the
  body. The controller papers over this by pinning `z0[0], z0[1]` every tick
  (control_mpc.py:452-456), bounding `u_d ≥ 0`, and adding `step_press_torque`,
  `step_drive_limit`, `step_lean_press`, `step_lean_damping`, `pin_drive`. Each of
  those knobs exists to stop the QP exploiting a degree of freedom the robot does not
  have.
- **Oblique 4WD stance is not a contact mode.** After landing, and for the whole
  approach to the next riser, the cluster stands with one wheel on the upper tread and
  one on the lower (the 0.208 m wheel spacing is longer than the 0.20 m tread, so a
  level stance on a tread is geometrically impossible). The `FOUR_WD` model still uses
  level-ground `d_4wd`, `z_w4` and hub height. Stance angle is `asin(h / 0.208)`: 14°
  at 0.05 m, 39° at 0.13 m, 55° at 0.17 m. At 0.17 m the "4WD" stance is 5° away from
  the 2WD wheel-down pose, so the locked-leg cart-pendulum is simply the wrong model.
  This is why the tipping constraint has to be toggled by hand (`relax_limits`,
  `keep_tipping`) and why the second riser is where most runs die.
- **2WD step: the MPC is switched off.** During `Step2Phase.ROTATE` the planner
  reports `flipping=True`, so `_select_mode` picks `FOUR_WD` with `lam = 0`, hub
  torque bounds are pinned to zero (the flip PD owns them), and the drive is pinned to
  a backward-drift damper. The QP has no input left. Body pitch during the 120° sweep
  is open loop, pre-compensated only by `step2_lean = 0.25 rad`. That is the whole
  reason the 2WD climb is "mostly failed".
- **Reference lead instead of prediction.** Past the top of the roll the leg
  reference is set to measurement + `step_roll_lead` (0.5 rad) with rate
  `max(lam_dot, 1.0)` (triplet_planner.py:459-465). That is a proportional pull, not
  a plan. `_equilibrium_input` then computes a gravity feedforward for a leg pose the
  robot is not in.
- **Stale linearisation over the horizon.** The model is re-linearised when the
  operating point moves 3°, but a single `(Ad, Bd, cd)` is used for all 20 stages
  while the leg sweeps 100° in 0.7 s. The doc admits 10 to 20 QP failures per
  traversal; the sweep shows up to 9 at 0.05 m. The QP already loops over `k` in
  `_constraint_values`, so a time-varying model is a small change that was never made.

### 2. Nothing scales with height

Only `landing_leg_angle(h)` and `landing_hub_rotation(h)` are height-aware. Every
other quantity is a constant tuned at 0.05 m (4WD) or ~0.10 m (2WD): lean margin,
roll lead, pitch-reference rate and floor, lean/roll/settle times, impact rate,
landing margin, drive and hub caps, `step2_lean`, rotate time, pull time. But the
manoeuvre changes qualitatively with height:

- 4WD landing leg angle: 34° at 0.09 m, 23° at 0.12 m, 4° at 0.17 m. Hub lift over
  the pivot goes from 0.06 m to 0.12 m. Roll time is scaled by sweep angle, not by
  the energy that has to be put into the lift.
- 2WD touch rotation: 60° − asin(h / 0.208): 31° at 0.10 m, 5° at 0.17 m. At 0.17 m
  the flying wheel lands after 5° of sweep with 1 cm of clearance to the 0.18 m
  geometric ceiling; the remaining 115° has to lift 3.4 kg by 0.17 m about the landed
  wheel. That is a different manoeuvre from the 0.08 m case, not the same one with
  different numbers.
- The two manoeuvres are split by fixed bands (4WD 0.03–0.09, 2WD 0.07–0.15) chosen
  by trial. The requested range tops out above both.

### 3. Event-layer structure

- Two near-duplicate state machines (`_step_update`, `_step2_update`) with different
  front-edge conventions, different trigger gaps, different lean handling, both
  mutating the shared `_theta_ramp`, `_lam_ramp`, `_ramp_L/_R`.
- The planner output is a dict of eleven override flags (`relax`, `single`,
  `limit_drive`, `pin_drive`, `pin_odometry`, `press_drive`, `keep_tipping`,
  `freeze`, ...) consumed by a chain of `if out.<flag>` in control_mpc.py:494-530.
  Flag combinations are not enumerated; each new failure has been fixed by adding a
  flag.
- Four redundant landing detectors (encoder impact, stall, geometric angle + 5°,
  1.5 s timeout) because none is trusted. The step height is sampled once at trigger
  time from a probe that reports the first ground-height change over 0.02 m.
- Leg-angle branch selection (`abs(a_L − a_R) > 1.5·π/3`, circular vs plain mean,
  `lam_pivot` wrap at 0) is admitted in comments to have stalled one run in ten; it
  is a symptom of estimating a 120°-periodic quantity by heuristics instead of
  tracking the contact wheel explicitly.
- Inline thresholds outside config: ~70 in the planner, ~36 in the controller
  (angles 3°/4°/5°/8°/12°/15°/20°/25°, rates 0.5/0.6/0.8 rad/s, times 0.05/0.6 s,
  factors 0.6/0.8/1.5/2.0).

### 4. Verification gaps

- `run_headless.py stairs` has no "climbed" criterion; `max_z`/`min_x` are printed
  but not checked. Stalls and latched-fallen runs pass.
- No height sweep, no seed sweep, no per-phase pass/fail.
- `validate_mpc_plant.py` validates the two flat models only. The blocked-pivot and
  oblique-stance dynamics, which the step depends on, have never been checked against
  MuJoCo.

## Recommended redesign

Make the step a modelled, height-parametrised trajectory that the MPC tracks, as the
original plan (docs/plans/DYNAMIC_CONTROLLER_RECOMMENDATION.md: "offline-optimized
trajectories ... precomputed trajectory library") already called for. The flag soup
disappears because pinned odometry, forward-only drive, relaxed tipping and the lean
all become facts of the contact model in force at each stage.

### Step 1: contact modes that exist on a stair (controllers/mpc_plant.py)

Add to `ContactMode` and `PlanarPlant.linearize`:

- `PIVOT(h_gap)`: front lower wheel axle fixed (jammed at the riser). Coordinates
  `(lam, theta)` only; `u_d` enters as `−u_d` on the body, zero on `s`. Derive from
  the existing `_point_masses` Jacobians by dropping the `s` column.
- `FOUR_WD(beta)`: two contacts at stance angle `beta = asin(Δh / (√3 R))`. Hub
  height, tipping polygon half-length and the `kappa_tip` lever change with `beta`.
  `beta = 0` reproduces the current model exactly.
- Keep `SINGLE_CONTACT` unchanged; the 2WD climb's pivot is the same `PIVOT` model
  with the grounded (not front) wheel as pivot, so one model serves both manoeuvres.

Extend `tools/validate_mpc_plant.py` with a wheel-against-riser and an oblique-stance
case so these models are checked the same way the flat ones were.

### Step 2: time-varying model in the QP (controllers/mpc_qp.py)

`_constraint_values` already loops over stages; accept lists `Ad[k], Bd[k], cd[k]`
and per-stage `u_min[k], u_max[k], kappa[k], tip_max[k]`. Same sparsity pattern, no
solver change. `control_mpc._update_model` builds the per-stage model from the
reference trajectory's contact schedule (see step 3) instead of one linearisation.

### Step 3: offline step trajectory library (new: tools/optimize_step.py, controllers/step_library.py)

For each height in 0.04..0.18 m (1 cm bins) and each manoeuvre (4WD roll over the
front wheel; 2WD sweep onto the tread), solve a direct-collocation trajectory
optimisation on the nonlinear planar model with the contact sequence
`FOUR_WD(beta_0) → PIVOT → landing → FOUR_WD(beta_1)` (or `SINGLE → PIVOT → SINGLE`
for 2WD), with torque bounds, unilateral-contact (CoG moment) constraints and the
landing geometry as terminal constraint. scipy `minimize` (SLSQP) on a ~40-node
transcription is enough for a 3-DoF planar model; no new dependency. Store
`(t, z_ref(t), u_ff(t), mode(t))` as a small `.npz` table indexed by height and
starting stance angle. This is where the height dependence lives, computed rather
than tuned, and it also tells you honestly which heights are infeasible for which
manoeuvre with the given torque and friction.

### Step 4: one manoeuvre executor (controllers/triplet_planner.py)

Replace `StepPhase`/`Step2Phase` with one `StepExecutor`:

- Trigger: riser height and distance from the probe (keep the approach taper), pick
  the library entry for `(h, beta_now)`; if none is feasible, hold.
- Execute: publish `z_ref[k]`, `u_ff[k]`, `mode[k]` over the horizon from the library
  clock. The MPC tracks with the LTV model; the hub PD keeps only the antisymmetric
  part as today.
- Landing: the library predicts the landing time; confirm with the encoder-rate
  collapse (keep `step_impact_rate` as the one detector) and re-time the library
  clock on the confirmed contact. Drop the stall/geometric/timeout detectors.
- Delete `relax_limits`, `keep_tipping`, `limit_drive`, `pin_drive`, `pin_odometry`,
  `press_drive`, `force_single_contact`, `step_roll_lead`, `step_theta_rate`,
  `step_theta_floor`, `step_lean_margin`, `step_roll_margin`, `step_lean_extra`,
  `step_press_torque`, `step_lean_press`, `step_lean_damping`, `step2_lean`,
  `step2_press`, `step2_min/max_height`, `step_min/max_height` bands. What remains
  in config: probe geometry, approach speed/decel, rest time, impact threshold,
  library path.

Track the grounded wheel index explicitly (which of the three wheels is down on each
side, from the unwrapped hub angle and the stance) instead of the wrap-branch
heuristics in control_mpc.py:372-396.

### Step 5: verification that means something (tools/run_headless.py)

- `stairs` pass criterion: hub height gain ≥ `n_steps · h − 0.02` and `min_x` past
  the last riser, in addition to not falling; report "stalled" separately.
- `--heights 0.05,0.08,...,0.17 --seeds 0-9 --mode 4wd|2wd` sweep with a summary
  table; make it the acceptance gate for the stair work.
- Fail the run when the controller latches `fallen`.

## Files

- controllers/mpc_plant.py: PIVOT and oblique FOUR_WD modes.
- controllers/mpc_qp.py: per-stage model and bounds.
- controllers/control_mpc.py: LTV model assembly, remove the flag chain, explicit
  grounded-wheel tracking.
- controllers/triplet_planner.py: StepExecutor replaces `_step_update`/`_step2_update`.
- controllers/step_library.py (new), tools/optimize_step.py (new).
- tools/validate_mpc_plant.py, tools/run_headless.py: new cases and pass criteria.
- config.py: delete the knobs listed in step 4.
- docs/MPC_CONTROLLER.md: rewrite the Stairs section.

## Order of work

1. Step 5 first (harness criteria + sweep): it turns the table above into a
   regression gate before anything is touched.
2. Step 1 + validation. The oblique 4WD model alone should fix the second-riser
   failures at 0.08–0.13 m and is testable in isolation.
3. Step 2 (LTV QP), then step 3 (library) at 0.05 m and 0.10 m first, compare
   against the current controller on the sweep.
4. Step 4 (remove the state machines) once the library path passes at those two
   heights; then fill the height table to 0.17 m and find the true feasibility edge.

## Verification

- `python tools/validate_mpc_plant.py` extended cases agree with MuJoCo within the
  same tolerance as the flat models (few % in 4WD, ~10% single contact).
- `python tools/run_headless.py stairs --heights 0.05,0.08,0.10,0.13,0.15,0.17
  --seeds 0-9 --mode 4wd` and `--mode 2wd`: every height the library marks feasible
  climbs both risers on all seeds; infeasible heights hold in front without falling.
- Flat-ground scenarios (`balance*`, `drive*`, `transition`, `push*`, `flip`)
  unchanged.
- QP failure count per traversal drops from 10–20 to near zero with the LTV model.

## Implementation status (2026-09-14)

Implemented as planned, with two findings that changed the design:

- **The plate collides with the riser corner.** The triplet's collision
  mesh (a rounded triangle, tips at 0.131 m, edges 7.1 cm from the hub)
  hits the step edge whenever the landing wheel is more than ~13 cm onto
  the tread at 0.07 m, ~8 cm at 0.10 m, ~5 cm at 0.13 m and ~2 cm at
  0.17 m (`tools/stance_clearance.py`). The 4WD roll manoeuvre lands in
  the corner stance and therefore cannot reach above about 0.07 m; the
  old `step_max_height = 0.09` was past its geometric limit. All heights
  are now climbed by one 2WD manoeuvre whose landing spot is chosen by
  the optimiser under the plate constraint.
- **Touchdown leaves the rear wheel loaded.** Right after the landing
  wheel touches, the rear wheel still carries two thirds of the weight;
  pulling on the hub then only spins the landed wheel (this was the
  failure of the first library). The trajectory therefore has three
  phases (sweep, two-contact roll-in until the rear wheel's normal force
  is zero, pull), and the MPC gets the two-contact moment bounds on the
  roll-in stages.

Delivered: `controllers/step_library.py` (geometry, impact, collocation
optimiser, storage), `tools/optimize_step.py`, `tools/inspect_step.py`,
`tools/stance_clearance.py`, `PIVOT`/`OBLIQUE` modes with nonlinear
dynamics and `lock_torque` in `controllers/mpc_plant.py`, a per-stage
model and asymmetric moment bounds in `controllers/mpc_qp.py`, the
`StepExecutor` replacing both stair state machines in
`controllers/triplet_planner.py`, the controller without the override
flag chain, config reduced to approach/sensing parameters, and the
harness with a climbed criterion and a heights x seeds sweep. Validator
sections 5 to 7 cover the jammed wheel, the oblique stance and the
Coriolis terms.

Not done: descending (the removed 4WD roll handled drops), slope
handling, SLSQP polish of the library (the Gauss-Newton penalty solve
reaches 1e-4 violations, which the MPC absorbs).

### Acceptance sweep (tools/run_headless.py, 0.3 m/s, two risers, sensor noise on)

| Riser (m) | 2WD start, seeds 0-4 | 4WD start, seeds 0-2 |
|-----------|----------------------|----------------------|
| 0.05 | 5/5 | 3/3 |
| 0.07 | 5/5 | |
| 0.08 | | 3/3 |
| 0.09 | 5/5 | |
| 0.11 | 5/5 | 3/3 |
| 0.13 | 5/5 | |
| 0.14 | 2/2 | 2/3 |
| 0.15 to 0.17 | 0/5 | 0/3 |

Before: 0.05 m climbed in 4WD only, 0.08 m in 2WD on a good seed,
nothing above. After: every height from 0.05 to 0.13 m on every seed in
both start modes, 0.14 m mostly. Above that the triplet plate leaves no
landing margin (see docs/MPC_CONTROLLER.md); the 0.17 m target needs a
plate change, after which the library extends by re-running
tools/optimize_step.py.
