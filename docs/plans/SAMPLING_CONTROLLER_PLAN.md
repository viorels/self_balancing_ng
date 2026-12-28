# Sampling controller: plan and state of work

Written 27 December 2026, rewritten on the 28th after a session that
measured items 2, 3 and 5 on a rented machine and reworked them. It is
here to pick the work up in another session.
Branch `mpc4_sampling_no_plan`; everything below is uncommitted in the
working tree.

## Goal

Make the predictive sampler (after Yuval Tassa's talk "Predictive
Sampling: Real-time behavior synthesis with MuJoCo", MIT Robotics
seminar) handle more diverse scenarios than the single steps and
staircases it was built for. Seven improvements were agreed, to be
implemented and measured one at a time, in this order.

Constraints that stand:

- No tracked step plan. (Until 28 December also "sampling only, no
  iLQG" and "no learned parts": both lifted that day, see "Teacher and
  student" at the end.)
- Simulation only for now.
- 2WD (balancing on one wheel pair) is the primary stair-climbing mode.
- A change counts when a sweep says so, not a single run.

## Where each item stands

| # | Item | State |
|---|------|-------|
| 1 | The sampler as the whole controller, one cost for every terrain | Built and swept (27 December) |
| 2 | Feedback inside the rollouts | On by default, with a 0.8 s horizon. As first built (0.5 s) it climbed no riser |
| 3 | Better candidates than Gaussian noise | On by default: candidates at several noise widths and on one setpoint at a time, and fixed stance-change moves offered while a stance change is pending |
| 4 | Per-side inputs, heading in the cost (3D) | Not started |
| 5 | Stance (2WD or 4WD) as a parameter of the cost | Done for the planar case: 4WD is asked only where a level is long enough, the balance term knows the stance, both transitions work on level ground |
| 6 | Planner terrain from `TerrainMap`, estimated state, model variants | Not started. Wrong-plant baseline measured (below) |
| 7 | Real time | Not started. A 20 ms replan was measured and rejected; a plan takes 76 ms on the laptop |

## Results with the defaults as they are now

`--controller sampling` with nothing else set. 5 seeds, 0.4 m/s, on the
rented machine. "Open loop" is item 1's controller on the same checks and
the same machine (the switches listed under "What is built" set back).
Pitch is the mean over the runs of each run's peak and RMS body pitch,
2WD start first.

| Scenario | Now, 2WD start | Now, 4WD start | Peak / RMS pitch | Open loop, 2WD / 4WD start |
|---|---|---|---|---|
| `curb` 10 cm | 5/5 | 5/5 | 29° / 11°, 19° / 6° | 5/5, 5/5 |
| `stairs_updown` | 5/5 | 5/5 | 30° / 12°, 28° / 9° | 5/5, 5/5 |
| `stairs_down` | 5/5 | 4/5 (1 fall) | 16° / 9°, 33° / 10° | 5/5, 5/5 |
| `rampstairs` | 5/5 | 5/5 | 28° / 10°, 28° / 8° | 5/5, 5/5 |
| `stairs` (20 cm top tread) | 5/5 | 5/5 | 28° / 12°, 26° / 11° | 0/5, 0/5 |
| `course` | 4/5 (1 fall) | 5/5 | 39° / 10°, 34° / 8° | 5/5, 5/5 |
| `random` (terrain seeds 0 to 4) | 5/5 | 5/5 | 33° / 9°, 28° / 7° | 5/5, 5/5 |
| `ramp4` | | 5/5 | 14° / 3° | 5/5 |
| `ramp2` | 5/5 | | 25° / 10° | 5/5 |

Terrain total 78/80, two falls. Open loop: 70/80, no falls, with less
pitch (peak 10° to 26°, RMS 4° to 8°). `stairs`, which the open-loop
controller never finished, now ends standing in 2WD on its 20 cm top
tread from either start mode. The runs are also quicker: `course` 21.5 s
against 26 s, `rampstairs` 11.5 s against 18.6 s, `stairs_updown` 9.1 s
against 12 to 13 s, `curb` 11.1 s against 12 to 15 s.

| Flat scenario | Now | Peak / RMS pitch | Open loop | Stock MPC (RMS pitch) |
|---|---|---|---|---|
| `balance4` | 5/5 | 4° / 1.1° | 5/5 | 5/5 (0.3°) |
| `drive4` | 5/5 | 11° / 2.4° | 5/5 | 5/5 (0.3°) |
| `push4` | 5/5 | 11° / 2.8° | 5/5 | 5/5 (0.4°) |
| `transition` (4WD, 2WD, 4WD) | 5/5 | 16° / 6.0° | 0/5 (never leaves 4WD) | 5/5 (1.3°) |
| `balance2` | 5/5 | 12° / 9.2° | 0/5 (ends in 4WD) | 5/5 (0.3°) |
| `drive2` | 4/5 (1 miss, ends tilted) | 19° / 8.9° | 0/5 (ends in 4WD) | 5/5 (2.0°) |
| `push2` | 5/5 | 14° / 9.7° | 0/5 (ends in 4WD) | 5/5 (1.8°) |
| `flip` | 5/5 (it only did not fall) | 20° / 9.6° | 5/5 | 5/5 (2.6°) |

Flat total 39/40, no falls. Open loop: 20/40, no falls, RMS pitch 3° to
5° (it rests on two wheel pairs throughout).

Outside the nominal case (3 seeds each, both start modes):

| Case | Result |
|---|---|
| Curb 5 cm, 12 cm, 15 cm | 6/6 each (peak pitch 16°, 31°, 45° from a 2WD start) |
| 0.2 m/s: `curb`, `stairs_updown` | 6/6, 6/6 |
| 1.0 m/s: `curb`, `stairs_updown` | 6/6, 2/6 (four falls) |
| Body 10% lighter: `curb`, `stairs_updown`, `stairs` | 6/6, 5/6, 5/6 (two falls) |
| Body 10% heavier, the same three | 6/6, 6/6, 6/6 |
| Friction 0.5, the same three | 6/6, 5/6 (one fall), 6/6 |

The planner's model stays nominal in the last three rows: this is the
baseline item 6 (model variants) would have to beat.

Cost of a plan: 76 ms on the laptop's 7 threads in the `performance`
profile, 7.8 times slower than real time (32 rollouts of 0.8 s, cut into
80 pieces for the feedback).

## What the session of 28 December found, in the order it was found

1. **`transition` was a false pass.** The runner only checked the mode at
   the end, and the scenario ends in 4WD: a robot that never left 4WD
   passed. Neither the open-loop sampler nor the feedback version rose to
   2WD at all. The runner now also requires 2WD just before the second
   toggle (`mid=` in the output). The stock MPC passes it. LQR falls in
   this scenario in the committed code too; that is not from this branch.
2. **Feedback as first built (0.5 s horizon): flat 80/80 over 10 seeds,
   terrain 45/160.** Ramps and `stairs_down` passed every time; no run
   climbed a riser (`curb`, `stairs_updown`, `stairs`, `rampstairs`,
   `course` 0/20 each, `random` 5/20). Every one stopped standing in 2WD
   in front of the first riser. The hub servo that holds 2WD also stops
   the cluster tumbling over an edge, and half a second is too short for
   a plan to show the gain of a climb.
3. **A 0.8 s horizon climbs.** With the feedback the rollouts stay
   meaningful that long (open loop they did not). 5 knots at 0.5 s still
   climbs nothing; 5 knots at 0.8 s is wild (falls, 4WD scenarios ending
   in 2WD); 4 knots was no better than 3 (29 against 32 of 36). At
   0.65 s: `drive2` 3/6 and four falls on stairs.
4. **Stance changes need three things**, each measured:
   - *2WD to 4WD.* The feedback balanced the robot on one pair whatever
     was asked. Now, while 4WD is asked, the support of the balance term
     (cost and feedback) reaches to the wheel that would land next
     (`sample_rest4`): plain noise then finds the way down within a
     second.
   - *4WD to 2WD.* Every candidate that leaves 4WD costs about twice as
     much as staying over the horizon, and the old swing candidate ran
     away at 1.5 m/s. A search over hub profiles found one that ends
     upright and still in 2WD inside one rollout: the hub turned back
     0.2 rad at the first knot (the body leans over one wheel pair), on by
     60° at the second, and held. It is offered as a fixed candidate, and
     the last step of a rollout counts once more (`sample_w_terminal` 1)
     so that a move that ends well beats staying.
   - *Where to ask for 4WD.* A 4WD robot cannot rest on a 20 cm tread.
     The planner is asked for 4WD only where the level under the robot
     and under the goal is at least `sample_tread_long` (0.45 m); on
     shorter treads the stance is 2WD whatever the drive mode. `stairs`
     from a 4WD start went from 1/3 to passing.
5. **Fixed candidates offered all the time cause falls** (2 in 36).
   Offered only while the robot is not in the stance asked for (support
   wide against stance asked): 69/72, then 72/72 with the next point.
6. **The top of `stairs`.** The goal stopped 15 cm short of the far edge,
   which left 5 cm of a 20 cm tread. In 2WD it now stops 10 cm short
   (`sample_edge_stop_2wd`): `stairs` 12/12.
7. **A 20 ms replan is not enough.** Without the fixed candidates
   `stairs` 4/12 (10 ms: 9/12); with them two falls and a run that drove
   off the top in 72 (10 ms: none).
8. **Why the robot wandered at rest.** Every candidate carried full noise
   on both setpoints, so none could make a small correction without also
   kicking the body: errors grew until a large kick won. Candidates are
   now drawn at widths 0.3, 1, 1, 2 times the noise, and every second and
   third group of four moves one setpoint only (`sample_fb_ladder`). RMS
   pitch at rest in 4WD went from 4.5° to 1.1°, driving from 5.7° to
   2.4°, with 71/72 on the comparison set. A finer ladder (0.1, 0.3, 1,
   2) gave 0.5° at rest but 68/72 with two falls.

The comparison set behind points 3 to 8: `balance4 balance2 drive4 drive2
transition push2 curb stairs_updown stairs`, both start modes, 3 seeds at
first and 6 from point 5 on (72 runs).

## What is built

Item 1 (27 December), unchanged: `controllers/control_sampling.py`
(`SamplingBalanceController`, `config.sim.controller = 'sampling'`, reads
the simulator's true state through `attach_sim`), `DriveCost` with a goal
the controller keeps moving (`_move_goal`: never further than
`sample_lead` from the robot, not past an edge taller than
`sample_edge_max`), `SideSync` on top, the `random` terrain, and the
runner's stance checks, early end and per-run sweep lines.

Item 2 as first built: `Servo`. The plan is `[u_ff, phi_ref]` and

    u_d = u_ff + k_b * off
    u_t = kp * (phi_ref - phi) - kd * phi_dot

where `off` is how far the capture point lies outside the support. A
rollout is cut into pieces of `sample_fb_period` (10 ms); the controller
applies the same law, held the same way, between plans. Gains: `k_b`
50 Nm/m, base-speed lead 0.04 s, hub `kp` 20 Nm/rad, `kd` 1, plan noise
`[0.15 Nm, 0.15 rad]`.

Changes of 28 December, `controllers/sampling_planner.py`:

- `PlannerModel.room(d)`: length of the level at `d`.
  `PlannerModel.balance(..., rest4)`: the support also counts the lowest
  wheel off the ground.
- `SampledCost`: body tilt can be costed with a smooth absolute value
  (`sample_upright_smooth`, off). The terminal weight belongs to
  `DriveCost` only (`ReachCost`, the step tool's cost, is as it was).
- `Servo.rest4`, set by the controller at every plan.
- `PredictiveSampler`: the horizon with the feedback is
  `sample_fb_horizon`; the noise ladder; `_fixed` (let go, the wind-up
  swing each way, more drive torque each way), with the feedback only,
  and only while `offer` is set. The open-loop torque-pulse candidates of
  item 3 were never measured and are gone.

`controllers/control_sampling.py`: the stance asked of the planner
(`rest4`: drive mode and room), the goal's stop distance by stance, and
`sampler.offer`.

`tools/run_headless.py`: the `transition` check, a `pitch_rms` column,
and an empty list for `--set` (`--set mpc.sample_fb_ladder=`).

`tools/sample_step.py` behaves as before (2 of 2 seeds on a 10 cm riser
after the changes).

Defaults changed in `config.py`: `sample_feedback` true,
`sample_fb_horizon` 0.8, `sample_rest4` true, `sample_primitives` true,
`sample_prim_windup` 0.2, `sample_w_terminal` 1.0, `sample_fb_ladder`
`[0.3, 1, 1, 2]`, `sample_edge_stop_2wd` 0.10. Item 1's controller is
still reachable:

    --set mpc.sample_feedback=false --set mpc.sample_w_terminal=0 \
    --set mpc.sample_rest4=false --set mpc.sample_tread_long=0 \
    --set mpc.sample_edge_stop_2wd=0.15

## Tried and dropped

- **A heavier upright cost**, against the tilt on one wheel pair (below):
  weight 100 instead of 20 stops the rise to 2WD (`transition` 0/6) and
  adds falls on stairs (62/72); a smooth absolute value (30 per rad,
  linear from 0.1 rad): `transition` 2/6.
- **`sample_noise_adapt`** (item 3's noise scaled down at rest, up when
  held up): calms 4WD at rest (3°) but stops the rise (`transition` 0/6
  without the fixed candidates, 5/6 with). Still in the code, off; the
  ladder does its job without the side effect.
- **Limp candidates** (feedback gain to zero over the first knots, then
  the hub held): with the hub free the body falls over within 0.3 s.
  Removed.
- **A switching margin** (keep the plan unless a candidate is 0.1
  cheaper): RMS pitch at rest unchanged (5.4°). Removed.
- **A "stand" candidate** (hub held at the nearest clean stance angle):
  no change on one wheel pair. Removed.
- **Feedback gains from an offline grid search** (the law alone, holding
  2WD from perturbed starts: fall time 0.5 s, base-speed lead 0.3 s held
  with a quarter of the displacement): in the loop `drive2` fell and
  `transition` missed. Reverted.

## Open problems, most important first

1. **On one wheel pair the robot stands tilted and restless**: about 9°
   RMS body pitch in every 2WD flat scenario (stock MPC: 0.3° to 2°), the
   body 8° to 10° back and the cluster turned to match. The balanced
   postures on one pair form a family (body one way, cluster the other,
   centre of mass over the wheel) that the cost tells apart only by the
   small upright term (5° costs 0.15), and the feedback holds a tilted one
   better than the upright one: rollouts of "stand upright" from a
   slightly disturbed state sag toward 4WD by 0.8 s. At a 0.5 s horizon
   the same law held 2° (and climbed nothing). Not tried yet: a hub
   setpoint that is the cluster's absolute angle with the body pitch
   closed separately; a second, short-horizon score for standing; a
   discount on the late part of a rollout.
2. **Falls: 2 in 80 on terrain, more off nominal** (`stairs_updown` at
   1.0 m/s 2/6; body 10% lighter 2 falls in 18). The open-loop controller
   had none, because it never balanced on one pair. None has been traced
   yet.
3. **Peak pitch 25° to 45° on steps** (45° on a 15 cm curb from 2WD),
   more than the open-loop controller's 22° to 26°.
4. **Not real time**: 76 ms per plan every 10 ms.
5. `pos_err` in the runner compares the controller's target (true forward
   position) with wheel odometry: not meaningful for this controller.
6. The planner is planar. The yaw command works through `SideSync`, but
   the cost stops making sense once the robot has turned far.
7. The first plan runs 20 sampling rounds and takes over a second.
8. `tribot_sim.py --controller sampling` has not been run since the
   viewer option was added (it needs a display); it compiles.

## Items 4, 6 and 7: notes for when they start

- **4, 3D.** With the feedback in place the yaw PI and the left/right hub
  PD can run inside the rollouts, and the plan can grow a yaw rate
  setpoint and a left/right hub difference. `PlannerModel.features` and
  `balance` assume the robot faces world -X and use one cluster; both
  need the heading and both sides. The terrains are 0.6 m wide strips: an
  oblique curb or a one-sided obstacle needs new terrain.
- **6, no given answers.** Build the planner scene from `TerrainMap`
  (rebuild the model when the map changes; editing geom sizes in place
  leaves stale bounding volumes), start rollouts from an estimated state,
  and score candidates on model variants (the installed MuJoCo 3.6
  `rollout` takes one model per rollout). The wrong-plant table above is
  the baseline; the lighter body is where it loses most.
- **7, real time.** Plan asynchronously from a state predicted ahead by
  the planning time; a cheaper planner model. A slower replan is ruled
  out for now (point 7 above).

## Commands

    # one run (the defaults are the feedback version)
    .venv/bin/python tools/run_headless.py course --mode 4wd --controller sampling --seed 0

    # the standard sweeps (run long sweeps from a copy of the repo)
    .venv/bin/python tools/run_headless.py curb stairs_updown stairs_down ramp4 ramp2 \
        rampstairs stairs course random --controller sampling --sweep \
        --seeds 0-4 --speeds 0.4 --jobs 7
    .venv/bin/python tools/run_headless.py flat --controller sampling --sweep \
        --seeds 0-4 --speeds 0.4 --jobs 7

    # the comparison set used to choose between settings
    .venv/bin/python tools/run_headless.py balance4 balance2 drive4 drive2 transition \
        push2 curb stairs_updown stairs --controller sampling --sweep \
        --seeds 0-5 --speeds 0.4 --jobs 7

    # wrong plant
    ... --mass-scale 0.9      ... --friction 0.5

    # watch it
    .venv/bin/python tribot_sim.py --terrain course --controller sampling --drive 0.4

Docs updated on 28 December: `docs/MPC_CONTROLLER.md` ("Sampling
controller" section), `docs/DEPLOYMENT.md`, `.claude/CLAUDE.md`.

## Where to run what (measured 28 December)

Run sweeps on a Runpod CPU pod with `--jobs 31`; run everything else
(single runs, the viewer, development) on the laptop.

Same script on every machine, on commit `ce59e9b` with MuJoCo 3.6.0:
one planning round is 32 rollouts of 0.5 s from the stance in front of a
10 cm riser. The laptop is in the `performance` profile (see below).

| | Laptop (i7-1165G7, 4 cores / 8 threads) | Colab L4 (Xeon 2.2 GHz, 6 cores / 12 threads) | Runpod `cpu5c` (EPYC 9575F, 32 vCPU) |
|---|---|---|---|
| One planning round, one thread | 105 ms | 207 ms | 70 ms |
| One planning round, all cores | 32 ms sustained (7 threads) | 35 ms (12 threads) | 7 ms (16 threads) |
| Rollout throughput, all cores (simulated s per wall s) | about 500 | about 500 | about 3300 (31 threads) |
| One run alone (`sample_step.py --height 0.10 --seed 1`) | plan 37 ms, 4x slower than real time | plan 45 ms, 5x slower | plan 16 to 19 ms, 2x slower |
| Item 1 sweep, 80 terrain + 40 flat runs | about 1.5 h (estimate) | about 1.5 h (estimate) | 12 to 15 min (estimate) |

- **Why sweeps gain most.** A sweep runs one single-threaded sampler per
  job, so it scales with the core count: 6 to 8 times faster on the pod.
  A single run needs only 32 rollouts per round and the rest of each
  plan is single-threaded Python, so it gains only 2 times.
- **The sweep times are estimates.** The only measured one is the
  laptop's sweep of 27 to 28 December: 4 h 2 min with `--jobs 7`, with
  the CPU throttled (next point). The laptop figure divides that by the
  2.5 to 2.8 times measured between the two profiles; the others scale
  it by rollout throughput. No sweep has been run on Colab or Runpod.
- **Laptop: check the profile first.**
  `cat /sys/firmware/acpi/platform_profile` must say `performance`. In
  `balanced` the firmware holds the CPU to 10 W after about 2 s of load:
  80 to 90 ms per round and a run 10 times slower than real time, which
  is where the "89 ms inside a run" above comes from. `/etc/tlp.conf`
  sets `performance` on AC, yet it read `balanced` on the morning of the
  28th. In `performance` the limit is temperature (92 to 100 °C), and 7
  jobs give only 2.8 times the rate of one.
- **Runpod.** `cpu5c` with 32 vCPU, only in EUR-IS-1, $1.12/h on 28
  December: a full sweep costs about $0.30. Python sees the host's 128
  CPUs there, so set the counts by hand: `--jobs 31` for a sweep (the
  default would start 126 workers), `--set mpc.sample_threads=16` for a
  single run (the default would start 127 threads). Only pushed code
  reaches the pod. The host is shared, so timings above 16 threads are
  noisy. Terminate the pod when the sweep is done.
- **Colab L4** is no faster than the laptop in `performance`: no reason
  to use it.

### Sweeps on the pod, as they went (later on 28 December)

The section above was written before any sweep had run there. Since then
all the sweeps in this document ran on one `cpu5c` 32 vCPU pod: 3.7
hours at $1.12, $4.10.

- **Measured sweep times.** The open-loop version of item 1: 80 terrain
  runs in 13 min and 40 flat runs in 5 min, side by side on 20 and 10
  jobs (the estimate above was 12 to 15 min). The feedback version: 80
  terrain runs in 27 min and 40 flat runs in 16 min, while sharing the
  32 vCPUs with five smaller sweeps. A worker runs 6 times slower than
  real time at the 0.5 s horizon and about 10 times at 0.8 s with the
  feedback.
- **Uncommitted code reaches the pod without a push**: create it with
  port 22 and a throwaway public key in the `PUBLIC_KEY` variable (image
  `runpod/base:3.1.1-ubuntu2404`, Python 3.12), then `rsync` the working
  tree over SSH and build a venv there (`numpy==1.26.4 mujoco==3.6.0
  scipy osqp casadi numpy-stl`). Each sweep ran from its own copy of the
  tree.
- A run on the pod reproduced the laptop's numbers exactly (`balance2`,
  4 s, feedback on: 1.8° peak, 4 mm).
- The pod was terminated at the end; nothing is left running.

## Teacher and student (started 28 December)

Decided on 28 December: the sampling controller is to be distilled into a
small neural network (the student) that does the same job in real time,
trained on data recorded from a planner (the teacher). The teacher need
not be real time, so item 7 is no longer a goal for it, and iLQG is
allowed.

The plan was one teacher on one cost: the predictive sampler searches, an
iLQG pass polishes its winner in the same plan space (the Servo
setpoints), and the polished plan is kept only when its rollout scores
lower on the same `DriveCost`. Everything below was built on 28 December
and is uncommitted; every new option is off by default, and the default
sampling controller still reproduces commit `f0c070d` exactly (`drive2`
and `curb` from 2WD, seed 0).

### Where each stage stands

| # | Stage | State |
|---|-------|-------|
| 1 | Label quality: `tools/label_noise.py` | Built and run on the laptop (one seed) |
| 2 | iLQG polish: `controllers/ilqg.py`, `mpc.sample_refine=ilqg` | Built; its model checks out against rollouts. With a light continuity term it gives the smoothest labels that still climb, at 4 times the cost; the posture gate is missed and nothing is swept |
| 3 | Dataset: recorder, `mixed` scenario, `--record` | Rounds 0 and 1 recorded on the pod: 560 runs, 152 minutes of driving. Round 0 has no run that stops on a top tread; round 1 (DAgger) adds them |
| 4 | Student: inputs, network, `policy` and `dagger` controllers | After one DAgger round: terrain 75/80, flat 30/40 (teacher 78/80, 39/40; round 0 alone 46/80, 30/40). `drive2` and `transition` still fail on every seed |

### Stage 1: the sampler's actions as labels

`tools/label_noise.py` drives five short runs (4WD and 2WD on the flat,
3 s standing then 0.4 m/s; a ramp; a 10 cm curb from 2WD; stairs down) and
reports by regime. Spread: the standard deviation of the torques when the
planner is asked again 8 times from the same state and carried plan with
other noise. Step: RMS change of the applied torques from one plan to the
next. Both in percent of the torque limits, `u_d` / `u_t`. Laptop, seed 0,
one run each: indications, not a sweep.

| Regime | Spread | Step | Pitch RMS |
|---|---|---|---|
| rest4 | 0.8 / 2.3 | 0.7 / 2.9 | 0.9° |
| cruise4 | 0.7 / 2.8 | 2.3 / 5.8 | 3.0° |
| ramp (4WD) | 0.6 / 4.2 | 1.3 / 5.3 | 3.2° |
| rest2 | 3.8 / 9.8 | 15 / 25 | 8.6° |
| cruise2 | 6.8 / 21 | 33 / 50 | 8.9° |
| approach (2WD) | 6.8 / 20 | 30 / 45 | 8.9° |
| climb | 4.7 / 18 | 23 / 40 | 14.8° |
| descend | 5.4 / 11 | 27 / 30 | 9.6° |

Resting on two wheel pairs the labels are quiet. On one pair they are
rough: the hub torque the sampler would apply differs by a fifth of its
limit between two askings of the same state, and the torques applied jump
by a third to a half of their limits every 10 ms. Two causes:

- Nothing in the cost ties a plan's first torques to the ones being
  applied. The input-change term only counts changes inside a plan, which
  a 3-knot spline hardly has.
- The hub servo turns setpoint noise into torque: 0.15 rad at 20 Nm/rad
  is 3 Nm of a 7 Nm limit.

### Teacher variants side by side

Two options were built to make the labels smoother, both off by default:

- **Torque continuity** (`mpc.sample_du_applied`): the input-change term
  also counts the change from the torques being applied to a plan's first
  ones; `mpc.sample_w_du` (0.02 by default, which with the switch does
  next to nothing) sets how much.
- **The iLQG polish** (`mpc.sample_refine=ilqg`), stage 2, below.

The same two runs for each (2WD on the flat, then the 10 cm curb from
2WD; seed 0, 8 repeats, laptop). Spread and step as above, `u_d` / `u_t`.

| Teacher | Spread, rest2 | Step, rest2 | Spread, cruise2 | Step, cruise2 | Step, approach | At the curb's edge | Pitch RMS, rest2 |
|---|---|---|---|---|---|---|---|
| Sampler as it is | 3.4 / 10 | 16 / 25 | 6.4 / 22 | 34 / 51 | 28 / 42 | 1.2 s | 8.6° |
| Sampler, continuity `w_du` 2 | 4.2 / 8.1 | 13 / 18 | 6.1 / 17 | 29 / 43 | 21 / 31 | 1.2 s | 9.1° |
| Sampler, continuity `w_du` 8 | 5.6 / 7.6 | 9.2 / 14 | 3.8 / 6.7 | 10 / 12 | 11 / 16 | 8.7 s: held up | 8.3° |
| iLQG polish | 6.2 / 9.1 | 33 / 34 | 7.2 / 19 | 44 / 67 | 40 / 63 | 1.1 s | 7.4° |
| iLQG polish, continuity `w_du` 2 | 3.5 / 4.7 | 8.6 / 10 | 5.8 / 12 | 27 / 41 | 16 / 20 | 1.5 s | 7.0° |

(The `w_du` 8 row is from the five-run table's runs, so its cruise2 and
approach also hold the stretch before the stairs down.)

What the rows say, each from one seed:

- **Continuity alone trades smoothness against the climb.** At `w_du` 8
  the torques are 2 to 4 times smoother and the robot is held up at the
  curb; at 2 it climbs as before and gains little. A smooth absolute
  value on the change (linear above a tenth of the limits, so that a
  large deliberate move costs less) did not free the curb at 8 (10 s at
  the edge) and was removed.
- **The polish alone makes the torques rougher.** A plan held per stage
  has 160 numbers where the spline has 6, and nothing in the cost asks
  them to be smooth.
- **The polish with a light continuity term gives the smoothest labels of
  the variants that climb**: at rest half the sampler's spread in `u_t`
  and half its step, on the approach half its step; while cruising a
  fifth to a half less. It is at the curb's edge 0.3 s longer.
- **None of them cures the tilted posture** on one wheel pair (7° to 9°
  RMS): it is a posture, not jitter. The gate asked for 3°.

### Stage 2: the iLQG polish

Built as planned: stages of one feedback period, the Servo law as part of
the dynamics, `mujoco.mjd_transitionFD` for the simulator, Gauss-Newton
on `DriveCost.residuals`, the torque-change term through a state extended
by the last torques, a line search of 4 step sizes each with and without
the gains, scored by the sampler's own cost. `tools/check_ilqg.py`:

- The residuals add up to the scored state terms exactly.
- The linearised stage model predicts a moved rollout within 1% over a
  quarter of the horizon. The state must be moved by 1e-7 only: the wheel
  contacts are stiff (one stage maps 1 µm of height into 0.5 mm/s of
  wheel speed).
- At a frozen 2WD state it is the better optimiser: six steps take the
  plan's cost from 0.90 to 0.27, six sampling rounds to 0.42 to 0.61.

Against the gate:

1. Sweeps no worse: not run. One curb run climbs.
2. 2WD pitch of 3° or less: missed (7°).
3. Label spread halved in the resting and cruising regimes: met for `u_t`
   at rest with the continuity term, not for `u_d`, not while cruising.

It costs 410 to 490 ms per plan on the laptop against 110 to 135 ms in
the same runs (two were running side by side; alone the sampler takes
76 ms). Of one step's 200 ms, 150 are the 400 derivative calls, which do
not thread (7 threads were 2.5 times slower than one).

So the polish stays off by default, and it is a candidate teacher only
together with a light continuity term. Not tried: carrying its gains into
the next replan's rollouts, more than one step per replan, continuity
weights between 2 and 8.

### Stages 3 and 4: what was built

- `GoalDrivenController` in `control_sampling.py`: the state, the goal
  that follows the commands, the stance asked, `SideSync` and the record;
  `SamplingBalanceController` derives from it.
- `tools/run_headless.py`: `--record DIR` (one `.npz` per run: simulator
  state, the network's inputs, goal and stance, the sampler's setpoints
  and torques, the torques applied, the terrain) and the scenario `mixed`
  (the random terrain for 40 s with speeds, stops, a second in reverse,
  pushes and mode changes drawn from the seed; it only must not fall).
- `controllers/policy_obs.py`: the 20 inputs and the network run with
  numpy. `tools/train_policy.py`: MLP 3 x 256, Huber loss, a tenth of the
  runs held out (`--recompute` rebuilds the inputs from the recorded
  states).
- `controllers/control_policy.py`: `policy` (the network drives) and
  `dagger` (the sampler labels every tick, the network drives a share of
  the 0.5 s segments).
- Test of the whole chain: one `mixed` run (terrain seed 100, 19.8 s,
  1984 actions), a network trained on it alone, run as the controller. It
  falls within 5 s, as 20 s of data must; the controller runs at 4.6
  times real time on one busy core.

### Round 0: the sampler recorded, the student trained and swept (28 December)

**Dataset** (`data/r0`, ignored by git; logs in `data/r0_logs`). The
sampler with its defaults, on a `cpu5c` 32 vCPU pod:

| Recorded | Runs | Driving | Teacher's result |
|---|---|---|---|
| `mixed`, 2WD start, seeds 100 to 189 | 90 | 57.6 min for both starts | 74/90, 16 falls |
| `mixed`, 4WD start, the same seeds | 90 | | 83/90, 7 falls |
| The eight flat scenarios, seeds 100 to 109 | 80 | 10.7 min | 76/80, no falls: `transition` 7/10 (three never left 4WD), `drive2` 9/10 (one ended in 4WD) |

260 files, 409,637 actions at 100 Hz, 146 MB. Two things about it:

- **The teacher falls far more often on `mixed` than in its table**: 23
  of 180 runs (13%), against 2 of 80. `mixed` adds pushes, mode changes,
  stops and a second in reverse on the random terrain. The fallen runs
  are in the training set up to the fall; nothing was cut.
- **No run stops on a top tread.** The random terrain has no edge too
  tall to take, so the goal is never held at one: 0 of the 345,637
  `mixed` rows have a limited goal.

**Training.** `tools/train_policy.py data/r0`, defaults (3 x 256, 60
epochs), 15 minutes on the laptop; 26 runs (44,420 actions) held out.
RMS error on them in percent of the torque limits, the labels' own RMS
in brackets:

| What the robot was doing | Actions | `u_d` | `u_t` |
|---|---|---|---|
| Flat, 4WD asked | 9,649 | 6.4 (10.2) | 11.8 (19.7) |
| On a ramp | 6,914 | 13.5 (30.2) | 20.2 (27.6) |
| Flat, 2WD asked | 13,746 | 18.0 (32.2) | 25.0 (35.0) |
| At an edge (within 0.2 m) | 14,111 | 28.0 (51.4) | 28.7 (40.7) |
| All | 44,420 | 19.7 | 23.4 |

The training error is 17.9 / 21.9, so the network is not overfitting:
what is left is what the inputs do not explain. On one wheel pair that
is about the size of the sampler's own change from one plan to the next
(15 to 33 / 25 to 50 in the stage 1 table).

**The student against the teacher's table** (`--controller policy`, same
seeds 0 to 4 and 0.4 m/s; laptop, 80 terrain runs in 3.6 minutes and 40
flat runs in 36 s; logs in `data/r0_student`). 2WD start / 4WD start:

| Scenario | Teacher | Student | What went wrong |
|---|---|---|---|
| `curb` 10 cm | 5/5, 5/5 | 5/5, 3/5 | Two falls at the curb |
| `stairs_updown` | 5/5, 5/5 | 4/5, 5/5 | One ran away |
| `stairs_down` | 5/5, 4/5 | 5/5, 5/5 | |
| `ramp4` | 5/5 | 5/5 | |
| `ramp2` | 5/5 | 5/5 | |
| `rampstairs` | 5/5, 5/5 | 0/5, 0/5 | From 2WD four climb everything, drive off the far end of the top and carry on at 0.4 m/s, one falls; from 4WD all five fall at the first riser |
| `stairs` (20 cm top tread) | 5/5, 5/5 | 2/5, 1/5 | Two drive over the top and on, one falls, four end short of the top or astride its riser |
| `course` | 4/5, 5/5 | 2/5, 1/5 | From 2WD three stop at 6.0 m; from 4WD four fall at 4.1 m |
| `random` (terrain seeds 0 to 4) | 5/5, 5/5 | 1/5, 2/5 | Seven falls |

Terrain total 46/80 (teacher 78/80): 20 falls, 14 misses.

| Flat scenario | Teacher | Student | Student's peak / RMS pitch (teacher's) |
|---|---|---|---|
| `balance4` | 5/5 | 5/5 | 1.7° / 0.6° (4° / 1.1°) |
| `drive4` | 5/5 | 5/5 | 7° / 1.6° (11° / 2.4°) |
| `push4` | 5/5 | 5/5 | 8° / 2.4° (11° / 2.8°) |
| `balance2` | 5/5 | 5/5 | 10° / 8.8° (12° / 9.2°) |
| `push2` | 5/5 | 5/5 | 14° / 9.6° (14° / 9.7°) |
| `flip` | 5/5 | 5/5 | 18° / 9.4° (20° / 9.6°) |
| `drive2` | 4/5 | 0/5 | 32° / 16.8° (19° / 8.9°) |
| `transition` | 5/5 | 0/5 | 9° / 2.6° (16° / 6.0°) |

Flat total 30/40 (teacher 39/40), no falls. The two that fail, each the
same on every seed (seed 0 looked at with `-v`):

- `transition`: the student never leaves 4WD. It stands there quietly
  (pitch within 8°) when 2WD is asked. The teacher did the same in 3 of
  its 10 recorded runs.
- `drive2`: it drives, then settles leaning 20° to 30° with the triplets
  turned to about 130°, between the two stances, 0.4 m past where the
  teacher stops (1.43 m against 1.0 m). It does not fall.

What round 0 says:

- **One round of plain cloning already balances, drives, takes pushes,
  ramps and stairs down, and climbs the curb and `stairs_updown`** in 17
  runs of 20. On two wheel pairs it is steadier than its teacher (RMS
  pitch 0.6° against 1.1° standing, 1.6° against 2.4° driving), which is
  what averaging the labels' noise should give. On one pair it keeps the
  teacher's tilted posture (9° RMS).
- **The largest loss is a gap in the data, not label noise**: 10 of the
  14 terrain misses are runs that had to stop on a top (`stairs`,
  `rampstairs`), which round 0 never shows. Six of them drive over the
  top and on; four do not come to stand on it.
- **The falls are at risers**, mostly from a 4WD start (14 of 20), where
  the held-out error is largest. Whether that is drift off the teacher's
  states (DAgger's case) or the labels there is not separated yet.
- The rough 2WD labels did not stop the student from balancing on one
  pair; `drive2` and `transition` show it does not yet change stance
  reliably.

Pod: `cpu5c` 32 vCPU, $1.12/h, up 1 h 57 min, about $2.20. The `mixed`
sweep took 62 minutes on 24 jobs and the flat one 33 minutes on 7 (the
estimate was 35 to 50 minutes); the pod then sat idle for about 50
minutes because the script that watched for the end counted its own
check as a running job. Terminated; nothing is left running.

### Round 1: one DAgger round (28 December)

**Recorded** (`data/r1`, logs in `data/r1_logs`) with `--controller
dagger`: the round 0 network drives half of the 0.5 s segments
(`mpc.dagger_beta=0.5`), the sampler drives the rest and labels every
tick. The results are those of the two driving in turns:

| Recorded | Runs | Driving | Result |
|---|---|---|---|
| `mixed`, 2WD / 4WD start, seeds 200 to 289 | 180 | 50.7 min | 57/90 (33 falls), 70/90 (20 falls) |
| `stairs`, 2WD / 4WD start, seeds 100 to 119 | 40 | 7.6 min | 17/20, 16/20: two falls, five over the top and on |
| `rampstairs`, the same | 40 | 19.8 min | 2/20, 18/20: three falls, 17 over the top and on (16 of them from 2WD) |
| `transition`, seeds 200 to 219 | 20 | 2.7 min | 7/20, 13 misses |
| `drive2`, the same | 20 | 2.6 min | 7/20, two falls, 11 misses |

300 files, 500,402 actions, 83 minutes, 177 MB; the sampler drove 50% to
52% of the ticks. The goal is held at a top in 96,730 rows (none in
round 0). More than half of the `rampstairs` minutes are the 17 runs that went
over the top and drove on along the floor until the 42 s limit.

**Training** on both rounds: 560 runs, 910,039 actions, 56 runs (71,918
actions) held out. Held-out RMS error, labels' own RMS in brackets:

| What the robot was doing | Actions | `u_d` | `u_t` |
|---|---|---|---|
| Flat, 4WD asked | 16,941 | 7.9 (13.3) | 18.5 (24.8) |
| On a ramp | 8,089 | 17.2 (30.6) | 25.6 (32.1) |
| Flat, 2WD asked | 22,536 | 21.4 (34.9) | 31.2 (38.3) |
| At an edge (within 0.2 m) | 24,352 | 30.1 (52.6) | 46.0 (52.3) |
| All | 71,918 | 22.3 | 34.3 |

The errors are higher than round 0's (19.7 / 23.4). The held-out runs
are not the same ones, and half of round 1's states are ones the network
drove into, so the two are not comparable; what the table does say is
that at an edge the network explains little of the hub torque label
(46 of 52).

**The student** (`data/policy_r1.npz`, logs in `data/r1_student`), same
sweeps. 2WD start / 4WD start:

| Scenario | Teacher | Round 0 student | Round 1 student | What went wrong in round 1 |
|---|---|---|---|---|
| `curb` 10 cm | 5/5, 5/5 | 5/5, 3/5 | 5/5, 5/5 | |
| `stairs_updown` | 5/5, 5/5 | 4/5, 5/5 | 5/5, 5/5 | |
| `stairs_down` | 5/5, 4/5 | 5/5, 5/5 | 5/5, 5/5 | |
| `ramp4` | 5/5 | 5/5 | 5/5 | |
| `ramp2` | 5/5 | 5/5 | 5/5 | |
| `rampstairs` | 5/5, 5/5 | 0/5, 0/5 | 2/5, 5/5 | From 2WD two fall at the first riser, one ends astride the top's riser |
| `stairs` (20 cm top tread) | 5/5, 5/5 | 2/5, 1/5 | 5/5, 5/5 | |
| `course` | 4/5, 5/5 | 2/5, 1/5 | 5/5, 5/5 | |
| `random` (terrain seeds 0 to 4) | 5/5, 5/5 | 1/5, 2/5 | 5/5, 3/5 | One fall, one stops at 0.9 m |

Terrain total **75/80** (teacher 78/80, round 0 student 46/80): three
falls, two misses. It is as quick as the teacher: `course` 21.5 s,
`stairs_updown` 9.1 s, `curb` 11.1 s, `rampstairs` 11.3 to 12.6 s. The
80 runs take 80 s on the laptop.

| Flat scenario | Teacher | Round 1 student | Student's peak / RMS pitch (teacher's) |
|---|---|---|---|
| `balance4` | 5/5 | 5/5 | 1.7° / 0.3° (4° / 1.1°) |
| `drive4` | 5/5 | 5/5 | 9° / 1.7° (11° / 2.4°) |
| `push4` | 5/5 | 5/5 | 9° / 2.9° (11° / 2.8°) |
| `balance2` | 5/5 | 5/5 | 9° / 7.9° (12° / 9.2°) |
| `push2` | 5/5 | 5/5 | 16° / 9.8° (14° / 9.7°) |
| `flip` | 5/5 | 5/5 | 15° / 9.9° (20° / 9.6°) |
| `drive2` | 4/5 | 0/5 | 26° / 14.6° (19° / 8.9°) |
| `transition` | 5/5 | 0/5 | 26° / 5.1° (16° / 6.0°) |

Flat total 30/40, unchanged, no falls. The two failures changed shape
(seed 0 with `-v`; every seed ends the same way):

- `drive2` now stops where it should (1.09 m, the teacher 1.0 m) and
  then leans: over 4 s the triplets creep from 85° to 128° and the body
  to 25°, between the two stances.
- `transition` now rises to 2WD, but only 4 s after it is asked, when
  the drive command ends, and it is still in 2WD 2 s after 4WD is asked
  again. The teacher is slow at this too: in round 0's ten recorded runs
  it rose 2.6 to 4.2 s after being asked, and three were counted as
  never leaving 4WD. So
  the labels for "standing on four wheels, 2WD asked" mostly say stay.

What round 1 says:

- **DAgger did what it is for.** One round closed most of the gap on
  terrain, including `course` and `random`, whose terrain the student
  never saw (10/10 and 8/10). `curb` is not in the data as such either
  (10/10).
- **`stairs` and `rampstairs` are now tested on the geometry they were
  trained on** (other noise seeds). Their 17/20 shows the student can
  hold a top, not that it would on other stairs.
- **The stance changes on the flat are the open failure**, and the
  teacher is weak there itself (rise late or not at all; `drive2` 4/5 in
  its own table, 9/10 in round 0's recording). More rounds of the same
  teacher may not fix what the teacher does not do reliably.
- The teacher's falls are still in the data (76 of 360 `mixed` runs over
  both rounds); it did not stop the student reaching 75/80.

Pod: `cpu5c` 32 vCPU, $1.12/h, up 1 h 33 min, about $1.73 (estimate 65
to 75 minutes). The `stairs` and `rampstairs` sweep was the long one, 91
minutes on 6 jobs, because of the runs that drove on to the time limit;
`mixed` took 66 minutes on 22 jobs. Terminated; nothing is left running.

### What is next

Not decided. What round 1 points at, in order:

1. **The stance changes** (`transition`, `drive2`'s stop). First find
   out on the laptop why the teacher rises late and why its labels let
   the triplets creep at rest in 2WD: `tools/label_noise.py` on those
   two scenarios, and the teacher alone on `transition` with `-v`. A
   teacher fix (cost on the stance asked) goes before more data.
2. **How far the student holds outside the nominal case**: the rows of
   the teacher's table for other curb heights, speeds, body mass and
   friction, and `stairs` / `rampstairs` at other riser heights
   (`--height`). Laptop, minutes.
3. A second DAgger round with the round 1 network, once 1 has changed
   the teacher or shown it need not change. For `rampstairs` cap the run
   once it is past the top, so the pod does not record floor driving.
4. The teacher's falls in the data, and the smoother teachers (polish
   with continuity `w_du` 2): only if 1 to 3 leave the risers as the
   limit.

### If `data/` is lost

`data/` is not in git (323 MB of recordings, two networks of 1.1 MB).
The commands below rebuild it in this order, each step needing the one
before: record round 0 (pod, about 1 h), train `policy_r0.npz` (laptop,
15 min), record round 1 with that network driving (pod, about 1.5 h),
train `policy_r1.npz`. About $3.50 of pod time; pod setup under "Sweeps
on the pod, as they went". The seeds are fixed, so round 0 should come
out the same. The networks, and so round 1's recording, are not
guaranteed to: training was not checked to give the same weights twice,
and a slightly different round 0 network drives into other states.
Expect an equivalent student, not the same file. Keeping copies of the
two `.npz` networks avoids all of it for running the student; keeping
`data/r0` and `data/r1` avoids the pod.

Commands:

    # label quality of a teacher variant
    .venv/bin/python tools/label_noise.py --set mpc.sample_du_applied=true --set mpc.sample_w_du=2
    # the iLQG checks
    .venv/bin/python tools/check_ilqg.py
    # round 0 (pod, the two side by side: --jobs 24 and --jobs 7)
    .venv/bin/python tools/run_headless.py mixed --controller sampling --sweep \
        --seeds 100-189 --speeds 0.4 --jobs 24 --record data/r0
    .venv/bin/python tools/run_headless.py flat --controller sampling --sweep \
        --seeds 100-109 --speeds 0.4 --jobs 7 --record data/r0
    .venv/bin/python tools/train_policy.py data/r0 --out data/policy_r0.npz
    # the student against the teacher's table (real time: the laptop will do)
    .venv/bin/python tools/run_headless.py curb stairs_updown stairs_down ramp4 ramp2 \
        rampstairs stairs course random --controller policy --sweep --seeds 0-4 \
        --speeds 0.4 --set mpc.policy_path=data/policy_r0.npz
    .venv/bin/python tools/run_headless.py flat --controller policy --sweep --seeds 0-4 \
        --speeds 0.4 --set mpc.policy_path=data/policy_r0.npz
    # a DAgger round: the network drives half of the segments (round 1 on
    # the pod: these three side by side on 22, 6 and 3 jobs)
    .venv/bin/python tools/run_headless.py mixed --controller dagger --sweep \
        --seeds 200-289 --speeds 0.4 --jobs 22 --record data/r1 \
        --set mpc.policy_path=data/policy_r0.npz --set mpc.dagger_beta=0.5
    .venv/bin/python tools/run_headless.py stairs rampstairs --controller dagger --sweep \
        --seeds 100-119 --speeds 0.4 --jobs 6 --record data/r1 \
        --set mpc.policy_path=data/policy_r0.npz --set mpc.dagger_beta=0.5
    .venv/bin/python tools/run_headless.py transition drive2 --controller dagger --sweep \
        --seeds 200-219 --speeds 0.4 --jobs 3 --record data/r1 \
        --set mpc.policy_path=data/policy_r0.npz --set mpc.dagger_beta=0.5
    .venv/bin/python tools/train_policy.py data/r0 data/r1 --out data/policy_r1.npz
