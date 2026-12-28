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

- Sampling only: no iLQG, no tracked step plan.
- Model-based, no learned parts; simulation only for now.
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
