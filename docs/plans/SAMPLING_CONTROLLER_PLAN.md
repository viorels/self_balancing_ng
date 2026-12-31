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
- **Driving with a speed command that varies** (29 and 30 December;
  reverted on the user's decision, who wants a robot that does not
  wobble when driven, not one that follows a sinusoid). Tried on the
  teacher: telling the cost the speed commanded instead of never less
  than `sample_cruise`, a limit of 1.0 m/s² on how fast that speed
  changes, and a heavier cost on body pitch; then two student rounds
  (6 and 7) with training leaving out the 301 680 older rows asked for
  another speed than commanded. Three findings worth keeping:
  - Under the present rule the cost is told 0.4 m/s for every command
    between 0 and 0.4, and the robot runs ahead of its goal by 6 cm
    (4WD) and 9 cm (2WD) at 0.22 m/s, by nothing at 0.45 m/s.
  - A command that drops from 0.3 m/s to 0 in one tick makes the
    planner answer with the full hub torque, and the body swings about
    20° back for 0.4 s. A limit of 1.0 m/s² on the command removed it
    (`drive4` peak pitch 5.8° against 10.8°); the linear MPC has the
    same limit.
  - A heavier pitch cost (`sample_upright_smooth=0.05`,
    `sample_w_upright=20`) halves the 2WD driving pitch on flat and
    passes `transition` 5/5 with the split, but falls on steps: terrain
    76/80 against 79/80 without it.

  The networks drove a varying speed far more calmly than round 5's
  and were less reliable on terrain (74/80 and 62/80 against 78 and
  75), which was never traced to the rows left out. The code as it was
  is `data/drive/varying_speed.patch`; the recordings, networks and
  logs are in `data/varying_speed/` and `data/drive/`. Do not run
  those networks with the present code: they were trained to be told
  the speed commanded.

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
6. The planner is planar. The yaw command works through `SideSync`.
   Since 29 December the pitch and the forward speed are read in the
   robot's own vertical plane, so it balances at any heading; the
   position is still the one along world -X, so the goal pulls the wrong
   way once the robot has turned past 90°.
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
| 3 | Dataset: recorder, `mixed` scenario, `--record` | Rounds 0 and 1 on the pod (560 runs, 152 minutes), rounds 2 and 3 on the laptop (99 flat runs, 13 minutes) from the teacher with the heading read right and `sample_w_stance`, rounds 4 and 5 on the laptop (70 flat runs, 10 minutes) from the teacher with `sample_split`; rounds c0 and c1 on the laptop and t0, t1 and d1 on the pod (30 and 31 December) from the calm teacher (`mpc.sample_nominal=on`), 1719 runs in all |
| 4 | Student: inputs, network, `policy` and `dagger` controllers | After round 5 (the split teacher), two trainings: `transition` 10/10 both, rising in 0.16 s as the teacher does (2.5 s after round 3); flat 40/40 both; terrain 78/80 and 75/80 (round 3: 73 and 78). A change of stance asked while driving is taken by one of the two and never by the other. After round d1 (the calm teacher, five trainings): flat driving at the linear MPC's pitch, hard acceleration at 1.0 m/s 40/40 without a flip, terrain 72 to 79 of 80 by training seed; `data/policy_d1_s2.npz` is the one to drive |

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

### Rounds 2 and 3: `drive2` and `transition` (29 December, laptop)

Both flat failures of the round 1 student had a cause in the teacher.

**`drive2`: the turn, not the stop.** The scenario turns the robot by
about 1 rad at 4 to 5 s. `PlannerModel.features` read the body pitch
from the world-X component of the up axis and the speed from world X, so
at 1 rad both were 0.54 of their size, for the planner's cost, the
feedback law and the network's inputs alike. With the turn taken out of
the scenario both existing networks passed 3/3. The pitch and the
forward speed are now taken in the robot's own vertical plane (the
heading is the horizontal direction square to the axle). With that
alone, no retraining: `drive2` 5/5 with the round 0 and the round 1
network, flat 35/40.

**`transition`: the teacher put off the change of stance at rest.** From
round 0's recordings: asked while driving (`mixed`) it rises in 0.41 s
(median), asked at rest in 4.1 s, when the drive command of the scenario
arrives, and in three of ten runs not at all. At a resting state staying
costs 7.1 and the swing 13.9: the swing is at the right height inside
the 0.8 s horizon, but ends tilted 13° at 0.25 m/s, and the last step
counts that like a stance still wrong. Two things were needed, both
behind `mpc.sample_w_stance` (4 here; 0, the default, is the teacher as
it was) and both only on open floor (no edge within `sample_lead`), so
that nothing changes where the same candidates climb:

1. The hub height at a rollout's end counts that many times more while
   the stance is not the one asked.
2. The swings on offer are one move, anchored when first offered
   (`PredictiveSampler._anchored`). `_fixed` starts a swing from the hub
   angle of the moment at every replan, and its wind-up takes half the
   horizon: a swing started anew every 10 ms never gets past the
   wind-up. With 1 alone the body leaned back to 30° over 3 s in one
   seed of six and the cluster did not turn.

The same trap exists the other way: asked down from one pair, the
teacher with the rise fixed alone stayed up in 4 of 20 runs, balanced
upright (pitch under 1°, cluster symmetric) on one pair. With both
directions covered, `transition` with the teacher alone: 12/12 (seeds 0
to 11) and 14/14 (the recording). Over the 26 runs it is up 0.43 s
after it is asked (median; 0.22 to 2.28 s, two over 1 s) and down in
0.53 s (0.21 to 1.79 s), every time.

Tried and dropped: the swing offered once per horizon instead of
anchored (4/6); a scripted swing under the feedback law alone (none of
96 hub profiles is still on one pair 2 s later: the sampler has to stay
in the loop).

A side observation for open problem 1: while 4WD is asked the support of
the balance term reaches both ways, the feedback adds no drive torque,
and the sampler holds the robot on one pair at under 1° of pitch. The
9° tilt of the 2WD stance comes with the balance feedback.

**Data**, all with `mpc.sample_w_stance=4`, 0.15 simulated seconds per
second on the laptop's 7 jobs:

| Round | Recorded | Runs | Result |
|---|---|---|---|
| 2 (rise fixed only) | `transition`, teacher alone, seeds 300 to 319 | 20 | 16/20, four stayed on one pair |
| 2 | `transition`, `drive2`, `drive4`, round 1 network driving half, seeds 320 to 334 | 45 | 10/15, 15/15, 15/15 |
| 3 (both directions) | `transition`, teacher alone, seeds 400 to 413 | 14 | 14/14 |
| 3 | `transition`, round 2 network driving half, seeds 420 to 439 | 20 | 18/20 |

79,200 actions, 13 minutes of driving, 27 MB; 54 and 30 minutes to
record.

**Rows left out of the earlier rounds** (`tools/train_policy.py
--legacy data/r0 data/r1 --waiting data/r2`): 16,870 where the robot had
turned more than 0.1 rad (the labels answer a misread state) and 45,118
where it was on open floor, not in the stance asked and not in it 0.8 s
later (the labels say "stay"). Of round 2 only the second kind. 927,251
actions are left.

**The students.** A network's five seeds mostly repeat one outcome (a
miss is usually the same miss five times), so two networks were trained
on the same data (`--seed 0` and `1`, which also changes the runs held
out), and round 1's data was trained a second time for comparison. All
on the current code:

| Network | Flat | Terrain | Not 5/5 |
|---|---|---|---|
| Round 1, seed 0 | 35/40 | 76/80 | `transition` 0/5; `rampstairs` 2WD 2/5, `stairs_updown` 4WD 4/5 |
| Round 1, seed 1 | 35/40 | 76/80 | `transition` 0/5; four scenarios at 4/5 |
| Round 2, seed 0 | 35/40 | 73/80 | `transition` 0/5 (rises, does not come down) |
| Round 3, seed 0 (`policy_r3.npz`) | 39/40 | 73/80 | `transition` 4/5; `rampstairs` 2WD 0/5, `stairs` 2WD 3/5 |
| Round 3, seed 1 (`policy_r3_s1.npz`) | 40/40 | 78/80 | `stairs_down` 4WD and `random` 4WD 4/5 (a fall each) |
| Teacher (defaults, 28 December) | 39/40 | 78/80 | |

What it says:

- **The flat gain is real**: `transition` 0/10 over two trainings before,
  9/10 after; `drive2` 10/10 (0/5 before the heading was read right).
- **On terrain nothing can be claimed either way**: two trainings of the
  same data differ by 5 runs (73 and 78), more than any two rounds.
  `rampstairs` from 2WD is where it shows (0/5 and 5/5): the network
  reaches the 0.8 m top resting on two pairs with one asked, stops where
  a robot on one pair should, 10 cm short of the far edge, and its front
  pair is then over the edge. No fall in either round 3 network's
  failures on it.
- `policy_r3_s1.npz` matches the teacher's table. It was picked from two
  on the same seeds it is scored on, so the table flatters it.

**The teacher's own sweeps with `sample_w_stance=4`** (standard seeds 0
to 4, 0.4 m/s, laptop, 7 jobs; logs in `data/teacher_stance/`):

| | Flat | Terrain | What fails |
|---|---|---|---|
| Teacher, `sample_w_stance=4` (29 December) | 40/40, no falls | 79/80, one fall | `stairs_updown` from 4WD, seed 3: falls at 5.2 s, 1.9 m in |
| Teacher, defaults (28 December, pod) | 39/40, no falls | 78/80, two falls | `drive2` once (ends tilted); `stairs_down` from 4WD and `course` from 2WD, a fall each |

Every flat scenario is 5/5, and so is every terrain row but the one
named. Peak / RMS pitch on flat: `transition` 20° / 9.4° (16° / 6.0°
before; more of the run on one pair would do that, since it rises
sooner, but the cause was not checked), `drive2` 20° / 11° (19° / 8.9°),
`balance2` 14° / 10° (12° / 9.2°), the 4WD scenarios as before
(`balance4` 3.7° / 1.1°, `drive4` 11° / 2.4°).

What this does and does not show:

- The option loses nothing on the standard sweeps. One run more on each
  is not a gain: one run of 40 or 80 is inside what a different machine
  gives, and the failing runs are different ones each time.
- The two rows are not the same code apart from the option. The 29
  December teacher also reads pitch and speed in the robot's own plane,
  and ran on the laptop.
- The option's measured gain is the delay, not the sweep total: at rest
  in `transition` the rise took a median 4.1 s and three runs of ten
  never rose; with the option, 26 runs of 26 change stance, median
  0.43 s up and 0.53 s down. The standard `transition` check passed
  before as well (5/5), because it gives the teacher long enough.
- The flat sweep took 36 minutes and the terrain sweep 131 minutes on
  the laptop.

**How the student changes stance** (`transition`, seeds 0 to 9, the
`policy` controller recorded with `--record`; asked to rise at 1.0 s,
drive command at 3.5 s, asked down at 6.0 s):

| | Rises after | Never rises | Comes down after | Passes |
|---|---|---|---|---|
| Teacher, `sample_w_stance=4` | 0.43 s (median of 26) | 0 of 26 | 0.53 s | 26/26 |
| `policy_r3_s1.npz` | 2.5 s (1.1 to 3.0) | 1 of 10 | 0.45 s | 9/10 |
| `policy_r3.npz` | 2.4 s (2.0 to 4.3) | 2 of 10 | 0.53 s | 8/10 |
| `policy_r1.npz` | 4.4 s, after the drive command | 0 of 10 | never | 0/10 |

The student has the descent, as quick as the teacher's. It has the rise
only in part: it rises before the drive command, which round 1's network
did not, but not in the teacher's one swing. For 0.5 to 2 s after it is
asked its torques stay near zero, then it rocks on two pairs (pitch to
27° one way and 26° the other) and comes up on the second or third
sway; one or two runs of ten rock and stay down. Not checked why. Two
candidates: from rest the teacher itself starts the swing after 0.2 to
2.3 s, so the labels at the resting state are still mixed; and the
anchored swing is a timed move (wind back, then forward), while the
network sees the state only, with no input that says how long ago it
was asked.

### Round 4: a change of stance without leaning (29 December, laptop)

Two things the user said after rounds 2 and 3, which this round follows:

- The stance asked (raised on one wheel pair, lowered on two) is a
  **recommendation, not a request to obey at once**, and it is not to
  change what the robot does where it is better not to obey. So
  `sample_w_stance` stays 0 by default, and nothing here forces a change.
- There is **another way to rise: turn the two triplets opposite ways**.
  More elegant when the robot is straight; the lean (the swing) is the
  better move when it is already tilted.

**Why the sampler never tried it.** It could not. The planner had one
hub torque for both sides, and `SideSync` held the two hubs at the same
angle. The only move that changes stance it could express was the swing.

**The move, by script** (`diag/split.py` in the scratchpad: the hub
difference ramped by a PD, the drive torque the `Servo`'s balance law,
no planner). From rest on two pairs, each hub turned 60 degrees, opposite
ways:

| Ramp | On one pair after | Peak pitch, roll |
|---|---|---|
| 0.3 s | 0.19 s | 0.0°, 0.0° |
| 0.5 s | 0.32 s | 0.0°, 0.0° |

It does not travel (under 1 mm) and does not turn (yaw within 0.4°). The
same ramp again brings it down. Pushed in the middle of the rise (0.5 to
1.5 N s on the body) it leans 1.1° to 3.4°, rolls up to 0.3° and stands
on one pair afterwards. The hub torques' reactions on the body cancel,
which is why nothing leans; lifting takes about 2.3 N m a side.

One thing it needs: a low rate gain on the hub difference. Standing on
one pair the two clusters turn against each other with only their own
inertia, and with torques held 10 ms a gain of 1.0 N m s/rad (what the
hub servo has) makes them chatter at the 5 N m limit; 0.3 and below hold
still.

**What is built** (`mpc.sample_split`, off by default; with it off the
sampler is unchanged):

- A third input, a hub torque added on the left and taken on the right,
  from a PD on half the left/right hub difference (`Servo`). It replaces
  `SideSync`'s left/right hub correction and also runs inside rollouts.
- The move is a fixed 0.4 s ramp of that setpoint (`split_ramp`), owned
  by the controller. The plan does not shape it; **one candidate, the
  plan itself with the move started now, is rolled out at every replan,
  and the move starts when that candidate is the cheapest.** Once
  started it goes to its end.
- The balance term takes the support in the robot's midplane: the mean
  of the two sides' spans. Half way through, the left cluster stands on
  its front wheel and the right on its rear wheel, and the support is
  the point between them, under the hub.
- When a move may start is the controller's rule, the same whoever
  drives (`GoalDrivenController.split_allowed`): the stance is not the
  one asked (as for the swing), open floor (no edge within
  `sample_lead`), the robot straight (body pitch and the clusters' angle
  from a stance both within `sample_split_straight`, 0.2 rad), no move
  on and the last one ended `sample_split_settle` (0.5 s) ago. Inside
  those the sampler's cost decides, or the network. The swing stays on
  offer everywhere.
- No weight asks for the change. The stance asked acts through the hub
  height term of the cost, as before.

**The teacher at rest** (`transition`; asked up at 1.0 s, down at 6.0 s):

| Teacher | Rises after | Peak pitch in the rise | Comes down after | Runs |
|---|---|---|---|---|
| As it was (round 0's recordings) | 3.4 to 4.2 s; 3 of 10 never | 14° to 20° | 0.56 s | 10 |
| Swing, `sample_w_stance=4` (round 3's recordings) | 0.42 s (0.23 to 2.28) | 20° (up to 32°) | 0.56 s | 34 |
| Split on offer, no weight (round 4's recordings) | 0.16 s (0.16 to 0.17) | 1° (up to 2°) | 0.28 s (0.24 to 0.33), 4° of pitch | 20 |

Every change of stance in those runs was a split move. The whole run's
RMS pitch is 4.6° (9.4° with the forced swing, 6.0° as it was).

**The teacher in motion** (new scenario `shift`: at 0.4 m/s asked up,
then down; at rest pushed by 1 N s and asked up 0.15 s later, then
pushed the other way and asked down; it must be in the stance asked
1.8 s after each; seeds 0 to 6):

| Teacher | Passes | Falls | Peak / RMS pitch | Asked up while driving | Asked down after a push |
|---|---|---|---|---|---|
| As it was | 0/7 | 0 | 12° / 2.7° | never rises (0 of 7) | never got up |
| Swing, `sample_w_stance=4` | 7/7 | 0 | 22° / 8.0° | 0.49 to 0.64 s, 18° of lean | 0.4 to 0.5 s, 12° |
| Split, no weight, offered in any posture (first version) | 3/7 | 1 | 33° / 5.8° | 3 of 7, in 0.4 to 1.0 s, 5° | at once, body left leaning 29° to 36° |
| Split, no weight, offered only when straight | 4/7 | 0 | 19° / 3.8° | 4 of 7, in 0.2 to 0.4 s, 5° | by tipping onto the second pair, 14° to 20° (the push's own) |

What the two tables say:

- **At rest and straight the split is the better move by far**: three
  times quicker than the forced swing, with a degree of pitch instead of
  twenty, and it is taken without any weight because it costs nothing.
- **Driving at 0.4 m/s the stance asked is often not taken** without a
  weight (3 of 7 runs do not rise within 2 s; the teacher as it was
  never does). That is the recommendation being weighed: on one pair at
  speed the capture point is ahead of the support, which the balance
  term charges, and staying on two pairs is cheaper. Whether that is the
  behaviour wanted is the user's call; `sample_w_stance` is the knob
  that makes it insist, and it works with the split too (not measured
  together).
- **The user's rule for when to use which holds.** A split move keeps
  whatever lean there is. Started 0.15 s after a push, with the clusters
  turned 30° by the recovery, it set the robot down with the body
  leaning 30° (and one run of 7 fell, then one of 4 in a later version).
  Offered only when straight, those cases go to the other moves and the
  peak pitch of the scenario drops from 33° to 19°.
- Asked down while driving, it is the swing that is taken (0.8 s, 11°).

**Four things that went wrong on the way**, three of them about labels
for the student:

1. Offered both ways (the difference growing or shrinking, mirror
   images), the sampler took either at random: 14 and 17 of 31 moves. A
   network averages those to nothing. Now one way only.
2. The first version had the move as a third setpoint in the plan's
   spline, and the network's third output was the torque. At rest that
   torque grows with time since the move began while the inputs stay
   the same, so the label for "at rest, asked up" was a spread of
   values; the network gave their mean, less than it takes to lift, and
   never rose (one training), or rose only once the robot drove (the
   other, 4.3 s). Now the ramp is the controller's and the third label
   is 1 or 0: a split move is on or wanted, or not.
3. That label was first 1 to the end of the move. Its last rows look
   like the stance just reached, and the network started one move after
   another (the hub difference ran to 386° in 2.5 s) and fell. Now it is
   1 only until the hub is within 1.5 cm of the height asked.
4. The move in any posture (above). And a network trained after that
   started a second move 0.05 s after coming down, the body still
   tilted 17°: so the rules for starting are now enforced by the
   controller for the network too, with a settling time.

**Data** (`mpc.sample_split=true`, nothing else set, laptop, 7 jobs):

| Round | Runs | Seeds | Rows | Who drove | Result |
|---|---|---|---|---|---|
| 4 | `transition` 20, `shift` 10 | 100 to 119, 100 to 109 | 27,000 (1,489 with the split label on) | teacher | 20/20; 4/10, no falls (6 do not rise while driving) |
| 5 | `transition` 20, `shift` 10, `drive2` 5, `push2` 5 | 200 up | 34,777 (2,065) | `policy_r4_s0.npz` half the time | 20/20; 3/10, one fall; 5/5; 5/5 |

Round 4 took 31 minutes and round 5 38. (Round 4 was recorded with
the third label still on to the end of each move and relabelled in
place; recorded again with the code as it is, the label comes out
right by itself. The settling time was added after both rounds.) Rounds 0 to 3 are trained on
too, brought along by `tools/train_policy.py` (inputs built again from
the recorded states, third label 0), with every row of a change of
stance still to come on open floor left out (`--pending`: 70,488 rows):
there the old teachers waited or swung, and this one does neither.
Rows with the split label on count 20 times in the loss (`--boost`).

**The student** (two trainings of each round's data; `transition` and
`shift` seeds 0 to 9, standard sweeps seeds 0 to 4; logs in
`data/split_explore/student/`):

| Network | `transition` | Rises after, pitch | Comes down after, pitch | `shift` | Flat | Terrain |
|---|---|---|---|---|---|---|
| Teacher (round 4's recordings) | 20/20 | 0.16 s, 1° | 0.28 s, 4° | 4/10, no falls | 40/40 | 80/80 |
| Round 4, seed 0 | 10/10 | 0.16 s, 9° | 0.33 s, 14° | 0/10, no falls | 40/40 | 79/80 |
| Round 4, seed 1 | 10/10 | 0.16 s, 9° | 0.38 s, 13° | 0/10, no falls | 40/40 | 75/80 |
| Round 5, seed 0 (`policy_r5_s0.npz`) | 10/10 | 0.16 s, 0° | 0.28 s, 19° | 10/10 | 40/40 | 78/80 |
| Round 5, seed 1 (`policy_r5_s1.npz`) | 10/10 | 0.16 s, 1° | 0.28 s, 4° | 0/10, no falls | 40/40 | 75/80 |
| Round 3, seed 1 (the swing, for comparison) | 9/10 | 2.5 s, rocking to 27° | 0.45 s | not run | 40/40 | 78/80 |

- **The student has the move.** All four networks rise by the split in
  every run, as fast as the teacher, and come down by it. Round 3's best
  network took 2.5 s to rise, rocking, and stayed down in one run of
  ten.
- **One round of behaviour cloning was enough for the move itself**;
  the DAgger round took the pitch out of the rise (9° to 0°). Coming
  down, one training of round 5 leans 19° and the other 4°.
- **`shift` is all or nothing per network**: every failure is a rise not
  taken while driving at 0.4 m/s (no network falls). The teacher takes
  it in about half the runs, so the label there is close to a coin
  toss, and a network lands on one side: round 5 seed 0 always rises
  (in 0.16 s), the other three never do. Which of the two is wanted is
  the question under "the teacher in motion" above.
- **Flat is 40/40 for all four.** Standing on one pair the round 5
  networks hold 0.4° RMS pitch in `balance2` (round 4: 9.1°).
- **Terrain is where it was**: 75 to 79 of 80, the same spread between
  two trainings as before (73 and 78 in round 3). Seed 1 of round 5
  fails `stairs` from 4WD (1/5) and seed 1 of round 4 loses five runs
  on four scenarios; the two seed 0 networks lose one and two.
- **The teacher's flat sweep with the option on is 40/40**, and on one
  wheel pair it now stands upright. Peak / RMS pitch, with
  `sample_w_stance=4` and no split in brackets: `balance2` 1.7° / 0.3°
  (14.0° / 10.0°), `drive2` 15° / 5.1° (20° / 11°), `push2` 11° / 3.0°
  (14° / 9.8°), `flip` 12° / 2.6° (17° / 9.9°), `transition` 15° / 4.4°
  (20° / 9.4°); the 4WD scenarios are the same to the digit (`balance4`
  3.7° / 1.1°, `drive4` 10.8° / 2.4°, `push4` 11.2° / 2.8°). The sampler
  standing tilted about 9° on one pair was a known flaw (open problems);
  why this option removes it was not checked. What differs in 2WD with
  it on: the left/right hub PD also runs inside the rollouts, and with
  other gains (20 and 0.3 against 12 and 0.6). The round 5 networks
  have it from the round 5 recordings (`balance2` 0.4°).
- **The teacher's terrain sweep with the option on is 80/80** (78/80
  with the defaults on 28 December, 79/80 with `sample_w_stance=4`; at
  five seeds a row that is "not worse", not a measured gain). The
  2WD rows drive more upright, as on flat. RMS pitch, with
  `sample_w_stance=4` and no split in brackets: `curb` 6.8° (9.4°),
  `stairs_updown` 8.9° (10.0°), `stairs_down` 5.5° (9.3°), `ramp2` 5.2°
  (9.6°), `rampstairs` 7.6° (10.4°), `stairs` 7.4° (12.8°), `course`
  7.4° (10.1°), `random` 6.2° (9.7°). The 4WD rows are within 2° either
  way, except `stairs` (8.0° against 11.3°). Logs in
  `data/split_explore/teacher/`.
- Under the rules of the controller the network cannot start a move the
  teacher could not; before they were enforced, round 5 seed 0 failed
  `transition` 0/10 by rising again right after coming down.

### The calm teacher: the linear MPC's law on open floor (30 December, laptop)

Why: the network wobbles when a person drives it because it copies the
sampler, a random search redone 100 times a second. The linear MPC does
not wobble. The user chose one calmer teacher (not two teachers, not a
switch of controllers): the sampler is given the MPC's linear law and
returns it wherever it finds nothing clearly better. What is built is
described in `docs/MPC_CONTROLLER.md` (`mpc.sample_nominal`, off by
default). Logs and recordings: `data/law/`.

**The law alone** (`mpc.sample_nominal=only`, seeds 0 to 4, 30/30 in 9 s
of wall time; the MPC 30/30). Peak / RMS pitch, the MPC's in brackets:
`balance4` 1.7° / 0.3° (1.8° / 0.3°), `balance2` 1.7° / 0.2° (1.7° /
0.3°), `drive4` 1.7° / 0.2° (1.8° / 0.3°), `drive2` 5.6° / 1.9° (6.4° /
2.0°), `push4` 2.3° / 0.5° (1.9° / 0.4°), `push2` 5.5° / 1.6° (6.1° /
1.8°). It needs no limit on the acceleration of its reference. It is
told the speed the goal point moves at, not `v_ref` (which is 0.4 m/s
for any slower command); the cost and the network keep `v_ref`.

**As the sampler's preferred candidate** (`on`). What the traces showed
and the rules that came of it:

- At a jump of the command the best plan costs 40 to 60% less than the
  law for about 0.3 s, because the cost rates the chase of the goal.
  With a margin of 0.3 the sampler took over at every jump (`drive4`
  peak 9.5°); the margin is 0.7. When a change of stance is asked the
  plan costs a tenth of the law's, and nearing a curb 0.4, 0.24, 0.02.
- The law's cost rises only about 0.4 s before a riser, too late: with
  the law on offer everywhere a curb run fell. It is on offer only with
  no edge within `sample_lead` (0.4 m), in the stance asked, and with
  no split move on.
- After a split move the clusters stand 120° apart and their mean reads
  as the other stance; the law's share in `transition` was 32 to 41% and
  the peak pitch 18° until the law read each side (84 to 89%, 5.8°).

**Searching less while the law drives** (`sample_nominal_every=10`):
the flat set with `shift`, 2 seeds, takes 226 s instead of 1005 s, with
the same passes (17/18; `shift` seed 0 misses either way).

**Standard sweeps** with `on` and every 10, against the teacher of 29
December. Flat 40/40 in 314 s; peak / RMS pitch:

| | Law on | 29 December |
|---|---|---|
| `balance4` | 1.7° / 0.3° | 3.7° / 1.1° |
| `balance2` | 1.7° / 0.2° | 1.7° / 0.3° |
| `drive4` | 1.7° / 0.2° | 10.8° / 2.4° |
| `drive2` | 5.6° / 1.9° | 15.4° / 5.1° |
| `transition` | 7.5° / 2.0° | 15.0° / 4.4° |
| `push4` | 2.3° / 0.5° | 11.2° / 2.8° |
| `push2` | 5.5° / 1.6° | 10.9° / 3.0° |
| `flip` | 10.0° / 2.4° | 11.7° / 2.6° |

Terrain 78/80 in 5762 s (80/80 on 29 December). The law drives 14 to
66% of the ticks of a stairs or curb run, 63% of `ramp4`, 99% of
`ramp2` (3 seeds); the ramps are calm (`ramp4` 6.7° / 1.6° against
13.8° / 3.0°, `ramp2` 5.3° / 1.5° against 15.4° / 5.2°) and the rows
with risers are within 2° RMS of before.

**The law costs 4WD stair descents about one run in ten; why is not
known.** The two falls of the sweep are `stairs_updown` seed 3 and
`stairs_down` seed 0, both starting in 4WD, both at the first drop of
the descent with the sampler driving for a second before. Run again
alone both fall again, and both pass with the law off and with the
search at every replan (`data/law/diag/`). On ten more seeds (5 to 14)
of the two scenarios from 4WD (`data/law/desc_*`):

| 4WD `stairs_down` and `stairs_updown` | Seeds 0 to 4 | Seeds 5 to 14 |
|---|---|---|
| Law off | 10/10 | 19/20 |
| Law on, search every 10th replan | 8/10 | 17/20 |
| Law on, search every replan | | 18/20 |

Searching less is not the cause (3 falls against 2). With the law on 7
of 50 runs fell, with it off 1 of 30: likely a real cost, not proved at
these counts. The states at the edge look alike in the runs that fall
and those that pass (the robot reaches the drop at up to 1 m/s either
way). Withholding the law further from a drop than `sample_lead` while
in 4WD was tried on 31 December and removes the falls of `stairs_down`
(next section). The option stays off by default.

**As labels** (`tools/label_noise.py --runs flat4,flat2`): the spread of
the torques when the same state is asked again is 0 with the law
driving (0.4 to 3.4% of the limits without), and the RMS pitch while
cruising is 0.1° in 4WD and 1.4° in 2WD (3.3° and 5.1°).

**For the student.** The law also depends on the last torques (it is a
low-pass of one to two ticks on them), which the network does not see;
a network without them can only learn the law's slow part. Recordings
note their teacher (`nominal` in the meta), and `tools/train_policy.py`
leaves out, from runs recorded without the law, the rows where the law
is on offer (open floor and the stance asked): 505,489 of the rows of
rounds 0 to 5, all of rounds 2 and 3; 458,169 stay, 319,373 of them
within 0.2 m of an edge. `tools/run_headless.py roam` is the `mixed`
scenario on flat ground, to record the open floor again.

**Rounds c0 and c1: the student of the calm teacher.** Both with the
law on and the search every 10th replan, on the laptop.

- c0, the teacher alone: the flat set, `shift`, `ramp4`, `ramp2`, seeds
  500 to 504 (55 runs, 14 minutes; 54 pass), and `roam`, seeds 500 to
  519 from both start modes (40 runs of 40 s, 71 minutes; none fell).
- c1, DAgger (`dagger_beta` 0.5): the same 55 runs twice, with each c0
  network driving (seeds 600 to 604 and 610 to 614), `curb` (10 runs,
  the seed 0 network) and `roam` (20 runs, the seed 1 network): 140
  runs, 71 minutes.
- Training with rounds 0 to 5 under the rule above: 5 minutes for two
  seeds side by side; the sweeps of one network 3 minutes.

Peak / RMS pitch and passes (5 seeds; `data/c0_student/`):

| | Calm teacher | c0 s0 | c0 s1 | c1 s0 | c1 s1 | Round 5 s0 |
|---|---|---|---|---|---|---|
| `drive4` | 1.7° / 0.2° | 1.7° / 0.6° | 3.5° / 1.4° | 1.7° / 0.3° | 1.7° / 0.3° | 7.9° / 1.6° |
| `drive2` | 5.6° / 1.9° | 12.6° / 3.8° | 16.4° / 4.7° | 6.3° / 2.1° | 5.9° / 2.0° | 15.7° / 5.7° |
| `transition` | 7.5° / 2.0° | 1/5 | 13.1° / 4.2° | 20.2° / 4.6° | 5.6° / 1.4° | 18.8° / 5.5° |
| `push4` | 2.3° / 0.5° | 8.5° / 2.2° | 11.1° / 5.3° | 3.0° / 0.6° | 2.8° / 0.6° | 16.7° / 3.9° |
| `push2` | 5.5° / 1.6° | 7.1° / 2.6° | 5.2° / 1.6° | 5.5° / 1.7° | 5.7° / 1.6° | 13.5° / 6.7° |
| `flip` | 10.0° / 2.4° | 7.6° / 1.7° | 10.2° / 2.3° | 10.2° / 2.4° | 9.4° / 2.3° | 28.8° / 7.0° |
| `shift` | 4/5 | 0/5 | 34.1° / 9.2° | 28.8° / 6.5° | 23.4° / 4.5° | 17.9° / 3.7° |
| `roam` (10 runs) | 40/40 at other seeds | 10/10 | 10/10 | 9/10 | 9/10 | 9/10 |
| `ramp4` | 6.7° / 1.6° | 15.3° / 4.1° | 14.2° / 3.6° | 3.6° / 1.0° | 3.3° / 1.0° | 5.9° / 1.6° |
| `ramp2` | 5.3° / 1.5° | 0/5 | 4/5 | 6.9° / 4.3° | 6.9° / 4.1° | 23.3° / 6.5° |
| Flat, `shift`, `roam` | | 46/55 | 55/55 | 54/55 | 54/55 | 54/55 |
| Terrain | 78/80 | 68/80 | 72/80 | 74/80 | 78/80 | 78/80 |

- **After one DAgger round the network is as calm as its teacher on
  flat ground and ramps**, which is the linear MPC's level; without
  DAgger it is not (the calm teacher visits few states, and a network
  that drifts has no data where it ends up).
- Terrain: one of the two c1 networks equals round 5 (78/80), the other
  loses `stairs` from 4WD (2/5; it reaches the 20 cm top tread and is
  not in a stance there, the old problem of that top) and runs on past
  the end of two 4WD descents (RAN). None fell on terrain.
  No terrain was recorded with the calm teacher except 10 `curb` runs;
  the rows near edges are those of rounds 0 to 5.
- Open: one `roam` run in ten falls (as with round 5), `shift` leans
  more than round 5 (23° to 29° peak against 18°), and the network does
  not see the last torques (see above).

Commands:

    L="--set mpc.sample_nominal=on --set mpc.sample_nominal_every=10"
    # round c0 (teacher) and c1 (DAgger, D = --controller dagger $L
    #   --set mpc.dagger_beta=0.5 --record data/c1, P0/P1 = --set
    #   mpc.policy_path=data/policy_c0_s0.npz / _s1.npz)
    .venv/bin/python tools/run_headless.py flat shift ramp4 ramp2 --controller sampling \
        --sweep --speeds 0.4 --seeds 500-504 $L --record data/c0
    .venv/bin/python tools/run_headless.py roam --controller sampling \
        --sweep --speeds 0.4 --seeds 500-519 $L --record data/c0
    .venv/bin/python tools/run_headless.py flat shift ramp4 ramp2 $D $P0 --seeds 600-604
    .venv/bin/python tools/run_headless.py flat shift ramp4 ramp2 $D $P1 --seeds 610-614
    .venv/bin/python tools/run_headless.py curb $D $P0 --seeds 600-604
    .venv/bin/python tools/run_headless.py roam $D $P1 --seeds 600-609
    .venv/bin/python tools/train_policy.py data/r0 data/r1 data/r2 data/r3 data/r4 data/r5 \
        data/c0 data/c1 --legacy data/r0 data/r1 --pending data/r0 data/r1 data/r2 data/r3 \
        --seed 1 --out data/policy_c1_s1.npz                                  # and --seed 0
    .venv/bin/python tribot_sim.py --terrain flat --controller policy --policy data/policy_c1_s1.npz
    # the law alone against the MPC (seconds)
    .venv/bin/python tools/run_headless.py balance4 balance2 drive4 drive2 push4 push2 \
        --controller sampling --sweep --seeds 0-4 --speeds 0.4 --set mpc.sample_nominal=only
    # the calm teacher: flat set (5 minutes), terrain (1.6 hours)
    .venv/bin/python tools/run_headless.py flat --controller sampling --sweep \
        --seeds 0-4 --speeds 0.4 $L
    .venv/bin/python tools/run_headless.py curb stairs_updown stairs_down ramp4 ramp2 \
        rampstairs stairs course random --controller sampling --sweep --seeds 0-4 \
        --speeds 0.4 $L

### Hard acceleration, 4WD descents, and terrain with the calm teacher (31 December, laptop and pod)

Why: with the gamepad `policy_c1_s1` drives calmly but sometimes flips
its triplets violently when asked to speed up or brake hard. The round
also takes up two of the items left on 30 December: the 4WD stair
descents with the law on, and terrain recorded with the calm teacher.
What is built is described in `docs/MPC_CONTROLLER.md`
(`sample_nominal_drop`, `mpc.sample_edge_anchor`, the `surge` scenario
and the `turn` measure). Logs: `data/law/drop/`, `data/surge/`,
`data/t0_logs/`, `data/t1_logs/`, `data/d1_logs/`, `data/c2_student/`,
`data/d1_student/`.

**More training seeds for round c1** (5 minutes each; flat, `shift` and
`roam` of 55 runs, terrain of 80, falls in the 10 `roam` runs):

| Seed | Flat, `shift`, `roam` | Terrain | `roam` falls |
|---|---|---|---|
| 0 | 54/55 | 74/80 | 1 |
| 1 | 54/55 | 78/80 | 1 |
| 2 | 53/55 | 76/80 | 2 |
| 3 | 53/55 | 79/80 | 2 |
| 4 | 55/55 | 79/80 | 0 |

All five are as calm on flat driving. Training seeds differ by five
terrain runs and by two `roam` falls: `policy_c1_s4` was the one to
drive of that round.

**Hard acceleration (`surge`).** The scenario jumps the command every 1
to 2.5 s for 20 s; `turn` is the furthest a cluster turned from its
start (120° is one flip). At 1.0 m/s, the gamepad's limit, 10 seeds from
each start mode, the same commands for all:

| | Passes | Largest turn, 2WD / 4WD | Peak pitch, 2WD / 4WD |
|---|---|---|---|
| Linear MPC | 19/20 (one 4WD fall) | | |
| The law alone (`only`) | 20/20 | 16° / 10° | 14.3° / 7.4° |
| Calm teacher (`on`) | 20/20 | 16° / 10° | 14° / 8° |
| `policy_c1_s1` | 20/20 | 188° / | 27° / 24° |

The network flips at least once in 4 of its 10 runs from 2WD and gets
nowhere while it does (seed 0 from 2WD: 1.9 m covered against the
teacher's 12.3 m). The teacher does not flip. The cause is the data:
every recording until now commanded 0.15 to 0.6 m/s, and the gamepad
asks up to 1.0.

**4WD stair descents with the law on** (the open question of 30
December). Searching less is not the cause (seeds 5 to 14: every 10th
replan 17/20, every replan 18/20, law off 19/20). The falls come at the
first drop, handed to the sampler 0.4 m before it.
`sample_nominal_drop` withholds the law, on two wheel pairs, within
0.8 m of an edge the robot is on the high side of. `stairs_down` from
4WD:

| | Seeds 0 to 34 |
|---|---|
| Law off | 35/35 |
| Law on | 32/35 |
| Law on, drop rule 0.8 m | 35/35 |

The rule is the default. `stairs_updown` from 4WD with it is 12/15
(seeds 0 to 14; without it the same three seeds 3, 10 and 14 fall, and
with the law off 14/15): there the sampler has been driving since the
climb, so these falls are its own and at these counts not told from
chance. `tools/train_policy.py` keeps, from runs recorded without the
law, the rows on two wheel pairs within 0.8 m of a drop as well.

**Terrain with the calm teacher: the lag at the handover.** Pod rounds
(`cpu5c`, 32 vCPU), law on, search every 10th replan, drop rule on,
seeds never used before:

| | `mixed` (180 runs) | Terrain set (80 runs) |
|---|---|---|
| t0: calm teacher | 154/180 | 74/80, seeds 1000 to 1004 |
| Law off | | 76/80, seeds 1000 to 1004 |
| Calm teacher, `sample_edge_anchor` | | 78/80, seeds 1000 to 1004 |
| t1: calm teacher, `sample_edge_anchor` | 154/180 | 76/80, seeds 1010 to 1014 |

- The six falls of t0's terrain set were all from 2WD and most at the
  first edge. The recordings show why: the law follows its goal point
  about 0.15 m behind while the command speeds up (it does not chase,
  which is why it is calm); 0.4 m before the edge the sampler takes
  over and chases that lag, reaching the edge at a hub speed of 0.9 to
  1.3 m/s leaning 15° to 20°.
- `mpc.sample_edge_anchor` starts the goal and its target again at the
  robot's centre of mass when an edge comes within `sample_lead`, so
  there is no lag to chase. On the same seeds it is 78/80 (two `random`
  runs from 2WD fall; with the law off four runs do). It changes the
  goal, which the network gets as input, so teacher and student must
  agree on it: the setting is stored with a recording and in a
  network's file. The `mixed` and terrain recordings of t0 are kept
  aside in `data/t0_noanchor` and not trained on; `data/t0` holds only
  t0's `surge` runs (flat ground has no edge, so the rule does not
  matter there): 80 runs at 0.6 and 1.0 m/s, 80/80, peak pitch 13.5°
  from 2WD and 6.7° from 4WD at 1.0.
- t1's four terrain falls: `stairs_updown` and `stairs` from 2WD, seed
  1012, both 2.7 s in and before the first riser; `stairs_updown` and
  `course` from 4WD.
- `mixed` is no better with either calm teacher than with the sampler
  alone: 23 falls in 180 in round 0, 26 in t0, 26 in t1 (2WD 70/90, 4WD
  84/90). More of the calm teachers' falls come in the first 5 s (5,
  11, 9). Not looked into.
- The option stays off by default, and so does `mpc.sample_nominal`:
  with the drop rule and the anchor the calm teacher is level with the
  sampler alone on terrain (78/80 and 76/80 on two seed sets against
  76/80), which is the evidence for a default, but the standard sweep
  tables of this document were not run again with it.

**Networks c2: the teacher rounds without DAgger** (r0 to r5, c0, c1,
t0's `surge`, 20 more teacher `surge` runs at 1.0 m/s in
`data/surge/teacher`, t1; 1324 runs, 1,527,051 actions; laptop sweeps
at seeds 0 to 4, `surge` at 0.6 and 1.0 m/s, seeds 0 to 9):

| | Flat, `shift`, `roam` | `surge` | Terrain |
|---|---|---|---|
| `policy_c2_s0` | 54/55 | 36/40 (4 falls from 2WD at 1.0) | 75/80 |
| `policy_c2_s1` | 50/55 (`shift` 0/5, ends in 4WD) | 40/40, peak 26.6° / 21.9° at 1.0 | 79/80 |

At 0.6 m/s both are clean; at 1.0 one falls and the other leans twice
what the teacher does. As on 30 December, the teacher's own runs are
not enough.

**Round d1: DAgger** (the c2 networks driving half the time,
`dagger_beta` 0.5, the anchored calm teacher labelling; pod, 67
minutes): `mixed` seeds 1100 to 1189 (149/180), the terrain set seeds
1100 to 1104 (77/80), `surge` seeds 1100 to 1119 at 0.6 and 1.0 m/s
(78/80, one fall from each mode at 1.0), flat, `shift` and `roam` seeds
1100 to 1104 (55/55). 395 runs.

**Networks d1** (everything above with d1 added: 1719 runs, 2,188,681
actions; five training seeds, 18 minutes for two side by side on the
laptop, the sweeps of one network 3.5 minutes; trained for
`sample_edge_anchor`). `surge` columns are at 1.0 m/s, 2WD / 4WD:

| Seed | Flat, `shift`, `roam` | `surge` | Peak pitch | Largest turn | Terrain |
|---|---|---|---|---|---|
| 0 | 51/55 (`shift` 2/5) | 40/40 | 14.2° / 7.7° | 30° / 9° | 76/80 |
| 1 | 54/55 | 40/40 | 15.1° / 7.5° | 26° / 9° | 74/80 |
| 2 | 54/55 | 40/40 | 16.2° / 7.8° | 68° / 10° | 79/80 |
| 3 | 55/55 | 40/40 | 14.3° / 8.0° | 64° / 10° | 72/80 |
| 4 | 54/55 | 40/40 | 14.8° / 7.4° | 65° / 10° | 76/80 |
| Calm teacher | | 20/20 | 14° / 8° | 16° / 10° | |
| `policy_c1_s1` | 54/55 | 20/20 | 27° / 24° | 188° / | 78/80 |

- **Hard acceleration is cured**: no network flips in any of its 40
  `surge` runs, and at 1.0 m/s all five lean what the teacher leans.
  One DAgger round did it, as on 30 December; the teacher's runs alone
  (c2) did not.
- Flat driving is as calm as round c1 (`drive4` 1.7° / 0.2° to 0.3°,
  `drive2` 5.3° to 5.7° / 1.8° to 1.9°, `push4` 2.6° to 3.0°, the ramps
  2.6° to 3.3° and 4.6° to 5.3° peak).
- **Terrain is not better than round c1** (72 to 79 of 80 over five
  seeds against 74 to 79): recording terrain with the calm teacher did
  not raise it. What fails differs by seed: `rampstairs` from 2WD
  (seeds 0, 1 and 4: falls on the ramp side at 8.9 s, or misses),
  `stairs` (seed 3: 1/5 from 2WD and 3/5 from 4WD, standing at 0.66 m
  at the end, in front of the stairs), `random` from 4WD (one or two
  falls in four of the five).
- `roam` seed 1 from 2WD falls with four of the five networks, at 26 to
  27 s, in a change to 2WD asked while driving (the clusters end 250°
  apart); the teacher passes that run (9.7° peak). The open problem of
  changes of stance while driving, as before.
- The one to drive: `policy_d1_s2` (54/55, 40/40, 79/80).

**The pod.** Two `cpu5c` pods of 32 vCPU at $1.12 an hour, $5.02 in
all (the balance before and after). The first was on a host too slow to
use: a plain Python loop that takes 0.32 s on the laptop took 14 s
there (the CPU at 600 MHz, a load average over 140), and single runs
never finished; it was terminated after 37 minutes ($0.71). A new pod
of the same type ran the loop in 0.17 s. Time a loop before starting a
sweep on a new pod. `pkill -f NAME` over SSH also kills the remote
shell that carries the name in its command line; use
`ps aux | grep "[t]ools/run_"` and kill by process id. Wall times on
the good pod: a `mixed` round of 180 runs about 60 minutes on 17 to 22
jobs, the terrain set of 80 runs 11 minutes alone on 9 jobs and 40
with the other sweeps beside it, 80 `surge` runs 18 minutes on 5 jobs.

Commands:

    L="--set mpc.sample_nominal=on --set mpc.sample_nominal_every=10"
    A="$L --set mpc.sample_edge_anchor=true"
    T="curb stairs_updown stairs_down ramp4 ramp2 rampstairs stairs course random"
    # hard acceleration: any controller, the same commands for a seed
    .venv/bin/python tools/run_headless.py surge --controller policy --sweep --seeds 0-9 \
        --speeds 0.6,1.0 --set mpc.policy_path=data/policy_c1_s1.npz
    .venv/bin/python tools/run_headless.py surge --controller sampling --sweep --seeds 0-9 \
        --speeds 1.0 $L --record data/surge/teacher
    # 4WD descents with and without the drop rule
    .venv/bin/python tools/run_headless.py stairs_down --modes 4wd --controller sampling \
        --sweep --seeds 0-34 --speeds 0.4 $L --set mpc.sample_nominal_drop=0
    # round t0 (pod; of it only the surge runs are trained on)
    .venv/bin/python tools/run_headless.py surge --controller sampling --sweep \
        --seeds 1000-1019 --speeds 0.6,1.0 $L --record data/t0
    # round t1 (pod)
    .venv/bin/python tools/run_headless.py mixed --controller sampling --sweep \
        --seeds 1000-1089 --speeds 0.4 $A --record data/t1
    .venv/bin/python tools/run_headless.py $T --controller sampling --sweep \
        --seeds 1010-1014 --speeds 0.4 $A --record data/t1
    .venv/bin/python tools/train_policy.py data/r0 data/r1 data/r2 data/r3 data/r4 data/r5 \
        data/c0 data/c1 data/t0 data/surge/teacher data/t1 --legacy data/r0 data/r1 \
        --pending data/r0 data/r1 data/r2 data/r3 --seed 0 --out data/policy_c2_s0.npz   # and --seed 1
    # round d1 (pod), with D = --controller dagger --sweep $A --set mpc.dagger_beta=0.5
    #   --record data/d1, P0/P1 = --set mpc.policy_path=data/policy_c2_s0.npz / _s1.npz
    .venv/bin/python tools/run_headless.py mixed $D $P0 --seeds 1100-1189 --speeds 0.4
    .venv/bin/python tools/run_headless.py $T $D $P1 --seeds 1100-1104 --speeds 0.4
    .venv/bin/python tools/run_headless.py surge $D $P1 --seeds 1100-1119 --speeds 0.6,1.0
    .venv/bin/python tools/run_headless.py flat shift roam $D $P0 --seeds 1100-1104 --speeds 0.4
    .venv/bin/python tools/train_policy.py data/r0 data/r1 data/r2 data/r3 data/r4 data/r5 \
        data/c0 data/c1 data/t0 data/surge/teacher data/t1 data/d1 --legacy data/r0 data/r1 \
        --pending data/r0 data/r1 data/r2 data/r3 --seed 0 --out data/policy_d1_s0.npz   # seeds 0 to 4

### The course made harder (31 December)

At the user's request `course` is now a 20° ramp (10° before), a 10 cm
curb, and four 12 cm steps up and four down (two of 10 cm before); 8 m
long. The ramp and the stairs are the course's own (`course_*` in
`TerrainConfig`), so the other terrains are unchanged. **Every `course`
row above this section is on the earlier course**, which is still
`--set terrain.course_ramp_angle_deg=10 --set
terrain.course_stair_steps=2 --set terrain.course_stair_height=0.1`
(checked: `policy_d1_s2` from 2WD, seed 0, gives the run of its sweep
again, 21.8 s and 8.23 m). No recording has a 20° ramp (the `random`
terrain's go to 15°) or a riser over 10 cm.

Single runs at seed 0, 0.4 m/s, no sweep yet:

| | From 2WD | From 4WD |
|---|---|---|
| Sampler | passes, 23.3 s, 32.5° peak | passes, 23.3 s, 44.1° peak |
| Calm teacher, anchored | passes, 23.5 s, 29.5° peak | not run |
| `policy_d1_s2` | passes, 24.6 s, 32.7° peak | falls at 7.4 m, on the way down the stairs |
| Linear MPC | stops in front of the stairs (over `plan_max_height`) | the same |

With 15 cm risers the network stops in front of the stairs from 2WD
(15 cm is `sample_edge_max`, where the goal no longer goes past an
edge) and falls on the way down from 4WD.

### What is next

Not decided. In order of what the rounds point at:

-1. **After round d1 (31 December).** Hard acceleration and flat
   driving are at the teacher's level; what is left is terrain and the
   changes of stance while driving. (a) Whether `mpc.sample_nominal=on`
   with `sample_edge_anchor` becomes the teacher's default: run the
   standard flat and terrain sweeps of this document with both (about
   two hours on the laptop). (b) The networks' terrain failures are
   those of rounds 1 to 5 (the top of the stairs from 2WD, `random`
   from 4WD) and move with the training seed: more terrain data did not
   help, so look at what the network cannot see there before recording
   more. (c) The change to 2WD while driving that fells `roam` seed 1.
   (d) The teacher's early falls in `mixed` (9 to 11 of 180 in the
   first 5 s with the law, 5 without). (e) The last torques as inputs
   of the network, only if it shows rougher than the law somewhere.
0. **Decisions for the user after round 4.** `sample_w_stance` does not
   become the default (the stance asked is a recommendation);
   `sample_split` is the default since 29 December (set it false for
   the iLQG polish, which commit `4a0d797` had broken by passing it the
   split setpoints and which runs again). Open: what the robot should
   do when asked to change stance while driving, where the teacher now
   obeys about half the time and each network always or never.
1. **Compare networks over training seeds, not run seeds.** Three to
   five trainings per data set, and the standard sweeps with more
   terrain seeds for `random` (the only scenario whose seed changes the
   terrain). Laptop, minutes each.
2. **The top of the stairs from 2WD** (`rampstairs`, `stairs`): the
   stance rule could hold on a top as well (it is "open floor" only
   0.4 m from every edge), or the goal could stop where the stance the
   robot is in needs it to.
3. **Outside the nominal case**: other curb heights, speeds, body mass
   and friction, `stairs` / `rampstairs` at other riser heights
   (`--height`), and turning while driving.
4. A DAgger round on `mixed` with the teacher of round 4 (pod), which
   would also replace the rows left out of rounds 0 to 3 and show the
   split teacher on terrain with mode changes.
5. The teacher's falls in the data, and the smoother teachers (polish
   with continuity `w_du` 2): only if the risers remain the limit.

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
`data/r0` and `data/r1` avoids the pod. Rounds 2 and 3 are recorded on
the laptop (54 and 30 minutes), each with the network of the round
before driving, then the final training (15 minutes). Rounds 4 and 5
(the split) are recorded on the laptop too (31 and 38 minutes), round 5
with a round 4 network driving, and each trained twice (20 minutes for
the two side by side). Rounds c0 and c1 (the calm teacher) are recorded
on the laptop too (85 and 71 minutes) with the commands of that
section, and each trained in 5 minutes. Rounds t0, t1 and d1 (31
December) are pod rounds of about an hour each, d1 with the c2 networks
driving; `data/` is 1.3 GB with them.

`tools/check_ilqg.py` does not repeat: the 2 s it drives with the polish
before testing end in another state every run, and about one run in ten
it lands where a contact changes within the tested stages and prints
FAILED on the model test (3 of 32 runs on 30 December; 1 of 14 on commit
`92f70b2`, which introduced it). Run it again before reading a failure
as a regression.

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
    # rounds 2 and 3 (laptop; with W = --set mpc.sample_w_stance=4 --speeds 0.4 --sweep)
    .venv/bin/python tools/run_headless.py transition --controller sampling $W \
        --seeds 300-319 --record data/r2
    .venv/bin/python tools/run_headless.py transition drive2 drive4 --controller dagger $W \
        --seeds 320-334 --record data/r2 \
        --set mpc.policy_path=data/policy_r1.npz --set mpc.dagger_beta=0.5
    .venv/bin/python tools/train_policy.py data/r0 data/r1 data/r2 \
        --legacy data/r0 data/r1 --out data/policy_r2.npz
    .venv/bin/python tools/run_headless.py transition --controller sampling $W \
        --seeds 400-413 --record data/r3
    .venv/bin/python tools/run_headless.py transition --controller dagger $W \
        --seeds 420-439 --record data/r3 \
        --set mpc.policy_path=data/policy_r2.npz --set mpc.dagger_beta=0.5
    .venv/bin/python tools/train_policy.py data/r0 data/r1 data/r2 data/r3 \
        --legacy data/r0 data/r1 --waiting data/r2 --out data/policy_r3.npz   # and --seed 1
    # rounds 4 and 5: the split (laptop; with S = --set mpc.sample_split=true --speeds 0.4 --sweep)
    .venv/bin/python tools/run_headless.py transition --controller sampling $S \
        --seeds 100-119 --record data/r4
    .venv/bin/python tools/run_headless.py shift --controller sampling $S \
        --seeds 100-109 --record data/r4
    .venv/bin/python tools/train_policy.py data/r0 data/r1 data/r2 data/r3 data/r4 \
        --legacy data/r0 data/r1 --pending data/r0 data/r1 data/r2 data/r3 \
        --seed 0 --out data/policy_r4_s0.npz                                  # and --seed 1
    # round 5, with D = --controller dagger $S --set mpc.dagger_beta=0.5
    #                   --set mpc.policy_path=data/policy_r4_s0.npz --record data/r5
    .venv/bin/python tools/run_headless.py transition $D --seeds 200-219
    .venv/bin/python tools/run_headless.py shift $D --seeds 200-209
    .venv/bin/python tools/run_headless.py drive2 push2 $D --seeds 200-204
    .venv/bin/python tools/train_policy.py data/r0 data/r1 data/r2 data/r3 data/r4 data/r5 \
        --legacy data/r0 data/r1 --pending data/r0 data/r1 data/r2 data/r3 \
        --seed 0 --out data/policy_r5_s0.npz                                  # and --seed 1
    # a split network runs with no option set: the weights' file says which kind it is
    .venv/bin/python tools/run_headless.py transition shift --controller policy --sweep \
        --seeds 0-9 --speeds 0.4 --set mpc.policy_path=data/policy_r5_s0.npz
    .venv/bin/python tribot_sim.py --terrain flat --controller policy --policy data/policy_r5_s0.npz
