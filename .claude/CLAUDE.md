# Robot Project Context

This repository contains simulation and control code for a self-balancing triplet robot.

## Robot Structure

The robot's physical structure and design is described in:
- `docs/TRIPLET_BALANCING_ROBOT.md` — human-readable description of the robot's structure, components, and design decisions
- `tribot_description/mjcf/tribot.xml` — contains the definitions of robot's links, joints, sensors, and inertial properties

When answering questions or generating code, always assume familiarity with this robot's structure. Refer to the URDF and the markdown description for joint names, link names, sensor placements, and physical parameters.

## Key conventions
- The robot is simulated using MuJoCo
- Main control strategy is mode-scheduled MPC (`controllers/control_mpc.py`, see `docs/MPC_CONTROLLER.md`); LQR (`control_lqr.py`) remains selectable via `config.sim.controller`
- Headless verification: `tools/run_headless.py` (scenarios, `--sweep` for success rates; `shift` asks for stance changes while driving and after pushes), `tools/validate_mpc_plant.py` (models vs MuJoCo), `tools/validate_terrain_map.py` (terrain map), `tools/plan_step.py` (step plan and replay)
- Steps are planned on the terrain-aware model (`controllers/hybrid_plant.py`, `controllers/step_planner.py`, `controllers/terrain_map.py`, body mass from `controllers/mass_estimator.py`); risers and drops of 3 to 10 cm are stepped
- An experimental sampling controller (`controllers/control_sampling.py`, `config.sim.controller = 'sampling'`, `--controller sampling`) runs predictive sampling on the full MuJoCo scene (`controllers/sampling_planner.py`) as the whole controller, with one cost for every terrain; it plans from the simulator's true state and terrain and is several times slower than real time. `tools/sample_step.py` runs the sampler alone on a step (`--view` to watch). State of that work and what is next: `docs/plans/SAMPLING_CONTROLLER_PLAN.md`
- The sampling controller is being distilled into a small network (teacher and student, section of that name in `docs/MPC_CONTROLLER.md`): `tools/run_headless.py --record DIR` records its actions (scenario `mixed` for varied data), `tools/train_policy.py` trains the network (PyTorch, `requirements-train.txt`), `--controller policy --set mpc.policy_path=FILE` runs it, `--controller dagger` records with the network driving part of the time. The teacher changes stance on open floor by turning the two triplets opposite ways, without leaning (`mpc.sample_split`, on by default; set it false for the iLQG polish; the network then has a third output that starts the move, and `--controller policy` reads from the weights' file which kind it runs). The teacher can hand open floor to the linear MPC's law, which does not wobble (`mpc.sample_nominal=on`, with `mpc.sample_nominal_every=10` to search less while it drives; `NominalLaw` in `controllers/sampling_planner.py`; off by default: with it 4WD stair descents fall about one run in seven against one in thirty); the networks `data/policy_c1_s*.npz` are trained on it and are as calm as the MPC on flat ground; `tools/run_headless.py roam` is `mixed` on flat ground. Teacher options, off by default: `mpc.sample_w_stance` (a weight that makes the lean swing prompt on open floor; 4 in the data of rounds 2 and 3; the user wants the stance asked to stay a recommendation, so it is not a default), `mpc.sample_du_applied` (torque continuity), `mpc.sample_refine=ilqg` (`controllers/ilqg.py`), measured with `tools/label_noise.py`. Compare networks over training seeds (`train_policy.py --seed`): a network's run seeds mostly repeat one outcome
- The main simulation entry point is `tribot_sim.py`; `--terrain flat|stairs|stairs_updown|stairs_down|curb|ramp|rampstairs|course|random` picks a demo terrain (presets in `terrain.py`), `--controller mpc|lqr|sampling|policy` the controller
- A headless run counts only if the robot did not fall, stands where the scenario ends and did not run away (`RAN`, checked on flat scenarios too); flat scenarios must end in the drive mode asked for, and `transition` must stand in 2WD in between; a step replay only if it stayed on its plan
