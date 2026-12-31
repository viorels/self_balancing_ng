# Deployment

How to set up and run the tribot simulation on a fresh Linux machine.

## Requirements

- Linux with a display (the MuJoCo viewer opens an OpenGL window)
- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/) for environment and package management

Install uv if it is missing:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

If you launch from a snap-packaged VS Code, the installer may put `uv` under
`~/snap/code/...` instead of `~/.local/bin`. Force the location with:

```bash
UV_INSTALL_DIR="$HOME/.local/bin" sh -c "$(curl -LsSf https://astral.sh/uv/install.sh)"
```

## Setup

From the repository root:

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

The environment lives in `.venv/` (gitignored). It must be at that exact path:
`.mcp.json` points to `.venv/bin/python` for the MCP simulation server.

Dependencies (`requirements.txt`): numpy, numpy-stl, scipy, mujoco, osqp, mcp,
casadi. scipy and osqp are required by the MPC controller that `robot.py`
loads by default (see `docs/MPC_CONTROLLER.md`); casadi provides the symbolic
terrain-aware model (`controllers/hybrid_plant.py`).

Verify the install:

```bash
.venv/bin/python -c "import mujoco, scipy, osqp, casadi, robot, controllers; print('ok')"
```

Headless checks (no viewer needed):

```bash
.venv/bin/python tools/validate_mpc_plant.py   # models vs MuJoCo, per contact mode
.venv/bin/python tools/validate_terrain_map.py # terrain map vs the configured geometry
.venv/bin/python tools/run_headless.py all     # balance, drive, transition, push, stairs scenarios
.venv/bin/python tools/run_headless.py stairs --mode 4wd --speed 0.4 --seed 3   # one reproducible stair run
.venv/bin/python tools/run_headless.py terrain --sweep   # success rates over seeds, speeds, start modes
.venv/bin/python tools/run_headless.py course --mode 4wd # steep ramp, curb and tall stairs in one run (the MPC stops in front of the stairs: 12 cm risers)
.venv/bin/python tools/plan_step.py --height 0.10        # print a step plan and replay it
.venv/bin/python tools/sample_step.py --height 0.10 --view            # sampling planner on a curb, in the viewer
.venv/bin/python tools/sample_step.py --height 0.10 --steps 4 --view  # ... on a 4-step staircase
.venv/bin/python tools/sample_step.py --height 0.10 --seeds 0-9       # ... success over ten sampler seeds
.venv/bin/python tools/run_headless.py course --controller sampling --seed 0   # the sampler as the whole controller (slow: about 8x real time)
.venv/bin/python tools/run_headless.py flat --controller sampling --sweep --seeds 0-4 --speeds 0.4   # ... its flat scenarios over five seeds
.venv/bin/python tools/label_noise.py                    # the sampling controller's actions as training labels, by regime
.venv/bin/python tools/check_ilqg.py                     # the iLQG polish against rollouts, at a 2WD balancing state
.venv/bin/python tools/run_headless.py mixed --controller sampling --sweep --seeds 100-129 --speeds 0.4 --record data/r0   # record training data
.venv/bin/python tools/train_policy.py data/r0 --out data/policy_r0.npz   # train the network (needs requirements-train.txt)
.venv/bin/python tools/run_headless.py flat --controller policy --set mpc.policy_path=data/policy_r0.npz   # run the network as the controller
```

## Running

Run the simulation with the interactive MuJoCo viewer:

```bash
.venv/bin/python tribot_sim.py
```

Or activate the environment first with `source .venv/bin/activate` and run
`python tribot_sim.py`. Simulation parameters live in `config.py`.

To replay a scripted drive in the viewer (for example the stair traverse
verified headless) without a gamepad, or overriding it:

```bash
.venv/bin/python tribot_sim.py --drive 0.4 --drive-for 30   # 0.4 m/s from t=1 s for 30 s
```

Press R to reset; the scripted drive replays from the reset. `--seed N`
makes the sensor noise identical to the headless run with the same seed.

### Choosing the terrain

Without `--terrain` the viewer shows the terrain configured in `config.py`
(`TerrainConfig`). `--terrain` selects one of the demo terrains, the same
ones the headless scenarios use:

| `--terrain` | What it is |
|---|---|
| `flat` | level floor |
| `stairs` | the configured staircase (two 10 cm risers), a cliff behind the top |
| `stairs_updown` | up the stairs, 0.6 m across the top, down the other side |
| `stairs_down` | the robot starts on the top and drives down |
| `curb` | one riser on to a 2 m plateau, a drop at its end |
| `ramp` | ramp up, plateau, ramp down |
| `rampstairs` | ramp up to a plateau, then the stairs |
| `course` | a 20° ramp up and down, a 10 cm curb with a drop behind it, four 12 cm steps up and four down, in one line (8 m). Its ramp and stairs are steeper and taller than the other terrains' (`course_*` in `config.py`); `--height` and `--slope` set them |

```bash
.venv/bin/python tribot_sim.py --terrain course --drive 0.4            # everything in one run; the MPC stops in front of the 12 cm stairs
.venv/bin/python tribot_sim.py --terrain course --height 0.10 --slope 10 --drive 0.4   # a gentler course the MPC drives to the end
.venv/bin/python tribot_sim.py --terrain curb --height 0.08 --drive 0.4
.venv/bin/python tribot_sim.py --terrain ramp --slope 15 --mode 2wd --drive 0.4
```

- `--height M` sets the riser height of every step (3 to 10 cm is
  stepped; in front of anything taller the robot stops), `--slope DEG` the
  ramp angle.
- `--mode 2wd` starts the robot balancing on one wheel per side; the default
  is 4WD, and the robot shifts to 2WD by itself before a step.
- The camera follows the robot (orbit and zoom with the mouse as usual);
  `--no-follow` leaves it where it is put.
- The console prints a line whenever a planned step changes phase
  (`APPROACH`, `SWEEP`, `TRANSFER`, `RISE`).
- With a gamepad the right stick drives; `--drive` overrides it while active.

### Optional: MCP simulation server

`mcp/mcp_sim_server.py` exposes the running simulation as MCP tools (state
snapshots, drive commands, parameter patching, experiments). Claude Code and
VS Code pick it up from `.mcp.json` automatically once `.venv` exists. To run
it by hand:

```bash
.venv/bin/python mcp/mcp_sim_server.py
```

### Optional: PlotJuggler live plots

The sim streams JSON over UDP to `127.0.0.1:9870`. In PlotJuggler choose
Streaming, UDP Server, port 9870, message parser JSON, and load
`plot_juggler_layout.xml`.

## Updating

After pulling changes that touch `requirements.txt`:

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

To rebuild from scratch, delete `.venv/` and repeat the setup steps.

## Notes

- Headless machines can run MuJoCo physics, but `tribot_sim.py` always opens
  the viewer, so it needs a display or a virtual framebuffer such as Xvfb.
