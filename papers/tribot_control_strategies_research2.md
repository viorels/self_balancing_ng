# Tribot Control Strategies: Unified MIMO Control & Stair Climbing

## The Core Problem

The Tribot is a novel robot that must simultaneously:
1. **Balance** as an inverted pendulum (2WD mode) or maintain stability (4WD mode)
2. **Transition** between modes by rotating the triplet hubs 60°
3. **Climb stairs** at 175 mm step height by sequentially rotating hubs 120° per step
4. **Do all of the above** with only 4 motors: 2 drive (1.0 Nm) and 2 triplet (5.0 Nm)

No published work combines all three capabilities on a single platform. The closest analog is the Onozuka/Shino inverted-pendulum wheelchair (ROBOMECH Journal, 2020) — an iBOT-like design with rotary links between front/rear wheels and a slider for CoG control, which climbs 140 mm stairs while actively balancing. Their key insight applies directly: **the pitch equation of motion has no actuator — pitch is controlled indirectly through the coupling of all other actuated DoFs**. This is exactly the Tribot's situation.

---

## Physical Constraints That Drive Every Design Decision

### The torque budget is asymmetric and tight

| Motor | Torque | What it does |
|-------|--------|-------------|
| Drive (×2) | 1.0 Nm | Ground force → pitch balance, position, yaw |
| Triplet (×2) | 5.0 Nm | Hub rotation → mode change, CoG shift, stair climbing |

The drive motors create pitch torque *indirectly* — they accelerate the wheel base, and the body's inertia resists, creating a pitching moment. The triplet motors shift the ground contact point, so gravity does the pitching. Neither is a "pitch actuator" in the classical sense.

### The triplet is NOT a reaction wheel

A reaction wheel stores angular momentum in a spinning flywheel with no ground contact. The triplet does the opposite:
- It **repositions where the ground pushes up** relative to the body CoG
- In 4WD: shifts a virtual support point between the two grounded wheels
- In 2WD: physically relocates the single ground contact forward/backward
- The mechanism is **ground-coupled**, not inertially decoupled

This means: triplet torque is bounded by *position limits* (0° to 120° range per step), not by flywheel saturation. It can hold steady-state torque at any fixed angle. But it cannot produce arbitrary pitch corrections without moving the ground contact — every balance action changes the robot's footprint.

### Step height vs. triplet circumradius

The triplet circumradius is 0.12 m. A 175 mm residential stair riser exceeds this. The robot **cannot simply roll over a step** — it must use a dynamic climbing strategy where the hub rotation lifts the body while the wheel on the upper step provides the support pivot. This is fundamentally different from passive tri-star climbing.

---

## Strategy 1: Gain-Scheduled LQR with Continuous Triplet-Angle Parameterization

### Concept

Treat the triplet angle φ as a **scheduling parameter** that continuously changes the plant dynamics. At each φ, linearize the full nonlinear model and solve the algebraic Riccati equation to get optimal LQR gains K(φ). Interpolate between discrete solutions for smooth gain variation.

This is exactly what Onozuka et al. (2020) implemented: they computed 36 LQR gain matrices at 10° intervals of rotary link angle and used bilinear interpolation for continuous scheduling. The Tribot's scheduling is simpler (1D parameter φ vs. their 2D φ_left × φ_right).

### State vector and inputs

```
State:  x = [θ_pitch, θ̇_pitch, x_wheel, ẋ_wheel, φ_hub, φ̇_hub, ∫θ_pitch]

        θ_pitch  = body pitch angle (from IMU)
        x_wheel  = forward position (from wheel encoder integration)
        φ_hub    = triplet angle (from hub encoder), combined: (φ_L - φ_R)/2
        ∫θ_pitch = integral of pitch error (eliminates steady-state lean)

Inputs: u = [τ_drive, τ_triplet]

        τ_drive   = drive motor torque (applied as described in URDF doc)
        τ_triplet = triplet motor torque (anti-symmetric L/R split)
```

### Plant model at each operating point

The equations of motion follow from the Lagrangian. For each fixed φ₀, linearize:

```
ẋ = A(φ₀)·x + B(φ₀)·u
```

Where A(φ₀) captures:
- At φ=0° (4WD): body pivots about hub axis, L_pend = 0.247 m, I_eff = 0.222 kg·m²
- At φ=60° (2WD): entire robot above ground contact, L_pend = 0.381 m, I_eff = 0.574 kg·m²
- At intermediate φ: support transitions between two-wheel polygon and one-wheel point

B(φ₀) captures the torque-to-acceleration mapping through the free-hub-trick:
- Drive torque → ground force → pitch moment (varies with contact geometry)
- Triplet torque → hub rotation → support point shift → gravitational moment

### Implementation for simulation

1. **Derive symbolic EoM** in Python/SymPy from the URDF parameters
2. **Discretize φ** at 5° intervals from 0° to 120° → 25 operating points
3. **Solve DARE** (discrete algebraic Riccati) at each point using scipy
4. **Store gain tables** K[i] for i=0..24
5. **Runtime**: measure φ from encoder, linearly interpolate K(φ), apply u = -K(φ)·x

### Advantages
- **Computationally trivial at runtime** — a table lookup + matrix multiply, runs on any MCU
- **Guaranteed local stability** at each operating point (Riccati solution)
- **Smooth transitions** — no mode switching, gains morph continuously as φ changes
- **Well understood** — standard gain-scheduled LQR, mature MATLAB/Python tooling

### Disadvantages
- **No formal stability guarantee** between operating points if gains change too fast relative to the scheduling parameter rate of change (the classical gain-scheduling caveat)
- **Cannot anticipate** — it's a feedback controller with no prediction horizon, so fast transitions or stair climbing where the plant changes rapidly may exceed the response bandwidth
- **Constraint handling is ad-hoc** — motor torque limits, triplet angle limits, wheel-on-stair-edge constraints must be handled by saturating outputs, not by the optimizer
- **Single linearization** at each φ₀ — large pitch excursions (>15°) invalidate the linear model

### Tuning guidance

The Q and R matrices control the tradeoff. Key weights:

```python
# Pitch balance is safety-critical — weight it highest
Q = diag([
    5000,    # θ_pitch — high, prevents fall
    200,     # θ̇_pitch — moderate damping
    10,      # x_wheel — low, position tracking is secondary
    5,       # ẋ_wheel — velocity regulation
    100,     # φ_hub — hold triplet position
    10,      # φ̇_hub — damp triplet oscillation
    500      # ∫θ_pitch — integral action, eliminates lean
])

# Triplet motor has 5x more torque — penalize it less
R = diag([
    50,      # τ_drive — expensive (only 1.0 Nm available)
    10       # τ_triplet — cheaper (5.0 Nm available)
])
```

The asymmetric R naturally makes the controller prefer triplet torque for low-frequency CoG management while reserving the limited drive torque for fast pitch corrections — exactly the frequency separation you want.

---

## Strategy 2: Nonlinear MPC with Full Transition Planning

### Concept

Instead of reacting to plant changes, MPC **predicts** the full trajectory over a horizon N and optimizes all four motor commands simultaneously, subject to hard constraints. This is the only approach that can plan stair climbing trajectories — it knows that rotating the hub 120° will change the contact geometry and plans the balancing torques accordingly.

### Formulation

```
minimize   Σ_{k=0}^{N-1} [ x_k'·Q·x_k + u_k'·R·u_k + Δu_k'·S·Δu_k ]

subject to:
    x_{k+1} = f(x_k, u_k)              # nonlinear dynamics
    |τ_drive| ≤ 1.0 Nm                  # drive motor limit
    |τ_triplet| ≤ 5.0 Nm                # triplet motor limit
    |θ_pitch| ≤ 0.3 rad (~17°)          # fall prevention
    φ_hub ∈ [φ_min, φ_max]              # triplet angle range
    contact constraints(φ_hub, terrain)  # wheel-on-step geometry
```

The Δu term penalizes control rate-of-change, preventing bang-bang chatter.

### Solver choice: acados with HPIPM

For real-time NMPC on this system:
- **State dimension**: 7 (or 9 with left/right split)
- **Control dimension**: 2 (or 4 with left/right split)
- **Horizon**: N = 20–50 steps at dt = 10–20 ms → 200 ms to 1 s lookahead
- **Solver**: acados SQP_RTI (Sequential Quadratic Programming, Real-Time Iteration)
- **Expected solve time**: 1–5 ms on Cortex-A class processor (RPi 4, Jetson Nano)

The RTI scheme solves one QP iteration per control step, maintaining a warm-started solution that tracks the true optimum as the system evolves. This is fast enough for 100 Hz control.

### Stair climbing with MPC

During stair climbing, the MPC solves a more complex problem:

**Phase 1 — Approach**: Drive forward in 4WD until front wheels contact riser. Detect contact via motor current spike or IMU disturbance.

**Phase 2 — Weight transfer**: Shift CoG over the rear wheels by moving φ toward the next climbing configuration. This is analogous to Onozuka's "center-of-gravity control phase."

**Phase 3 — Hub rotation (the climb)**: Rotate hubs by 120° to plant the next wheel on the upper step. During this phase, the pitch equation is dominated by inertial coupling — the MPC must plan the wheel torque and hub torque profiles simultaneously to keep θ_pitch ≈ 0 while the hub rotates.

**Phase 4 — Settle**: The new grounded wheel is on the upper step. Arrest residual pitch velocity and stabilize.

The key MPC advantage: in Phase 3, the optimal hub rotation profile is NOT constant-velocity. The MPC discovers that:
- Start slowly (low inertial coupling, maintain balance)
- Accelerate through the middle (minimize time in unstable configurations)
- Decelerate before landing (reduce impact, smooth transition)

This S-curve profile emerges naturally from the optimization — no manual trajectory design needed.

### Advantages
- **Constraint-aware**: respects torque limits, angle limits, and contact geometry
- **Predictive**: plans through transitions rather than reacting to them
- **Handles stair climbing**: the only strategy that can explicitly optimize the climbing trajectory
- **Natural S-curve profiles**: optimal hub rotation trajectories emerge from the cost function
- **Unified**: one controller for all modes — 4WD, 2WD, transitions, and climbing

### Disadvantages
- **Computational cost**: 1–5 ms per solve is feasible but requires ARM Cortex-A class processor, not a bare MCU
- **Model accuracy matters**: NMPC relies on the prediction model being correct; model-plant mismatch degrades performance
- **Tuning complexity**: horizon length, cost weights, constraint margins, and solver parameters all interact
- **Contact modeling**: stair climbing requires accurate contact geometry in the prediction model, which changes step-to-step
- **Nonconvexity**: the NLP may have local minima, especially during contact transitions; good initialization is critical

### Implementation path for simulation

1. **MuJoCo model** from your URDF (convert with mujoco.load_model_from_path after URDF→MJCF)
2. **CasADi dynamics** model matching the MuJoCo plant (symbolic EoM)
3. **acados OCP** (Optimal Control Problem) definition with the CasADi model
4. **Python simulation loop**: MuJoCo steps physics, acados solves OCP, apply control
5. **Validate** on flat ground (balance), then transition (4WD↔2WD), then stairs

---

## Strategy 3: Hierarchical Control with Finite State Machine

### Concept

Split the problem into layers that run at different rates:

```
Layer 3: Mission Planner (1 Hz)
    "I need to climb these stairs" → generates waypoints and mode sequence

Layer 2: Trajectory Generator (10–50 Hz)
    Given current mode and target, generates reference trajectories for
    φ_hub(t), x_wheel(t), θ_pitch_ref = 0
    Uses pre-computed trajectory libraries for stair climbing phases

Layer 1: Tracking Controller (200–500 Hz)
    Gain-scheduled LQR (Strategy 1) tracks the references from Layer 2
    Handles fast disturbance rejection and motor-level control
```

### Stair climbing as a Finite State Machine

```
DRIVE_4WD → detect step → PREPARE_CLIMB → COG_SHIFT → HUB_ROTATE_120 → SETTLE → DRIVE_4WD
    ↑                                                                        |
    └────────────────── repeat for each step ────────────────────────────────┘
```

Each state has:
- **Entry conditions** (encoder/IMU thresholds)
- **Feedforward trajectory** for hub and wheels (pre-computed offline)
- **LQR feedback** for disturbance rejection around the trajectory
- **Exit conditions** (trajectory completion + stability check)

### The Onozuka insight applied to Tribot

Onozuka's key finding: when hub rotation speed increases, **inertial coupling forces** (from hub acceleration and slider acceleration) create moments on the pitch angle that the static CoG-balance feedforward doesn't compensate. The grounding wheels then move to absorb these moments, potentially rolling off the step.

Their solution: compute the **dynamic equilibrium equation** (the pitch EoM with θ_pitch = θ̇_pitch = θ̈_pitch = 0) and use it to derive a corrected feedforward trajectory for the slider (our analog: the drive wheel velocity).

For the Tribot, the analogous correction is:

```
τ_drive_ff = -(inertial moment from hub rotation) / (moment arm of drive torque)

where inertial moment ≈ I_hub · φ̈ + m_body · L_cog · (d²/dt²)(contact_shift(φ))
```

This feedforward term, added to the LQR feedback, prevents the wheels from drifting on the step during hub rotation — critical for 175 mm stairs where tread depth is limited.

### Advantages
- **Easiest to implement and debug** — each layer can be tested independently
- **Lowest computational requirement** — LQR at the bottom, simple state machine at top
- **Transparent behavior** — you can inspect exactly which state the robot is in and why
- **Pre-computed trajectories** are fast and reliable for known stair geometries
- **Proven architecture** — Onozuka validated this on real hardware climbing 140 mm stairs

### Disadvantages
- **Hard mode switches** — transitions between FSM states can create discontinuities unless carefully handled with ramp functions
- **Fixed trajectory library** — pre-computed trajectories work for known stair dimensions but don't generalize to arbitrary obstacles
- **No online optimization** — cannot adapt the climbing trajectory in real-time if the stair dimensions differ from expected
- **Conservative** — safety margins must be large to cover the lack of prediction, resulting in slow climbing (Onozuka achieved 5 s per step in the link rotation phase, vs. their theoretical ~2 s)

---

## Strategy 4: Reinforcement Learning (sim-to-real)

### Concept

Train a neural network policy π(x) → u in simulation (MuJoCo) that maps observations to motor commands across all modes. The policy implicitly learns the optimal control for balancing, transitions, and stair climbing without any explicit mode switching.

### Why this is attractive for Tribot

The Tribot's dynamics change discontinuously when wheels make/break contact with stair edges. Model-based methods (LQR, MPC) struggle at these contact transitions. RL, trained across millions of randomized episodes, learns robust policies that handle contact uncertainty naturally.

Recent work on wheel-legged robots (ETH Zurich's ANYmal on wheels, 2024) shows that RL policies can achieve terrain-adaptive locomotion including stair climbing with **zero explicit mode switching** — the policy smoothly blends between driving and stepping based on proprioceptive feedback alone.

### Training setup

```python
# Observation space (what the policy sees)
obs = [
    θ_pitch, θ̇_pitch,           # body orientation (from IMU)
    ẋ_wheel_L, ẋ_wheel_R,        # wheel velocities (from encoders)
    φ_L, φ_R, φ̇_L, φ̇_R,         # hub angles and velocities
    τ_drive_prev, τ_triplet_prev, # previous commands (for smoothness)
    gravity_vector,                # projected gravity in body frame
    # Optional: contact flags, height estimate
]

# Action space
act = [τ_drive_L, τ_drive_R, τ_triplet_L, τ_triplet_R]  # normalized to [-1, 1]

# Reward function (the critical design choice)
reward = (
    - 10.0 * |θ_pitch|           # stay upright (dominant term)
    - 1.0 * |θ̇_pitch|           # minimize pitch rate
    + 2.0 * v_forward             # move forward
    - 0.01 * |τ|²                # energy penalty
    - 5.0 * (fell)               # large penalty for falling
    + 10.0 * (climbed_step)      # reward for successfully ascending
    - 0.1 * |Δτ|²               # smoothness penalty
)
```

### Domain randomization for sim-to-real transfer

```
Randomize:
    body_mass      ± 20%
    cog_height     ± 10%
    motor_torque   ± 15%
    friction_coeff [0.5, 1.2]
    stair_height   [140, 200] mm
    stair_depth    [220, 300] mm
    IMU_bias       ± 0.02 rad/s
    motor_delay    [1, 10] ms
    encoder_noise  ± 0.5°
```

### Training curriculum

1. **Phase 1** — Balance on flat ground (2WD and 4WD)
2. **Phase 2** — 4WD↔2WD transitions while balancing
3. **Phase 3** — Small steps (50 mm), then increase to 175 mm
4. **Phase 4** — Full stair sequences with varying dimensions
5. **Phase 5** — Add external disturbances (pushes, slope changes)

### Advantages
- **No explicit mode switching** — the policy learns smooth transitions
- **Handles contact uncertainty** — trained across randomized contacts
- **Potentially superhuman performance** — can discover control strategies that humans wouldn't design (e.g., using hub micro-oscillations for stabilization)
- **Generalizes to unseen terrain** with sufficient domain randomization

### Disadvantages
- **No formal stability guarantees** — the policy is a black box
- **Sim-to-real gap** — contact dynamics are notoriously hard to simulate accurately; the policy may fail on real hardware
- **Training time** — millions of episodes, hours to days of GPU training
- **Debugging is hard** — when the policy fails, there's no state machine to inspect
- **Sample efficiency** — each curriculum change may require full retraining
- **Reward engineering** — the reward function must be carefully designed to avoid reward hacking (e.g., the robot learning to avoid stairs entirely to maximize survival)

---

## Comparison Matrix

| Criterion | Gain-Sched LQR | NMPC (acados) | Hierarchical FSM | RL (sim-to-real) |
|-----------|----------------|---------------|-------------------|------------------|
| **Compute** | μC (STM32) | Cortex-A (RPi4) | μC + state logic | Cortex-A (inference) |
| **Flat balance** | Excellent | Excellent | Excellent | Very good |
| **Mode transition** | Good (smooth) | Excellent (planned) | Fair (discontinuous) | Excellent (learned) |
| **Stair climbing** | Poor (no planning) | Excellent (optimized) | Good (pre-computed) | Good (if trained) |
| **Robustness** | Good (within linear regime) | Good (within model accuracy) | Fair (fixed margins) | Excellent (domain-randomized) |
| **Energy efficiency** | Good (natural from R weights) | Excellent (optimized) | Fair (conservative) | Good (if rewarded) |
| **Implementation time** | 2–4 weeks | 4–8 weeks | 3–6 weeks | 6–12 weeks |
| **Debug/tune ease** | Easy | Moderate | Easy | Hard |
| **Formal guarantees** | Local stability | Recursive feasibility | Per-mode stability | None |
| **Hardware deployment** | Straightforward | Moderate (solver porting) | Straightforward | Moderate (inference engine) |

---

## Recommended Implementation Roadmap

### Phase 1: Simulation Foundation (Weeks 1–3)

1. Convert URDF to MuJoCo MJCF
2. Implement the free-hub torque trick in MuJoCo callbacks
3. Validate against analytical predictions (4WD stability, 2WD balance frequency)
4. Build stair terrain (175 mm rise, 280 mm tread)

### Phase 2: Baseline Controller (Weeks 3–5)

Implement **Strategy 1 (Gain-Scheduled LQR)** as the baseline:
- Derive symbolic EoM with SymPy
- Compute K(φ) tables at 5° intervals
- Validate: static balance → perturbation recovery → 4WD↔2WD transition

This gives you a working balancing robot in simulation that you can build on.

### Phase 3: Stair Climbing with FSM (Weeks 5–8)

Add **Strategy 3 (Hierarchical FSM)** on top of the LQR baseline:
- Implement the Onozuka-style dynamic equilibrium feedforward correction
- Design the 4-phase stair climbing state machine
- Pre-compute hub rotation trajectories (polynomial or trapezoidal velocity profiles)
- Validate: single step → multi-step sequence

### Phase 4: Upgrade to MPC (Weeks 8–12)

Replace the LQR inner loop with **Strategy 2 (NMPC)**:
- Port the CasADi dynamics model to acados
- Start with short horizon on flat ground, extend to transition and climbing
- The FSM from Phase 3 becomes the trajectory reference generator for the MPC
- Validate: compare energy consumption and climbing speed vs. FSM+LQR

### Phase 5: Hardware Deployment (Weeks 12–16)

- Port the Phase 2 LQR controller to embedded hardware first (simplest, most debuggable)
- Validate balance on flat ground with real sensors (IMU complementary filter + encoders)
- Add FSM stair climbing with conservative margins
- (Optional) Deploy MPC if compute budget allows, otherwise keep LQR+FSM

### Phase 6 (Optional): RL Enhancement (Weeks 16+)

- Use the MuJoCo simulation from Phase 1 as the RL training environment
- Train policy with domain randomization
- Validate in sim, then careful real-world transfer
- RL becomes the primary controller; MPC/LQR becomes the safety fallback

---

## Critical Implementation Notes

### Anti-symmetric torque split — get this right first

Every controller output τ_triplet_combined must be split:
```
τ_triplet_L = +τ_triplet_combined
τ_triplet_R = -τ_triplet_combined
```
Getting this sign wrong produces opposite rotations instead of synchronized ones. Validate this in simulation before anything else.

### Drive motor cancellation on hub

The free-hub trick means your controller sees clean dynamics (drive torque → body + wheels, triplet torque → hub only), but the simulation must implement it correctly:
```
wheel_joint_torque = +τ_drive / 3        # split across 3 belt-coupled wheels
hub_joint_torque   = -τ_drive + τ_triplet # cancel wheel reaction, add triplet command
```

### The 175 mm stair problem

Your triplet circumradius is 0.12 m (120 mm). The wheel radius is 0.058 m. In 2WD, the hub sits 0.178 m above ground. A 175 mm step is **just barely below hub height** — meaning during the 120° rotation to climb a step, the hub axis must rise approximately 175 - 58 = 117 mm, which is within the 120 mm circumradius but with very little margin.

This means:
- The climb is geometrically possible but kinematically tight
- Wheel slip on the step edge is the primary failure mode
- The approach angle must be nearly perpendicular to the riser
- The body must lean **backward** slightly during the climb to keep CoG over the support point
- Friction coefficient > 0.6 is required (per the Curved-Spoke Tri-Wheel analysis by Kim et al.)

### State estimation for hardware

The minimum viable state estimator is a complementary filter:

```
θ_pitch = α · (θ_prev + gyro_y · dt) + (1-α) · atan2(accel_x, accel_z)

where α ≈ 0.98 at 500 Hz sample rate
```

Critical: during hub rotation, the accelerometer sees **translational acceleration** from the moving mass, not just gravity. This corrupts the tilt estimate. The solution (from the Wheelbot team, 2022): estimate the translational acceleration from the dynamic model and subtract it from the accelerometer reading before computing tilt. For the Tribot, this means:

```
accel_corrected = accel_measured - model_predicted_translational_accel(φ, φ̇, φ̈)
θ_accel = atan2(accel_corrected_x, accel_corrected_z)
```

This model-compensated complementary filter is essential for stable control during stair climbing.
