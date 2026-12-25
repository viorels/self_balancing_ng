# Balancing Algorithms for the Triplet Robot — Three Candidates

Three balancing algorithms, ordered from simplest implementation to most accurate
physics. Each handles the triplet-angle nonlinearity in a fundamentally different
way:

| # | Algorithm | Strategy for the nonlinearity |
|---|-----------|-------------------------------|
| 1 | Gain-scheduled LQR — K(φ) table | **Freeze it** — linearize at many fixed φ, interpolate gains |
| 2 | Koopman-lifted LQR (EDMD) | **Embed it** — lift the state so dynamics become linear in sin φ, cos φ features |
| 3 | Nonlinear MPC | **Embrace it** — predict over a horizon with the full nonlinear model |

The current `controllers/control_lqr.py` linearizes the cart–pendulum **once, at
upright, at a fixed triplet angle** — its 4-state model contains no φ at all. All
three candidates below are MIMO: `u = [τ_drive, τ_triplet]`. The triplet motor's
5.0 Nm budget is 5× the drive motor's 1.0 Nm, and leaving it out of the balance
loop discards most of the robot's control authority.

---

## Where the Nonlinearity Lives

Every claim below follows from the geometry in `TRIPLET_BALANCING_ROBOT.md`.
Define **Δ** = angular offset of the grounded spoke from bottom-dead-center
(Δ ∈ [−60°, +60°] since spokes are 120° apart), with Δ following the combined
triplet angle φ = (φ_L + φ_R)/2.

**1. Contact kinematics are sinusoidal in φ.**

```
hub height:        h(φ)  = r_w + R·cos Δ        (0.118 m … 0.178 m)
contact x-offset:  x_c(φ) = R·sin Δ              (−0.104 m … +0.104 m)
```

A first-order Taylor expansion of these is only valid for a few degrees around
any operating point. Over the working range 0°–120° (4WD ↔ 2WD ↔ flip) the
small-angle assumption fails completely.

**2. The contact count switches.** Near φ = 0° (4WD) each side rests on two
wheels — a support polygon with a *virtual* support point that shifts inside it.
Past the weight-transfer angle, each side rides one wheel — a point contact that
physically relocates. This is a **hybrid (nonsmooth) transition**: the plant does
not merely bend, it changes structure. No single linear model can span it.

**3. Pendulum parameters migrate with φ.** The pivot moves from the hub axis
(4WD-B) to the ground contact (2WD), and the pole changes composition:

```
                       4WD (φ=0°)      2WD (φ=60°)
pivot                  hub axis        ground contact
pole CoG distance      0.247 m         0.381 m
pole inertia I_eff     0.222 kg·m²     0.574 kg·m²
natural freq ω₀        5.45 rad/s      4.66 rad/s
gravity torque @ hub   0 Nm/rad        ≈ 0.39 Nm/rad
```

**4. The input map itself is φ-dependent.** Triplet torque creates pitch by
shifting the support point; its authority scales as ∂x_c/∂φ = R·cos Δ — maximal
in 2WD stance, and reversing sign as a spoke crosses bottom-dead-center during a
flip. A constant B matrix cannot represent an actuator whose effectiveness (and
sign) depends on the state.

**5. Large-angle terms.** sin θ gravity (linearization valid to roughly ±15°
pitch), θ̇·φ̇ Coriolis products during flips, and rolling-inertia coupling
(the triplet is **not** a reaction wheel — it pushes on the ground, pitfall #2).

---

## Algorithm 1 — Gain-Scheduled LQR: K(φ) Gain Table

*Simple implementation. Piecewise-linear physics.*

### Idea

Treat φ as a slowly-varying scheduling parameter. Offline, linearize the plant at
a grid of triplet angles and solve one Riccati equation per grid point. At
runtime, look up and interpolate the gain — a table lookup plus one small
matrix–vector multiply.

### State and input

```
x = [pos, vel, θ − θ_eq(φ), θ̇, φ − φ_ref, φ̇]      (6 states)
u = [τ_drive, τ_triplet]                             (2 inputs)
```

θ_eq(φ) is the trim pitch that puts the CoG over the support point at that
triplet angle — already computable with `compute_pitch_from_triplet` in
`controllers/triplet_controller.py`.

### Offline pipeline (per grid point φ₀, every 5° from 0° to 120° → 25 points)

1. **Trim**: set the sim to φ₀, pitch = θ_eq(φ₀), all velocities zero.
2. **Linearize numerically** with `mujoco.mjd_transitionFD(model, data, eps,
   centered, A, B, C, D)` — finite-difference derivatives of the *actual*
   simulated step. No hand-derived equations of motion; the contact geometry,
   the free-hub torque trick, belt coupling, and joint damping are all captured
   automatically, exactly as simulated.
3. **Solve the Riccati equation** → K(φ₀). The solver already exists
   (`_solve_care` / `compute_lqr_gain` in `control_lqr.py`); since
   `mjd_transitionFD` returns discrete-time A, B, use the discrete variant
   (DARE) or convert.
4. **Record the trim feedforwards**: θ_eq(φ₀) and the triplet hold torque
   τ_t,ff(φ₀) (the gravity coupling — 0 in 4WD, rising to ≈ 0.39 Nm/rad · θ in
   2WD).

### Runtime (ESP32-trivial)

```
φ  = (φ_L + φ_R) / 2                # symmetric convention — no R sign flip
K  = interp(K_table, φ)             # linear interpolation between grid points
u  = u_ff(φ) − K · (x − x_ref(φ))
```

### Precedent

Onozuka & Shino (2020) balanced an iBOT-like stair-climbing wheelchair with
exactly this scheme: 36 LQR gain matrices at 10° link-angle intervals with
bilinear interpolation. The Tribot's version is simpler — a 1-D schedule.
(See `papers/tribot_control_strategies_research2.md`, Strategy 1.)

### Pros / Cons

**Pros**
- Days of effort; heaviest piece (CARE solver) already exists in the repo.
- Runtime cost identical to today's LQR — table + 2×6 matmul, any MCU.
- Local optimality and guaranteed local stability at every grid point.
- The trim + FD-linearization tooling is a direct building block for
  Algorithm 3.

**Cons**
- Valid only while φ̇ is slow relative to the pitch dynamics (the classical
  gain-scheduling caveat) — fine for balance and gentle 4WD↔2WD transitions,
  *not* valid during a 230 ms emergency flip.
- No constraint handling: the 1.0 Nm drive limit is enforced by clipping, which
  the optimizer knows nothing about.
- Each gain is only trustworthy within ±10–15° of pitch of its trim point.

---

## Algorithm 2 — Koopman-Lifted LQR (EDMD)

*Medium implementation. One globally-linear surrogate of the nonlinear physics.*

### Idea

Instead of many local linear models, build **one** linear model in a higher-
dimensional space. Lift the state through nonlinear basis functions chosen to
match the known structure of the plant (the sinusoidal contact kinematics from
the preamble), so that the dynamics become approximately linear in the lifted
coordinates:

```
z = ψ(x) = [pos, vel, θ, θ̇, φ, φ̇,
            sin φ, cos φ,          ← contact kinematics  h(φ), x_c(φ)
            θ·cos φ,               ← pitch–authority cross-coupling
            θ̇·φ̇,                 ← Coriolis product
            (optional) contact-mode indicator σ(φ)]

z⁺ ≈ A z + B u                     ← fit offline, then ONE Riccati solve
u  = −K ψ(x)                       ← runtime: a few trig calls + matmul
```

This refines Idea 3 in `BALANCING_IDEAS.md` with a concrete basis and data plan.

### Offline pipeline

1. **Excite**: run sim rollouts with PRBS / chirp signals on *both* torque
   channels, around trims spanning the full φ range and both contact modes.
   The MCP sim bridge (`sim_run_experiment`, the `lean_analysis.py` pattern)
   already provides the scripting hooks.
2. **Fit** A, B by least squares over (z, u, z⁺) triples — EDMD with inputs.
   A plain `numpy.linalg.lstsq` is sufficient at this dimension.
3. **Validate before trusting**: check *multi-step* (50–100 step) open-loop
   prediction error on held-out rollouts, per region of φ. A model that fits
   one-step transitions but drifts over a pitch-oscillation period will produce
   a K that destabilizes.
4. **Solve one DARE** on the lifted system with Q lifted accordingly
   (penalize the physical coordinates, zero-weight the auxiliary ones).

### Pros / Cons

**Pros**
- A single K covers the whole φ range — no scheduling, no switching logic, no
  interpolation artifacts. Gains effectively vary with φ *through* the sin φ /
  cos φ features, smoothly and automatically.
- Captures cross-couplings (θ·cos φ) that per-point linearization represents
  only at grid points.
- Still ESP32-friendly: ψ(x) is a few trig ops; the control law is one
  (2 × ~12) matmul.
- Handles moderately fast φ̇ better than gain scheduling, because φ̇ enters the
  fitted dynamics as data rather than being assumed zero.

**Cons**
- Quality lives and dies on the basis choice; a poor basis gives a biased
  model with no warning at fit time (hence validation step 3).
- The 4WD↔2WD contact-count switch is still nonsmooth — a polynomial/trig basis
  smooths over it. Mitigations: add a contact-mode indicator feature, or fit
  two lifted models (per contact mode) and hand over between them.
- Purely data-driven within the excitation envelope — extrapolates poorly to
  states never visited (e.g. large pitch during a botched flip).
- Still unconstrained: torque limits handled by clipping, as with Algorithm 1.

---

## Algorithm 3 — Nonlinear MPC

*Most accurate physics. Optimal and constraint-aware.*

### Idea

Solve, at every control step, a finite-horizon optimal control problem using the
**full nonlinear model** — sinusoidal contact kinematics, sin θ gravity,
φ-dependent input map, torque limits as hard constraints:

```
minimize    Σₖ  xₖᵀQxₖ + uₖᵀRuₖ + Δuₖᵀ S Δuₖ
subject to  xₖ₊₁ = f(xₖ, uₖ)          ← nonlinear dynamics, NOT re-linearized once
            |τ_drive|   ≤ 1.0 Nm
            |τ_triplet| ≤ 5.0 Nm
            |θ|         ≤ ~17°         ← fall envelope
            φ ∈ [φ_min, φ_max]
```

**How this differs from the existing `control_mpc_hybrid.py`**: the hybrid MPC
linearizes around the *current* state once per solve, then propagates that
single LTI model across the whole horizon. That is accurate only while the
plant barely changes over the horizon. True NMPC keeps `f` nonlinear at every
horizon step, so it can plan trajectories where φ sweeps tens of degrees
*mid-horizon* — mode transitions, stair steps, flips — and it discovers
non-obvious solutions (e.g. the S-curve hub-rotation profile: start slow,
accelerate through the unstable middle, decelerate before landing) as a natural
consequence of cost minimization rather than manual trajectory design.

### Two modeling routes

**(a) Symbolic model — CasADi + acados (SQP-RTI).**
Derive the Lagrangian EoM with the φ-dependent contact kinematics
(h(φ), x_c(φ) from the preamble, rolling constraint, free-hub generalized-force
vectors `τ_drive → [+1/r, +1, 0]`, `τ_triplet → [0, −1, +1]`). Horizon
N = 20–50 at 10–20 ms (0.2–1.0 s lookahead); the Real-Time Iteration scheme
solves one QP per tick from a warm start. Expected solve time 1–5 ms on a
Cortex-A class board (RPi 4 / Jetson) — feasible at 100 Hz. The smooth symbolic
model must approximate the 4WD contact-pair transition (e.g. a smoothed
support-point blend); it cannot represent the discrete switch exactly.

**(b) Simulation-native — iLQR/DDP or MPPI directly on MuJoCo.**
Use `mujoco.mjd_transitionFD` along the predicted trajectory (iLQR) or forward
rollouts only (MPPI) with the simulator itself as `f`. Zero model derivation,
and contact switching, friction, and motor lag are captured *exactly* as
simulated. Cost: one or two orders of magnitude more compute — realistic in
simulation and on a Jetson-class board, not on an MCU. This route doubles as
the ground-truth baseline for validating route (a)'s symbolic model.

### Pros / Cons

**Pros**
- The only candidate that is genuinely optimal over the true nonlinear
  dynamics — no frozen-φ or fixed-basis approximation.
- Constraints are first-class: with only 1.0 Nm of drive torque, knowing about
  saturation *inside* the optimizer (rather than clipping after) is the
  difference between planning a recoverable maneuver and windup.
- One controller for everything: balance, transitions, stair climbing, flips —
  no mode switching, no separate flip sub-controller.
- Extends naturally to the obstacle-as-predicted-disturbance idea
  (`BALANCING_IDEAS.md`, Idea 4).

**Cons**
- Weeks of effort; the largest and riskiest of the three.
- Performance is bounded by model fidelity (route a) or compute budget
  (route b); model–plant mismatch shows up as steady-state error or limit
  cycles.
- Needs Cortex-A hardware; not deployable on the ESP32 except in severely
  truncated form (short horizon, low rate — essentially degrading back to the
  existing hybrid MPC).
- Nonconvex: local minima around contact transitions demand good warm starts
  (the RTI scheme mitigates but does not eliminate this).

---

## Comparison

| Criterion | 1 — Gain-sched LQR | 2 — Koopman LQR | 3 — Nonlinear MPC |
|---|---|---|---|
| Handles φ-nonlinearity by | freezing (25 local models) | embedding (1 lifted linear model) | predicting (full model in horizon) |
| Model source | MuJoCo FD linearization | fit from sim data (EDMD) | symbolic EoM or MuJoCo itself |
| Hand-derived equations needed | none | none (basis choice only) | route (a) yes, route (b) none |
| Runtime cost | table + 2×6 matmul | trig + 2×12 matmul | QP/rollouts, 1–5 ms+ per tick |
| ESP32 feasible | yes | yes | no (Cortex-A / Jetson) |
| Torque limits | clipped after the fact | clipped after the fact | hard constraints in optimizer |
| Valid during fast flips (φ̇ large) | no | partially (within data envelope) | yes |
| 4WD↔2WD contact switch | per-point gains span it | smoothed or dual-model | route (b) exact, route (a) smoothed |
| Stair climbing / planned maneuvers | no (reactive only) | no (reactive only) | yes (plans through them) |
| Effort | days | 1–2 weeks | several weeks |
| Failure modes | gain-schedule instability if φ̇ fast | silent model bias outside data | local minima, model mismatch |

---

## Recommended Progression

```
Step 1   Gain-scheduled LQR (Algorithm 1)
         → replaces the single-point LQR, valid across the whole φ range,
           and builds the trim + FD-linearization tooling
Step 2   Nonlinear MPC (Algorithm 3), sim-first via route (b)
         → reuses Step 1's tooling; unlocks planned transitions, flips, stairs
(opt.)   Koopman LQR (Algorithm 2) as a parallel experiment
         → candidate embedded fallback: near-NMPC smoothness at LQR cost,
           worth evaluating once Step 1 provides a baseline to compare against
```

This matches the phased path already sketched in `BALANCING_IDEAS.md` (FSM +
multi-K LQR first, predictive MPC later): Algorithm 1 is the rigorous version of
"multi-K", and Algorithm 3 subsumes the flip/stair planning that the FSM ideas
approximate by hand.
