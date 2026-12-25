# Balancing, Lean Control & Triplet Flip Ideas

## Context

LQR handles basic balancing well — it's a linear problem near equilibrium. Custom lean angles and custom triplet positions can be achieved by shifting the LQR equilibrium point with simple math. The harder problem is **when and how to trigger the triplet flip** when encountering obstacles.

---

## Idea 1: Hierarchical FSM + Multi-K LQR

Pre-compute multiple LQR gain matrices offline, one per operating mode. A lightweight Finite State Machine selects the active gain matrix at runtime.

```
Supervisor FSM:  BALANCE → PRE_FLIP → FLIPPING → SETTLE
                     │
              ┌──────▼───────┐
              │  LQR variant │
              │  balance_K   │  (standard upright equilibrium)
              │  lean_K      │  (shifted θ* for approach angle)
              │  flip_K      │  (high Q on pitch, triplet decoupled)
              └──────────────┘
```

**How lean/triplet offsets work**: modify the equilibrium reference `x*` fed into `u = -K(x - x*)`. No re-solving the Riccati equation at runtime.

**Flip trigger**: ZMP margin or DCM threshold (already present in the hybrid MPC architecture).

**Complexity**: Low  
**ESP32 feasible**: Yes — just matrix multiplies, switch on flag  
**Robustness**: High (deterministic, no inference)

---

## Idea 2: Tiny Flip-Reflex Neural Network (Parallel with LQR)

A small MLP runs alongside LQR. It outputs a flip probability; when it exceeds a threshold, triplet torque is handed off to a dedicated flip sub-controller for the duration of the maneuver.

```
Input (8 features):              Output:
  pitch                    →     flip_probability ∈ [0, 1]
  pitch_rate
  triplet_angle_L / R
  triplet_rate_L / R
  forward_velocity
  obstacle_distance (ToF)
```

Architecture: `8 → 16 → 8 → 1` with sigmoid output. ~200 parameters, runs in ~1 µs on ESP32-S3 with INT8 quantization.

```python
# Parallel execution sketch
lqr_torques = lqr.update(state)
flip_prob = flip_net.forward(state_features)

if flip_prob > 0.85:
    triplet_torque = flip_controller.get_torque(state)
else:
    triplet_torque = 0.0
```

**Training**: imitation learning from optimal sim rollouts, or RL with sparse survival reward. Label each timestep: "did flipping here lead to survival?"

**Complexity**: Medium  
**ESP32 feasible**: Yes (TFLite INT8, ~8 KB)  
**Robustness**: Medium — generalises to unseen obstacles but needs sim-to-real validation

---

## Idea 3: Koopman Operator — Lifted Linear LQR

Embed the nonlinear flip dynamics into a higher-dimensional **linear** system using a Koopman lifting function. A single LQR on the lifted state handles both balancing and flip coordination with no FSM needed — the flip emerges from the linear policy.

```python
def lift_state(x):
    θ, θ_dot, φ, φ_dot, pos, vel = x
    return [θ, θ_dot, φ, φ_dot, pos, vel,
            math.sin(φ), math.cos(φ),     # key nonlinear terms
            θ * math.cos(φ),              # cross-coupling term
            θ_dot * φ_dot]               # velocity product
```

Fit the Koopman A, B matrices offline from simulation data using **EDMD** (Extended Dynamic Mode Decomposition), then solve one Riccati equation on the 10-D lifted system.

**Complexity**: Medium  
**ESP32 feasible**: Yes — still just a K-matrix multiply  
**Robustness**: Medium — lifting quality depends on chosen basis functions

---

## Idea 4: Obstacle as Predictive MPC Disturbance

When a ToF sensor detects an obstacle at distance `d`, inject a predicted impact force into the MPC model at the appropriate future timestep. The MPC plans a flip *before* impact as part of cost minimisation — predictive rather than reactive.

```
Normal MPC:    min Σ  x'Qx + u'Ru
Obstacle MPC:  min Σ  x'Qx + u'Ru + λ · collision_cost(x_k, obstacle)
```

Impact timestep `k_impact = d / v_forward / dt`. The planner naturally adjusts lean angle and starts triplet rotation ahead of contact.

**Complexity**: Medium  
**ESP32 feasible**: Tight (short horizon MPC only, ~10 steps)  
**Robustness**: High — inherently handles timing uncertainty via receding horizon

---

## Idea 5: Curriculum RL — End-to-End Policy

Train a single neural policy that outputs all four torques directly: `[torque_L, torque_R, triplet_L, triplet_R]`. Balancing, steering, and flipping all emerge from a single network.

```python
reward = (
    - 5.0  * pitch**2           # stay upright
    - 0.1  * sum(torque**2)     # efficiency
    + 1.0  * forward_progress   # locomotion
    - 100. * fallen             # terminal
    + 10.  * stair_cleared      # sparse bonus
)
```

Curriculum phases: flat ground → small steps (2 cm) → stairs → domain randomisation.

Export to **TFLite INT8** for ESP32 deployment.

**Complexity**: High  
**ESP32 feasible**: Tight (32×32 policy, ~8 KB INT8)  
**Robustness**: Very high — best generalisation if trained well

---

## Idea 6: Contact-Implicit Trajectory Library (Lookup Table)

Pre-compute a library of optimal flip trajectories offline using contact-implicit trajectory optimisation, parameterised by `(θ₀, v₀, h_obstacle)`. Store as a compressed lookup table. At runtime: nearest-neighbour lookup + linear interpolation gives feed-forward triplet trajectory; LQR provides tracking correction.

```python
flip_lib = FlipLibrary.load('flip_trajectories.npz')

# At obstacle detection:
ff_traj = flip_lib.lookup(θ_current, v_current, obstacle_height)

# Each control step during flip:
torque = lqr.update(state - ff_traj[t]) + ff_traj.feedforward[t]
```

**Complexity**: High (offline), Low (online)  
**ESP32 feasible**: Yes — pure lookup + interpolation at runtime  
**Robustness**: High for seen obstacle profiles; degrades gracefully for unseen ones

---

## Comparison Table

| Idea | Complexity | ESP32 | Small Obstacle | Consecutive Stairs |
|------|-----------|-------|---------------|-------------------|
| FSM + multi-K LQR | Low | ✅ | ⭐⭐⭐⭐ | ⭐⭐ |
| Tiny flip-reflex NN | Medium | ✅ | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| Koopman lifted LQR | Medium | ✅ | ⭐⭐⭐ | ⭐⭐ |
| Predictive MPC disturbance | Medium | ⚠️ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| Curriculum RL | High | ⚠️ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| Trajectory library | High (offline) | ✅ | ⭐⭐⭐⭐ | ⭐⭐⭐ |

---

## Best Approaches by Scenario

### Small / Single Obstacles (kerb, door threshold, small rock)

**Winner: FSM + multi-K LQR + Tiny flip-reflex NN**

For a single small obstacle, the challenge is purely *timing* — detecting the right moment to flip. A tiny NN trained on sim rollouts learns this trigger reliably and runs in microseconds alongside LQR. The FSM handles graceful FLIPPING → SETTLE transitions. This combination is:
- Deterministic during the flip (FSM drives it)
- Adaptive in detection (NN handles varying approach speeds and angles)
- Zero risk of accumulated phase error (obstacle cleared in one shot)

The Koopman and trajectory-library approaches are also strong here but add offline complexity for marginal gain.

### Multiple Consecutive Stairs

**Winner: Predictive MPC disturbance OR Curriculum RL**

Consecutive stairs are fundamentally different: they require **re-planning between flips** while maintaining balance, and the robot must not oscillate or lose phase between triplet cycles. The key challenges:

1. **Re-arming the triplet** quickly after each flip while still climbing
2. **Anticipating the next stair** before the current one is fully cleared
3. **Accumulated pitch bias** from repeated impacts — LQR's fixed equilibrium may drift

The Predictive MPC approach handles this by replanning every step with the next obstacle already in the cost function. The receding-horizon structure naturally re-arms and times successive flips.

Curriculum RL is the strongest long-term solution because it learns the full temporal pattern across N stairs without explicit stair detection — it discovers that "after a flip, immediately re-arm if terrain is still rising." The main barrier is sim-to-real transfer.

**Practical recommendation for stairs**: Use **Predictive MPC** with a short horizon (10–15 steps) fed by a simple stair-detection filter on ToF data. Layer the tiny NN as a fallback reflex for unplanned impacts between steps.

### Recommended Development Path

```
Phase 1  FSM + multi-K LQR             → reliable single-obstacle flipping
Phase 2  + Tiny flip-reflex NN         → replace hand-tuned thresholds
Phase 3  + Predictive MPC disturbance  → consecutive stairs, planned flips
Phase 4  (optional) Curriculum RL      → full generalisation, single policy
```
