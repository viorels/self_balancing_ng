"""
Canonical data structures shared across all subsystems.

These dataclasses define the contracts between components:
  - RobotState:    sensor-derived state (written by robot, read by controllers)
  - ControlOutput: actuator commands  (written by controllers, read by robot)
  - ControlGoals:  operator intent    (written by input layer, read by controllers)
  - Telemetry:     flat dict for UDP streaming (aggregated by sim loop)

DriveMode is also defined here to avoid circular imports between
tribot_sim.py and the extracted controller/model modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


# ---------------------------------------------------------------------------
# Drive mode (shared by TripletController, TribotBalanceBot, sim loop)
# ---------------------------------------------------------------------------

class DriveMode(Enum):
    """4WD = two wheels/side on ground; 2WD = one wheel/side (active balance)."""
    FOUR_WD = '4wd'
    TWO_WD = '2wd'


# ---------------------------------------------------------------------------
# Robot state — single source of truth for measured / estimated quantities
# ---------------------------------------------------------------------------

@dataclass
class RobotState:
    """
    Written by the sensor pipeline (TribotRobot.read_sensors);
    read by controllers.  All angles in radians, distances in metres.
    """
    # Time
    sim_time: float = 0.0
    dt: float = 0.002

    # Body state (IMU-fused)
    pitch: float = 0.0
    pitch_rate: float = 0.0
    yaw_rate: float = 0.0

    # Ground-truth (for telemetry — controllers must NOT use)
    true_pitch: float = 0.0
    true_pitch_rate: float = 0.0

    # Odometry (integrated forward velocity)
    position: float = 0.0
    forward_velocity: float = 0.0

    # Triplet joint encoders
    triplet_angle_L: float = 0.0
    triplet_angle_R: float = 0.0
    triplet_rate_L: float = 0.0
    triplet_rate_R: float = 0.0

    # Wheel encoders (one representative per side, belt-coupled)
    wheel_velocity_L: float = 0.0
    wheel_velocity_R: float = 0.0

    # Current drive mode
    drive_mode: DriveMode = DriveMode.FOUR_WD
    triplet_base_angle: float = 0.0

    # Terrain probe (forward-looking ToF model): nearest change of ground
    # height ahead of the hub axis.  distance is measured from the hub
    # along the driving direction; height is relative to the ground under
    # the hub (positive = step up, negative = drop).  inf / 0 when flat.
    terrain_step_distance: float = float('inf')
    terrain_step_height: float = 0.0
    ground_clearance: float = 0.0     # hub axis height above local ground
    # Raw probe samples: ground height at `terrain_offsets` metres ahead of
    # the hub, relative to the ground under the hub (None before the
    # first reading).
    terrain_offsets: object = None
    terrain_heights: object = None


# ---------------------------------------------------------------------------
# Control output — actuator commands returned by any balance controller
# ---------------------------------------------------------------------------

@dataclass
class ControlOutput:
    """
    Produced by controllers; consumed by TribotRobot.apply_control().
    """
    # Drive motor torques (Nm, one per side)
    torque_L: float = 0.0
    torque_R: float = 0.0

    # Triplet hub torques (Nm, one per side)
    triplet_torque_L: float = 0.0
    triplet_torque_R: float = 0.0

    # The pitch angle demanded by the outer position controller (rad).
    # Positive = lean forward to accelerate.
    position_pitch_demand: float = 0.0

    # Final pitch reference sent to the inner balance loop (rad).
    # = position_pitch_demand + ControlGoals.pitch_bias + any other offsets.
    pitch_setpoint: float = 0.0


# ---------------------------------------------------------------------------
# Control goals — high-level operator commands
# ---------------------------------------------------------------------------

@dataclass
class ControlGoals:
    """
    Written by the input layer (gamepad / autonomy);
    read by controllers.
    """
    velocity_command: float = 0.0     # m/s, primary drive input
    yaw_rate: float = 0.0

    # Operator-commanded pitch bias (rad): tilts the robot intentionally,
    # added on top of position_pitch_demand inside the controller.
    # Positive = lean forward.
    pitch_bias: float = 0.0

    request_drive_mode: DriveMode | None = None   # None = no change


# ---------------------------------------------------------------------------
# Telemetry aggregator
# ---------------------------------------------------------------------------

@dataclass
class Telemetry:
    """Flat dict aggregated per tick and streamed via UDP."""
    data: dict = field(default_factory=dict)

    def merge(self, prefix: str, d: dict):
        """Merge a subsystem dict with a namespace prefix."""
        for k, v in d.items():
            self.data[f"{prefix}/{k}"] = v
