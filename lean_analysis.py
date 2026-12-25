"""
Lean Analysis Script

Slowly transitions lean in 1 deg/s increments via MCP bridge and checks:
1. Did the triplet hub reach the desired setpoint? (PD tuning)
2. Is the body pitch reference computed correctly from the triplet geometry?
   (uses compute_pitch_from_triplet inverse function)
3. Does the wheel contact point stay stationary during the lean?

Usage:
    python lean_analysis.py [--max-lean 15] [--step-size 1.0] [--mode 4wd]
"""

import argparse
import json
import math
import socket
import time


def call_bridge(method, params=None, port=9871, timeout=5.0):
    """Send a JSON-RPC request to the sim bridge and return the result."""
    req = {"method": method, "params": params or {}}
    raw = json.dumps(req).encode()
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
        sock.sendall(raw + b"\n")
        resp = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            resp += chunk
            if b"\n" in resp:
                break
    return json.loads(resp.decode().strip())


def get_state():
    r = call_bridge("get_state")
    return r["result"]


def get_config():
    r = call_bridge("get_config")
    return r["result"]


def set_lean(lean_rad):
    call_bridge("set_lean", {"lean_rad": lean_rad})


def reset():
    call_bridge("reset")


def main():
    parser = argparse.ArgumentParser(description="Lean transition analysis")
    parser.add_argument("--max-lean", type=float, default=30.0,
                        help="Max lean angle in degrees (default 30)")
    parser.add_argument("--step-hold", type=float, default=2.0,
                        help="Seconds to hold at each step (default 2.0)")
    parser.add_argument("--step-size", type=float, default=1.0,
                        help="Lean increment in degrees (default 1.0)")
    args = parser.parse_args()

    # Import geometry functions
    import sys
    sys.path.insert(0, ".")
    from controllers.triplet_controller import (
        compute_triplet_from_pitch,
        compute_pitch_from_triplet,
    )

    # Get config for geometry parameters
    cfg = get_config()
    h_cog_2wd = cfg["triplet"]["cog_dist_2wd"]      # 0.19 m
    foot_len = cfg["triplet"]["foot_length_2wd"]      # 0.12 m
    triplet_2wd_angle = cfg["robot"]["triplet_2wd_angle"]  # pi/3
    lean_scale_4wd = cfg["triplet"]["lean_scale_4wd"]

    print(f"Geometry: h_cog_2wd={h_cog_2wd}, foot_len={foot_len}, "
          f"triplet_2wd_angle={math.degrees(triplet_2wd_angle):.1f} deg")
    print(f"4WD lean_scale: {lean_scale_4wd:.4f}")
    print()

    # Reset and wait for settle
    reset()
    time.sleep(1.0)

    # Determine current mode from state
    s0 = get_state()
    is_2wd = s0["drive_mode"] == 1.0
    mode_str = "2WD" if is_2wd else "4WD"
    base_angle = s0["triplet_angle_L"]

    base_angle_0 = base_angle  # save for geometry computations
    initial_pos = s0["position"]
    initial_pitch = s0["pitch"]

    print(f"Mode: {mode_str}")
    print(f"Initial triplet angle L: {math.degrees(base_angle):.2f} deg")
    print(f"Initial position: {initial_pos:.4f} m")
    print(f"Initial pitch: {math.degrees(initial_pitch):.2f} deg")
    print()

    # Header
    print(f"{'lean_cmd':>10} {'trip_L':>10} {'trip_R':>10} "
          f"{'trip_target':>12} {'trip_err_L':>10} "
          f"{'body_pitch':>12} {'pitch_ref':>10} {'pitch_err':>10} "
          f"{'position':>10} {'pos_drift':>10}")
    print("-" * 120)

    steps = int(args.max_lean / args.step_size)
    for i in range(steps + 1):
        lean_deg = i * args.step_size
        lean_rad = math.radians(lean_deg)

        # Command lean
        set_lean(lean_rad)
        time.sleep(args.step_hold)

        # Read settled state
        s = get_state()
        trip_L = s["triplet_angle_L"]
        trip_R = s["triplet_angle_R"]
        body_pitch = s["pitch"]
        position = s["position"]

        # Compute expected triplet target for this lean (sine-theorem geometry)
        h_cog_4wd = cfg["plant"]["cog_height"]           # 0.247 m
        triplet_r = cfg["robot"]["triplet_radius"]        # 0.12 m
        if is_2wd:
            trip_target = compute_triplet_from_pitch(
                lean_rad, h=h_cog_2wd, l=triplet_r,
                base_angle=-triplet_2wd_angle)
        else:
            trip_target = compute_triplet_from_pitch(
                lean_rad, h=h_cog_4wd, l=triplet_r,
                base_angle=base_angle_0)

        trip_err_L = trip_L - trip_target

        # Compute what body pitch the current triplet position implies
        h_cog_4wd = cfg["plant"]["cog_height"]
        triplet_r = cfg["robot"]["triplet_radius"]
        if is_2wd:
            pitch_ref = compute_pitch_from_triplet(
                trip_L, h=h_cog_2wd, l=triplet_r,
                base_angle=-triplet_2wd_angle)
        else:
            pitch_ref = compute_pitch_from_triplet(
                trip_L, h=h_cog_4wd, l=triplet_r,
                base_angle=base_angle_0)

        pitch_err = body_pitch - pitch_ref
        pos_drift = position - initial_pos

        print(f"{lean_deg:10.1f} {math.degrees(trip_L):10.2f} {math.degrees(trip_R):10.2f} "
              f"{math.degrees(trip_target):12.2f} {math.degrees(trip_err_L):10.3f} "
              f"{math.degrees(body_pitch):12.3f} {math.degrees(pitch_ref):10.3f} "
              f"{math.degrees(pitch_err):10.3f} "
              f"{position:10.4f} {pos_drift:10.4f}")

    # Summary
    print()
    print("=" * 120)
    print("Summary:")
    s_final = get_state()
    total_drift = s_final["position"] - initial_pos
    print(f"  Total position drift over {args.max_lean} deg lean: {total_drift:.4f} m "
          f"({total_drift*100:.1f} cm)")
    print(f"  Final body pitch: {math.degrees(s_final['pitch']):.2f} deg "
          f"(commanded: {args.max_lean:.1f} deg)")
    print(f"  Final triplet L: {math.degrees(s_final['triplet_angle_L']):.2f} deg")

    # Return to zero
    print()
    print("Returning to zero lean...")
    set_lean(0.0)
    time.sleep(3.0)
    s_back = get_state()
    return_drift = s_back["position"] - initial_pos
    print(f"  Position after return: {s_back['position']:.4f} m "
          f"(drift from start: {return_drift:.4f} m = {return_drift*100:.1f} cm)")


if __name__ == "__main__":
    main()
