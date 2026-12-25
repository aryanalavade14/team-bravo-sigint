"""Fake simulator input for testing the tracker (main.py) without the real simulator.

It produces frames in the agreed tracker input format:
{
  "timestamp_utc", "scenario_id", "frame_id",
  "drones": [{"drone_id", "position_xy_m", "is_ood_unknown"}],
  "protected_asset_xy_m", "restricted_zone", "warning_radius_m"
}

Run it to see frames:      python simulator/fake_input.py
Use it in your own code:   from fake_input import generate_frame
"""
import json
import math
import random
import sys
from datetime import datetime, timedelta, timezone

SCENARIO_ID = "SCENARIO_001"
ASSET = [500, 500]
ZONE = {"min_x": 200, "max_x": 400, "min_y": 200, "max_y": 400}
WARNING_RADIUS = 100   # matches the 100 m fixed in Arya's threat_scoring.py
TICK_SECONDS = 0.5          # 2 frames per second
NOISE_M = 5.0               # position noise (standard deviation, metres)
START = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)


def true_positions(frame_id):
    """Where each drone really is at this frame (before noise)."""
    a = frame_id / 20
    return {
        # circles inside the restricted zone
        "TRK-001": ([300 + 90 * math.cos(a), 300 + 90 * math.sin(a)], False),
        # flies across the map, outside the zone
        "TRK-002": ([80 + (frame_id * 4) % 800, 650 - (frame_id * 1) % 300], False),
        # unknown drone flying toward the asset
        "TRK-003": ([900 - (frame_id * 3) % 500, 900 - (frame_id * 3) % 500], True),
    }


def generate_frame(frame_id):
    timestamp = START + timedelta(seconds=frame_id * TICK_SECONDS)
    drones = []
    for track_id, (pos, unknown) in true_positions(frame_id).items():
        drones.append({
            "drone_id": track_id,
            "position_xy_m": [round(pos[0] + random.gauss(0, NOISE_M), 2),
                              round(pos[1] + random.gauss(0, NOISE_M), 2)],
            "is_ood_unknown": unknown,
        })
    return {
        "timestamp_utc": timestamp.isoformat().replace("+00:00", "Z"),
        "scenario_id": SCENARIO_ID,
        "frame_id": frame_id,
        "drones": drones,
        "protected_asset_xy_m": ASSET,
        "restricted_zone": ZONE,
        "warning_radius_m": WARNING_RADIUS,
    }


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    for i in range(1, count + 1):
        print(json.dumps(generate_frame(i), indent=2))
