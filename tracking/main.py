from datetime import datetime

from tracking.track_manager import TrackManager
from tracking.threat_scoring import ThreatScoring
from tracking.alert_manager import AlertManager


# Initialize modules
track_manager = TrackManager()
threat_scoring = ThreatScoring()
alert_manager = AlertManager()

# Store previous frame timestamp
previous_timestamp = None


# Step 1: Validate Input JSON
def validate_input(input_data):

    required_fields = [
        "timestamp_utc",
        "scenario_id",
        "frame_id",
        "drones",
        "protected_asset_xy_m",
        "restricted_zone"
    ]

    for field in required_fields:
        if field not in input_data:
            raise ValueError(f"Missing required field: {field}")

    if not isinstance(input_data["drones"], list):
        raise ValueError("'drones' must be a list")

    for drone in input_data["drones"]:

        if "drone_id" not in drone:
            raise ValueError("Missing drone_id")

        if "position_xy_m" not in drone:
            raise ValueError("Missing position_xy_m")

        if "is_ood_unknown" not in drone:
            raise ValueError("Missing is_ood_unknown")

    return True


# Step 2: Calculate Time Difference
def calculate_dt(previous_timestamp, current_timestamp):

    if previous_timestamp is None:
        return None

    previous_time = datetime.fromisoformat(
        previous_timestamp.replace("Z", "+00:00")
    )

    current_time = datetime.fromisoformat(
        current_timestamp.replace("Z", "+00:00")
    )

    dt = (current_time - previous_time).total_seconds()

    if dt <= 0:
        raise ValueError("Timestamp must be increasing.")

    return dt


# Step 3: Process Each Frame
def process_frame(input_data, dt=None):

    global previous_timestamp

    # Validate input
    validate_input(input_data)

    # Calculate time difference
    if dt is None:
        dt = calculate_dt(
            previous_timestamp,
            input_data["timestamp_utc"]
        )

    previous_timestamp = input_data["timestamp_utc"]

    # Update drone tracks
    tracks = track_manager.update_tracks(
        input_data["drones"],
        dt=dt
    )

    alerts = []

    # Calculate threat score for each track
    for track in tracks:

        drone_id = track["drone_id"]

        # Find corresponding drone data
        drone_data = next(
            (
                drone for drone in input_data["drones"]
                if drone["drone_id"] == drone_id
            ),
            None
        )

        if drone_data is None:
            continue

        result = threat_scoring.calculate_threat_score(
            position=track["kalman_pos_xy_m"],
            velocity=track["velocity_xy_mps"],
            protected_asset=input_data["protected_asset_xy_m"],
            is_ood_unknown=drone_data["is_ood_unknown"],
            restricted_zone=input_data["restricted_zone"]
        )

        track["threat_score"] = result["threat_score"]
        track["zone_status"] = result["zone_status"]

        # Generate alerts
        alert = alert_manager.generate_alert(
            track["track_id"],
            track["threat_score"],
            track["zone_status"]
        )

        if alert is not None:
            alerts.append(alert)

    # Final output JSON
    output = {
        "timestamp_utc": input_data["timestamp_utc"],
        "scenario_id": input_data["scenario_id"],
        "frame_id": input_data["frame_id"],
        "tracks": tracks,
        "alerts": alerts
    }

    return output


# Step 4: Basic Integration Test
if __name__ == "__main__":

    test_input = {
        "timestamp_utc": "2026-12-22T10:00:00Z",
        "scenario_id": "SCENARIO_001",
        "frame_id": 1,

        "drones": [
            {
                "drone_id": "DRONE_001",
                "position_xy_m": [100, 200],
                "is_ood_unknown": False
            }
        ],

        "protected_asset_xy_m": [500, 500],

        "restricted_zone": {
            "min_x": 200,
            "max_x": 400,
            "min_y": 200,
            "max_y": 400
        }
    }

    output = process_frame(test_input)

    import json

    print("\nFINAL OUTPUT JSON:")
    print(json.dumps(output, indent=4))