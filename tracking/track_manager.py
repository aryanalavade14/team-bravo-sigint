from tracking.kalman_filter import KalmanFilter2D
from tracking.association import HungarianAssociation


class TrackManager:

    def __init__(self, max_distance=100.0):

        self.tracks = {}
        self.next_track_number = 1
        self.drone_id_map = {}

        self.association = HungarianAssociation()
        self.max_distance = max_distance

    def create_track(self, drone, drone_id=None):

        track_id = f"TRK-{self.next_track_number:03d}"
        self.next_track_number += 1

        position = drone["position_xy_m"]
        kalman_filter = KalmanFilter2D(position)

        self.tracks[track_id] = {
            "drone_id": drone_id,
            "kalman_filter": kalman_filter,
            "is_ood_unknown": drone.get(
                "is_ood_unknown", False
            )
        }

        if drone_id is not None:
            self.drone_id_map[drone_id] = track_id

        return track_id

    def calculate_direction(self, velocity):

        vx, vy = velocity

        threshold = 0.1

        if abs(vx) < threshold and abs(vy) < threshold:
            return "STATIONARY"

        if vx > threshold and vy > threshold:
            return "NORTH_EAST"

        elif vx > threshold and vy < -threshold:
            return "SOUTH_EAST"

        elif vx < -threshold and vy > threshold:
            return "NORTH_WEST"

        elif vx < -threshold and vy < -threshold:
            return "SOUTH_WEST"

        elif vx > threshold:
            return "EAST"

        elif vx < -threshold:
            return "WEST"

        elif vy > threshold:
            return "NORTH"

        elif vy < -threshold:
            return "SOUTH"

        return "STATIONARY"

    def update_tracks(self, drones, dt=None):

        results = []
        matched_track_ids = set()
        unmatched_detections = []

        # STEP 1: Match detections using drone IDs

        for index, drone in enumerate(drones):

            drone_id = drone.get("drone_id")

            if drone_id is not None and drone_id in self.drone_id_map:

                track_id = self.drone_id_map[drone_id]
                track = self.tracks[track_id]

                kalman_filter = track["kalman_filter"]
                kalman_filter.predict(dt)

                state = kalman_filter.update(
                    drone["position_xy_m"]
                )

                track["is_ood_unknown"] = drone.get(
                    "is_ood_unknown", False
                )

                matched_track_ids.add(track_id)

                results.append(
                    self.format_result(track_id, drone, state)
                )

            else:
                unmatched_detections.append(
                    (index, drone)
                )

        # STEP 2: Prepare unmatched existing tracks

        available_tracks = [
            (track_id, track)
            for track_id, track in self.tracks.items()
            if track_id not in matched_track_ids
        ]

        # STEP 3: Apply Hungarian Algorithm

        if available_tracks and unmatched_detections:

            track_inputs = []

            for track_id, track in available_tracks:

                position = track["kalman_filter"].get_state()[
                    "position_xy_m"
                ]

                track_inputs.append({
                    "position_xy_m": position
                })

            detection_inputs = [
                drone for _, drone in unmatched_detections
            ]

            matches, _, unmatched = self.association.associate(
                track_inputs,
                detection_inputs,
                self.max_distance
            )

            # Update matched tracks

            for track_index, detection_index in matches:

                track_id, track = available_tracks[track_index]

                _, drone = unmatched_detections[detection_index]

                kalman_filter = track["kalman_filter"]
                kalman_filter.predict(dt)

                state = kalman_filter.update(
                    drone["position_xy_m"]
                )

                drone_id = drone.get("drone_id")

                track["is_ood_unknown"] = drone.get(
                    "is_ood_unknown", False
                )

                if drone_id is not None:
                    track["drone_id"] = drone_id
                    self.drone_id_map[drone_id] = track_id

                matched_track_ids.add(track_id)

                results.append(
                    self.format_result(track_id, drone, state)
                )

            # Create tracks for unmatched detections

            for detection_index in unmatched:

                _, drone = unmatched_detections[detection_index]
                drone_id = drone.get("drone_id")

                track_id = self.create_track(drone, drone_id)

                state = self.tracks[track_id][
                    "kalman_filter"
                ].get_state()

                matched_track_ids.add(track_id)

                results.append(
                    self.format_result(track_id, drone, state)
                )

        else:

            # Create new tracks when association is not required

            for _, drone in unmatched_detections:

                drone_id = drone.get("drone_id")
                track_id = self.create_track(drone, drone_id)

                state = self.tracks[track_id][
                    "kalman_filter"
                ].get_state()

                results.append(
                    self.format_result(track_id, drone, state)
                )

        return results

    def format_result(self, track_id, drone, state):

        position = drone["position_xy_m"]
        velocity = state["velocity_xy_mps"]

        direction = self.calculate_direction(velocity)

        return {
            "track_id": track_id,
            "drone_id": drone.get("drone_id"),
            "raw_pos_xy_m": [
                float(position[0]),
                float(position[1])
            ],
            "kalman_pos_xy_m": state["position_xy_m"],
            "velocity_xy_mps": velocity,
            "direction": direction
        }