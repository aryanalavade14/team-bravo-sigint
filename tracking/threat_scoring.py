import numpy as np


class ThreatScoring:

    def __init__(
        self,
        max_speed_mps=50.0,
        warning_distance_m=100.0,
        weights=None
    ):
        # Configurable parameters; provisional until team approval
        self.max_speed_mps = max_speed_mps
        self.warning_distance_m = warning_distance_m

        self.weights = weights or {
            "speed": 0.25,
            "heading": 0.25,
            "zone": 0.35,
            "ood": 0.15
        }

    def calculate_threat_score(
        self,
        position,
        velocity,
        protected_asset,
        is_ood_unknown,
        restricted_zone
    ):

        position = np.array(position, dtype=float)
        velocity = np.array(velocity, dtype=float)
        protected_asset = np.array(protected_asset, dtype=float)

        # 1. Calculate speed
        speed = np.linalg.norm(velocity)

        speed_score = min(
            speed / self.max_speed_mps, 1.0
        ) * 100

        # 2. Calculate heading towards protected asset
        direction_to_asset = protected_asset - position

        denominator = (
            np.linalg.norm(direction_to_asset)
            * np.linalg.norm(velocity)
        )

        if denominator > 0:
            cosine = np.dot(
                direction_to_asset, velocity
            ) / denominator

            heading_score = max(0.0, cosine) * 100
        else:
            heading_score = 0.0

        # 3. Check restricted zone
        x, y = position

        inside_zone = (
            restricted_zone["min_x"] <= x <= restricted_zone["max_x"]
            and restricted_zone["min_y"] <= y <= restricted_zone["max_y"]
        )

        zone_score = 100 if inside_zone else 0

        # 4. OOD score
        ood_score = 100 if is_ood_unknown else 0

        # 5. Calculate final score
        threat_score = (
            speed_score * self.weights["speed"]
            + heading_score * self.weights["heading"]
            + zone_score * self.weights["zone"]
            + ood_score * self.weights["ood"]
        )

        # 6. Determine zone status
        distance_to_asset = np.linalg.norm(
            protected_asset - position
        )

        if inside_zone:
            zone_status = "RESTRICTED_BREACH"
        elif distance_to_asset <= self.warning_distance_m:
            zone_status = "WARNING_PERIMETER"
        else:
            zone_status = "SAFE"

        return {
            "threat_score": round(float(threat_score), 2),
            "zone_status": zone_status
        }