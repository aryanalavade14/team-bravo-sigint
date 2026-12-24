class AlertManager:
    """
    Generates alerts based on threat score and zone status.
    """

    def __init__(self):
        self.next_alert_number = 1

    def generate_alert(self, track_id, threat_score, zone_status):

        if not 0 <= threat_score <= 100:
            raise ValueError("Threat score must be between 0 and 100.")

        severity = None
        message = None

        if zone_status == "RESTRICTED_BREACH":
            severity = "CRITICAL"
            message = "Drone entered restricted zone"

        elif zone_status == "WARNING_PERIMETER":
            severity = "WARNING"
            message = "Drone approaching restricted zone"

        elif threat_score >= 75:
            severity = "HIGH"
            message = "High threat level detected"

        elif threat_score >= 40:
            severity = "MEDIUM"
            message = "Moderate threat level detected"

        elif threat_score >= 20:
            severity = "LOW"
            message = "Low threat level detected"

        else:
            return None

        alert_id = f"ALT-{self.next_alert_number:03d}"
        self.next_alert_number += 1

        return {
            "alert_id": alert_id,
            "track_id": track_id,
            "severity": severity,
            "message": message
        }