"""Combines Arya's tracker output and Gandharva's acoustic and OOD outputs
into the one frame the dashboard needs (sent over the WebSocket).

Matching is done on track_id. Gandharva's results carry no frame_id and may arrive
at a different time from Arya's, so the LatestByTrack cache keeps the newest result
for each drone and the merge uses whatever is newest.

Sujit's RF output (drone_class, flight_mode, rf_confidence) is optional until he
confirms his format.
"""


def clean_id(value):
    """Pasted JSON sometimes has a Unicode minus (TRK−001). Turn it into a normal hyphen."""
    return str(value).replace("\u2212", "-").strip() if value is not None else None


def key_of(item):
    """The ID used to match results. Arya's tracks carry the simulator's drone_id,
    so prefer it; Gandharva and Sujit may send either drone_id or track_id."""
    return clean_id(item.get("drone_id") or item.get("track_id"))


class LatestByTrack:
    """Remembers the newest result for each track_id."""

    def __init__(self):
        self.items = {}

    def update(self, results):
        for r in results or []:
            self.items[key_of(r)] = r


def merge_frame(meta, tracker_out, acoustic, ood, rf=None):
    """acoustic, ood, rf: dicts of {track_id: result} (use LatestByTrack().items)."""
    rf = rf or {}
    tracks = []

    for t in tracker_out["tracks"]:
        tid = clean_id(t["track_id"])   # shown on the dashboard
        key = key_of(t)                 # used to match the other modules
        a = acoustic.get(key, {})
        o = ood.get(key, {})
        r = rf.get(key, {})

        unknown = bool(o.get("is_ood_unknown", False))
        assessment = o.get("rf_assessment")

        if unknown:
            drone_class, flight_mode = "UNKNOWN_UAS", "Unidentified_RF"
        else:
            drone_class = r.get("drone_class") or assessment or "PENDING"
            flight_mode = r.get("flight_mode", "PENDING")

        tracks.append({
            # Arya
            "track_id": tid,
            "raw_pos_xy_m": t["raw_pos_xy_m"],
            "kalman_pos_xy_m": t["kalman_pos_xy_m"],
            "velocity_xy_mps": t["velocity_xy_mps"],
            "direction": t["direction"],
            "threat_score": t["threat_score"],
            "zone_status": t["zone_status"],
            # Gandharva
            "acoustic_confirmed": bool(a.get("acoustic_confirmed", False)),
            "is_ood_unknown": unknown,
            "rf_assessment": assessment,
            # Sujit, with fallbacks until his output exists
            "drone_class": drone_class,
            "flight_mode": flight_mode,
            "rf_confidence": r.get("rf_confidence"),
        })

    alerts = []
    for al in tracker_out.get("alerts", []):
        if al:                                   # skip empty {} entries
            alerts.append({**al, "track_id": clean_id(al.get("track_id"))})

    return {
        "frame_id": tracker_out["frame_id"],
        "timestamp_utc": tracker_out["timestamp_utc"],
        "scenario_id": tracker_out["scenario_id"],
        "estimated_snr_db": meta["estimated_snr_db"],
        "waterfall_row_db": meta["waterfall_row_db"],
        "protected_asset_xy_m": meta["protected_asset_xy_m"],
        "restricted_zone": meta["restricted_zone"],
        "warning_radius_m": meta.get("warning_radius_m"),
        "active_tracks": tracks,
        "alerts": alerts,
    }
