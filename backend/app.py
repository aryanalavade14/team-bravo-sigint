"""Flask backend: runs the pipeline and streams one merged frame to the dashboard.

Every 0.5 s:  simulator frame -> Arya's tracker -> merge with Gandharva's results -> WebSocket

Gandharva's (and Sujit's) results are posted to:
    POST /api/acoustic   POST /api/ood   POST /api/rf     (one JSON object, or a list)
The ID in each result must be the simulator's drone_id.
Check the newest merged frame in a browser:   http://localhost:5000/api/latest

Run from the project root:   python backend/app.py
"""
import json
import random
import sys
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, request
from flask_sock import Sock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                 
sys.path.insert(0, str(ROOT / "simulator"))   # fake_input.py

from fake_input import generate_frame          # TODO: replace with the real simulator
from merge import LatestByTrack, key_of, merge_frame
from tracking.main import process_frame        # Arya's tracker

app = Flask(__name__)
sock = Sock(app)

acoustic_cache = LatestByTrack()   # Gandharva: acoustic
ood_cache = LatestByTrack()        # Gandharva: RF OOD
rf_cache = LatestByTrack()         # Sujit (format not confirmed yet)
state = {"frame": None, "snr_db": 10.0}
lock = threading.Lock()


def build_frame(frame_id):
    incoming = generate_frame(frame_id)

    for d in incoming["drones"]:
        key = key_of(d)
        # Placeholder until Gandharva's real OOD result arrives for this drone
        unknown = d["is_ood_unknown"]
        ood_cache.items.setdefault(key, {
            "drone_id": key, "is_ood_unknown": unknown,
            "rf_assessment": "UNKNOWN_UAS" if unknown else None})
        # Arya's threat score must use the OOD result that we will also display
        d["is_ood_unknown"] = bool(ood_cache.items[key]["is_ood_unknown"])

    tracker_out = process_frame(incoming)

    meta = {
        "estimated_snr_db": state["snr_db"],
        "waterfall_row_db": [random.uniform(-75, -40) for _ in range(64)],  # fake until Sujit's
        "protected_asset_xy_m": incoming["protected_asset_xy_m"],
        "restricted_zone": incoming["restricted_zone"],
        "warning_radius_m": incoming.get("warning_radius_m"),
    }
    return merge_frame(meta, tracker_out, acoustic_cache.items,
                       ood_cache.items, rf_cache.items)


def pipeline_loop():
    frame_id = 0
    while True:
        frame_id += 1
        try:
            frame = build_frame(frame_id)
            with lock:
                state["frame"] = frame
        except Exception as e:          # keep the stream alive if one frame fails
            print("pipeline error:", repr(e))
        time.sleep(0.5)                 # 2 frames per second


@sock.route("/ws/airspace-stream")
def stream(ws):
    last_sent = None
    while True:
        msg = ws.receive(timeout=0.1)   # slider message, e.g. {"snr_db": 5}
        if msg:
            state["snr_db"] = float(json.loads(msg).get("snr_db", state["snr_db"]))
        with lock:
            frame = state["frame"]
        if frame is not None and frame["frame_id"] != last_sent:
            ws.send(json.dumps(frame))
            last_sent = frame["frame_id"]


def _accept(cache):
    data = request.get_json(force=True)
    cache.update(data if isinstance(data, list) else [data])
    return jsonify(ok=True)


@app.post("/api/acoustic")
def post_acoustic():
    return _accept(acoustic_cache)


@app.post("/api/ood")
def post_ood():
    return _accept(ood_cache)


@app.post("/api/rf")
def post_rf():
    return _accept(rf_cache)


@app.get("/api/latest")
def latest():
    with lock:
        return jsonify(state["frame"])


if __name__ == "__main__":
    threading.Thread(target=pipeline_loop, daemon=True).start()
    app.run(port=5000)
