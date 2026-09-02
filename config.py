"""
config.py — Central performance/config constants for the live detector.

Keeping these in one place makes "Fast / Balanced / Accurate" performance
modes and future tuning easy without touching detector.py or app.py logic.
"""

# Performance mode -> model preset (see detector.MODEL_PRESETS) + inference
# resolution + how many frames to skip between YOLO runs.
PERFORMANCE_MODES = {
    "Fast":     {"model_preset": "Fast",     "infer_size": 416, "infer_every_n": 3},
    "Balanced": {"model_preset": "Balanced", "infer_size": 512, "infer_every_n": 2},
    "Accurate": {"model_preset": "Accurate", "infer_size": 640, "infer_every_n": 1},
}

DEFAULT_PERFORMANCE_MODE = "Fast"

# How many recent "X detected" events to keep in memory (bounded, no
# unlimited growth).
MAX_HISTORY_EVENTS = 50

# Public STUN server — sufficient for LAN + most home-NAT WebRTC connections
# without needing to run a TURN server.
ICE_SERVERS = [{"urls": ["stun:stun.l.google.com:19302"]}]

APP_TITLE = "AI Live Object Detector"
APP_CAPTION = "Real-time local computer vision — YOLO + ByteTrack over WebRTC. Fully offline, no cloud calls."

ALERTABLE_CATEGORIES = ["person", "animal", "vehicle"]