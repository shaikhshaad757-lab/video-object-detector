"""
streaming.py — Real-time WebRTC video pipeline.

THREE sources are all played through the SAME real-time pipeline:

  Browser Camera (laptop OR mobile — same mechanism either way)
      --(WebRTC, SENDRECV)-->  DetectionProcessor.recv()

  Uploaded Video
      --(aiortc MediaPlayer, RECVONLY)-->  DetectionProcessor.recv()

  IP Camera (RTSP/HTTP/MJPEG URL, e.g. a phone running an "IP Webcam" app)
      --(IPCameraTrack, RECVONLY)-->  DetectionProcessor.recv()

`DetectionProcessor.recv()` is invoked by aiortc/streamlit-webrtc's own
internal media thread for every incoming frame — there is NO Python
`while True: ... st.image() ... st.rerun()` loop anywhere in this module.
The browser <video> element renders the returned frames natively.

Because recv() runs on a background thread, it must:
  - never touch Streamlit widgets/session_state directly
  - only read/write shared data through SharedState's lock
  - always act on the CURRENT/LATEST frame (never buffer/queue old ones)
"""

import asyncio
import threading
import time
from collections import deque
from datetime import datetime

import av
import cv2
import numpy as np

from aiortc import VideoStreamTrack

from config import MAX_HISTORY_EVENTS
from detector import classes_for_mode, draw_annotations, run_tracking


# ---------------------------------------------------------------------------
# Shared state — the ONLY data that crosses the callback-thread boundary
# ---------------------------------------------------------------------------
class SharedState:
    """Thread-safe container for stats/detections/history. Written from the
    WebRTC callback thread, read from the main Streamlit thread."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with self._lock:
            self.last_detections = []
            self.unique_track_ids = set()
            self.display_fps_hist = []
            self.detect_fps_hist = []
            self.latency_ms_hist = []
            self._last_frame_time = None
            self.frame_counter = 0
            self.last_error = None
            self.history = deque(maxlen=MAX_HISTORY_EVENTS)

    def note_frame_displayed(self):
        now = time.time()
        with self._lock:
            if self._last_frame_time is not None:
                dt = now - self._last_frame_time
                if dt > 0:
                    self.display_fps_hist.append(1.0 / dt)
                    self.display_fps_hist = self.display_fps_hist[-30:]
            self._last_frame_time = now
            self.frame_counter += 1

    def note_detection(self, detections, detect_dt, latency_ms):
        with self._lock:
            self.last_detections = detections
            if detect_dt > 0:
                self.detect_fps_hist.append(1.0 / detect_dt)
                self.detect_fps_hist = self.detect_fps_hist[-30:]
            self.latency_ms_hist.append(latency_ms)
            self.latency_ms_hist = self.latency_ms_hist[-30:]
            for d in detections:
                if d["track_id"] is not None:
                    self.unique_track_ids.add((d["class_name"], d["track_id"]))

    def note_history_event(self, category: str, class_name: str):
        with self._lock:
            self.history.appendleft({
                "time": datetime.now().strftime("%H:%M:%S"),
                "category": category,
                "text": f"{class_name.capitalize()} detected",
            })

    def note_error(self, message):
        with self._lock:
            self.last_error = message

    def snapshot(self):
        """Point-in-time read for the UI. Safe to call from the main thread."""
        with self._lock:
            counts = {"person": 0, "animal": 0, "vehicle": 0, "other": 0}
            for d in self.last_detections:
                counts[d["category"]] = counts.get(d["category"], 0) + 1
            counts["total"] = len(self.last_detections)
            avg_fps = (sum(self.display_fps_hist) / len(self.display_fps_hist)
                       if self.display_fps_hist else 0.0)
            avg_detect_fps = (sum(self.detect_fps_hist) / len(self.detect_fps_hist)
                               if self.detect_fps_hist else 0.0)
            avg_latency = (sum(self.latency_ms_hist) / len(self.latency_ms_hist)
                            if self.latency_ms_hist else 0.0)
            return {
                "detections": list(self.last_detections),
                "counts": counts,
                "fps": avg_fps,
                "detect_fps": avg_detect_fps,
                "latency_ms": avg_latency,
                "unique_tracked": len(self.unique_track_ids),
                "last_error": self.last_error,
                "history": list(self.history),
            }


# ---------------------------------------------------------------------------
# Detection processor — the WebRTC video_frame_callback
# ---------------------------------------------------------------------------
class DetectionProcessor:
    """Bound to a single WebRTC stream via `video_frame_callback`.

    The model is loaded ONCE outside this class (via st.cache_resource) and
    just referenced here. `config` is a plain dict owned by the main
    Streamlit thread; scalar dict reads/writes are atomic under the GIL,
    sufficient for settings updated live from sliders — no lock needed.
    """

    def __init__(self, model, model_names, device: str, shared_state: SharedState, config: dict):
        self.model = model
        self.model_names = model_names
        self.device = device
        self.shared = shared_state
        self.config = config
        self._frame_idx = 0
        self._last_result = None
        self._last_coord_scale = 1.0
        self._prev_categories_seen = set()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        pipeline_start = time.time()
        try:
            img = frame.to_ndarray(format="bgr24")
        except Exception as e:
            self.shared.note_error(f"Failed to decode frame: {e}")
            return frame

        cfg = self.config
        infer_every_n = max(1, int(cfg.get("infer_every_n", 2)))
        do_infer = (self._frame_idx % infer_every_n == 0)

        if do_infer:
            try:
                infer_size = int(cfg.get("infer_size", 640))
                h, w = img.shape[:2]
                longest = max(h, w)
                scale = infer_size / longest if longest > infer_size else 1.0
                small = cv2.resize(img, (int(w * scale), int(h * scale))) if scale != 1.0 else img
                coord_scale = 1.0 / scale if scale != 1.0 else 1.0

                classes = classes_for_mode(cfg.get("mode", "All Objects"), self.model_names, cfg.get("custom_classes"))

                t0 = time.time()
                result = run_tracking(
                    self.model, small,
                    cfg.get("confidence", 0.4), cfg.get("iou", 0.45),
                    classes, self.device,
                )
                detect_dt = time.time() - t0

                self._last_result = result
                self._last_coord_scale = coord_scale
            except Exception as e:
                self.shared.note_error(f"Detection error: {e}")
                result = self._last_result
                coord_scale = self._last_coord_scale
                detect_dt = 0.0
        else:
            result = self._last_result
            coord_scale = self._last_coord_scale
            detect_dt = 0.0

        annotated = img  # draw directly onto the current (latest) frame — no copies/queues
        try:
            detections = draw_annotations(annotated, result, self.model_names, coord_scale=coord_scale)
        except Exception as e:
            self.shared.note_error(f"Drawing error: {e}")
            detections = []

        if do_infer:
            latency_ms = (time.time() - pipeline_start) * 1000.0
            self.shared.note_detection(detections, detect_dt, latency_ms)

            # Detection history: log an event only when a category newly
            # appears (not on every single frame it's still visible).
            categories_now = {d["class_name"] for d in detections}
            new_categories = categories_now - self._prev_categories_seen
            for cname in new_categories:
                match = next((d for d in detections if d["class_name"] == cname), None)
                if match:
                    self.shared.note_history_event(match["category"], cname)
            self._prev_categories_seen = categories_now

        self.shared.note_frame_displayed()
        self._frame_idx += 1

        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


# ---------------------------------------------------------------------------
# IP Camera support — wraps a cv2.VideoCapture(url) (RTSP/HTTP/MJPEG, e.g.
# a phone running an "IP Webcam"-style app) as a real-time aiortc track.
# ---------------------------------------------------------------------------
class IPCameraTrack(VideoStreamTrack):
    """A background thread continuously reads frames from the IP camera URL
    and keeps only the LATEST one. `recv()` (called by aiortc's own async
    loop) always returns that latest frame — old frames are dropped
    automatically, so a slow network/camera never builds up lag."""

    def __init__(self, url: str):
        super().__init__()
        self._url = url
        self._cap = cv2.VideoCapture(url)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open IP camera stream: {url}")
        self._lock = threading.Lock()
        self._latest_frame = None
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self):
        while self._running:
            ret, frame = self._cap.read()
            if not ret or frame is None:
                time.sleep(0.05)
                continue
            with self._lock:
                self._latest_frame = frame

    async def recv(self):
        pts, time_base = await self.next_timestamp()

        frame = None
        for _ in range(100):  # wait up to ~5s for the first frame
            with self._lock:
                frame = self._latest_frame
            if frame is not None:
                break
            await asyncio.sleep(0.05)

        if frame is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)

        av_frame = av.VideoFrame.from_ndarray(frame, format="bgr24")
        av_frame.pts = pts
        av_frame.time_base = time_base
        return av_frame

    def stop(self):
        self._running = False
        try:
            self._cap.release()
        except Exception:
            pass
        super().stop()


def validate_ip_camera_url(url: str, timeout_frames: int = 30):
    """Quick synchronous check that a stream URL can actually be opened and
    yields at least one frame, before committing to starting a WebRTC track.
    Returns (ok: bool, message: str)."""
    if not url or "://" not in url:
        return False, "Enter a full stream URL, e.g. http://192.168.1.42:8080/video"

    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        cap.release()
        return False, "Could not connect to the camera stream. Check the URL and that the camera is active."

    ok = False
    for _ in range(timeout_frames):
        ret, frame = cap.read()
        if ret and frame is not None:
            ok = True
            break
    cap.release()

    if not ok:
        return False, "Connected, but no video frames were received. The stream URL may be wrong or inactive."
    return True, "Stream OK"