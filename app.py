"""
app.py — AI Live Object Detector (multi-source: Laptop/Mobile Camera, IP
Camera, Upload Video), Streamlit + streamlit-webrtc.

Important honesty note (see also the sidebar/help text in the UI):
"Laptop Camera" and "Mobile Camera" are NOT two different technologies —
both open the SAME browser-camera WebRTC stream. Whichever device's
browser loads this page, that device's camera is what gets used. The two
buttons exist so the source selector matches how you think about your
setup, not because there's separate code for each device.

"IP Camera" is a genuinely different, server-side path (cv2.VideoCapture
against a stream URL, e.g. a phone running an "IP Webcam" app) and is the
most reliable way to use a phone as a camera on a plain HTTP local network,
since it doesn't need the browser's camera permission or HTTPS at all.

Architecture: all three paths converge on the same real-time pipeline in
streaming.py — no blocking while-loop, no st.image()+st.rerun() video
transport anywhere.
"""

import tempfile
import time

import streamlit as st
from streamlit_autorefresh import st_autorefresh
from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer

from config import (
    ALERTABLE_CATEGORIES,
    APP_CAPTION,
    APP_TITLE,
    DEFAULT_PERFORMANCE_MODE,
    ICE_SERVERS,
    PERFORMANCE_MODES,
)
from detector import ANIMAL_CLASSES, VEHICLE_CLASSES, get_device, load_model
from streaming import DetectionProcessor, IPCameraTrack, SharedState, validate_ip_camera_url

st.set_page_config(page_title=APP_TITLE, layout="wide")

# ---------------------------------------------------------------------------
# Minimal responsive CSS — stacks panels and keeps video full-width on
# narrow (mobile) screens, no horizontal scrolling.
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@media (max-width: 768px) {
  .block-container { padding: 0.6rem 0.6rem 2rem 0.6rem !important; }
  video { width: 100% !important; height: auto !important; }
  div[data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; }
}
video { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

st.title(f"🟢 {APP_TITLE}")
st.caption(APP_CAPTION)

RTC_CONFIGURATION = RTCConfiguration({"iceServers": ICE_SERVERS})

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "shared_state" not in st.session_state:
    st.session_state.shared_state = SharedState()
if "config" not in st.session_state:
    st.session_state.config = {}
if "video_path" not in st.session_state:
    st.session_state.video_path = None
if "video_source_key" not in st.session_state:
    st.session_state.video_source_key = None
if "ip_camera_url_active" not in st.session_state:
    st.session_state.ip_camera_url_active = None
if "last_history_len" not in st.session_state:
    st.session_state.last_history_len = 0
if "processors" not in st.session_state:
    st.session_state.processors = {}
if "playing_since" not in st.session_state:
    st.session_state.playing_since = {}
if "reconnect_attempts" not in st.session_state:
    st.session_state.reconnect_attempts = 0

shared_state: SharedState = st.session_state.shared_state
config: dict = st.session_state.config


def get_or_create_processor(source_key: str) -> "DetectionProcessor":
    """Reuse the SAME DetectionProcessor instance across reruns for a given
    source, instead of constructing a new one every script run. This is a
    direct fix for one of the KeyError root causes: recreating objects tied
    to the WebRTC component on every rerun adds unnecessary per-rerun work,
    which increases the odds of the script run overlapping with the
    frontend's own component-state handshake and triggering the race.
    `config` and `shared_state` are already mutated in place elsewhere, so
    the existing processor picks up new settings automatically — it does
    not need to be replaced when confidence/mode/etc. change.
    """
    if source_key not in st.session_state.processors:
        st.session_state.processors[source_key] = DetectionProcessor(
            model, model_names, device, shared_state, config
        )
    return st.session_state.processors[source_key]

# ---------------------------------------------------------------------------
# Sidebar — Detection filters, performance, alerts
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("🎯 Detection")
    mode = st.selectbox("Detect", ["All Objects", "People Only", "Animals Only", "Vehicles Only", "Custom"])

    custom_classes = []
    if mode == "Custom":
        custom_classes = st.multiselect("Choose classes", sorted(ANIMAL_CLASSES | VEHICLE_CLASSES | {"person"}))

    confidence = st.slider("Confidence threshold", 0.10, 0.90, 0.40, 0.05)
    iou = st.slider("IOU threshold", 0.10, 0.90, 0.45, 0.05)
    st.caption("🟢 Person   🟠 Animal   🔵 Vehicle   ⚪ Other")

    st.header("⚡ Performance Mode")
    perf_mode = st.radio("Mode", list(PERFORMANCE_MODES.keys()),
                          index=list(PERFORMANCE_MODES.keys()).index(DEFAULT_PERFORMANCE_MODE),
                          help="Fast = smallest model + lowest inference resolution, best for real-time. "
                               "Accurate = larger model + full resolution, slower.")
    perf = PERFORMANCE_MODES[perf_mode]

    with st.expander("Advanced"):
        infer_size = st.select_slider("Inference resolution (px)", options=[416, 512, 640], value=perf["infer_size"])
        infer_every_n = st.slider("Run detection every N frames", 1, 10, perf["infer_every_n"])

    st.header("🔔 Alerts")
    st.caption("Visual notification only — no email/SMS/cloud.")
    alert_person = st.checkbox("Alert when Person detected")
    alert_animal = st.checkbox("Alert when Animal detected")
    alert_vehicle = st.checkbox("Alert when Vehicle detected")

config.update({
    "mode": mode,
    "custom_classes": custom_classes,
    "confidence": confidence,
    "iou": iou,
    "infer_every_n": infer_every_n,
    "infer_size": infer_size,
})
alert_flags = {"person": alert_person, "animal": alert_animal, "vehicle": alert_vehicle}

# ---------------------------------------------------------------------------
# Load model once (cached across reruns AND sessions)
# ---------------------------------------------------------------------------
device = get_device()


@st.cache_resource(show_spinner="Loading model...")
def get_cached_model(preset, dev):
    return load_model(preset, dev)


try:
    model, model_name, device = get_cached_model(perf["model_preset"], device)
except Exception as e:
    st.error(
        "Could not load the YOLO model. Check your internet connection for the first-time "
        f"download, or try a different Performance Mode.\n\nDetails: {e}"
    )
    st.stop()

model_names = model.names

# ---------------------------------------------------------------------------
# Source selector
# ---------------------------------------------------------------------------
st.subheader("Select Video Source")
source_mode = st.radio(
    "Source",
    ["💻 Laptop Camera", "📱 Mobile Camera", "📡 IP Camera", "🎥 Upload Video"],
    horizontal=True,
    label_visibility="collapsed",
)

if source_mode in ("💻 Laptop Camera", "📱 Mobile Camera"):
    st.caption(
        "Both options open the same browser-camera stream — whichever device's browser has "
        "this page open is the camera that starts. Open this app on your phone to use it as "
        "'Mobile Camera'; open it on your laptop to use it as 'Laptop Camera'."
    )

video_col, stats_col = st.columns([2, 1])
webrtc_ctx = None

with video_col:
    # ---------------- Laptop / Mobile Camera (same mechanism) ----------------
    if source_mode in ("💻 Laptop Camera", "📱 Mobile Camera"):
        processor = get_or_create_processor("browser-camera")
        try:
            webrtc_ctx = webrtc_streamer(
                key="browser-camera",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=RTC_CONFIGURATION,
                video_frame_callback=processor.recv,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )
        except Exception as e:
            st.error(f"Could not start the camera stream.\n\nDetails: {e}")

        if webrtc_ctx and not webrtc_ctx.state.playing:
            with st.expander("Camera not showing? Troubleshooting", expanded=False):
                st.markdown(
                    "- Click **Start** above and allow camera access when your browser prompts you.\n"
                    "- **Camera unavailable**: make sure no other app (Zoom, FaceTime, another tab) "
                    "is currently using the camera.\n"
                    "- **Permission denied**: re-enable it in your browser's site settings and reload.\n"
                    "- On macOS: System Settings → Privacy & Security → Camera → allow your browser.\n"
                    "- `localhost` works over plain HTTP. Accessing from a **phone over your LAN IP "
                    "(e.g. `http://192.168.1.x:8501`) will usually be blocked by the browser** unless "
                    "the connection is HTTPS — see the network setup notes below the video."
                )

    # ---------------- IP Camera ----------------
    elif source_mode == "📡 IP Camera":
        st.markdown("**Camera Stream URL**")
        url_col, btn_col = st.columns([3, 1])
        ip_url = url_col.text_input("Stream URL", placeholder="http://192.168.1.42:8080/video",
                                     label_visibility="collapsed")
        connect_clicked = btn_col.button("CONNECT", use_container_width=True)

        if connect_clicked:
            with st.spinner("Connecting to stream..."):
                ok, message = validate_ip_camera_url(ip_url)
            if ok:
                st.session_state.ip_camera_url_active = ip_url
                shared_state.reset()
                st.success("Connected.")
            else:
                st.session_state.ip_camera_url_active = None
                st.error(
                    f"{message}\n\nCheck:\n"
                    "1. The camera device and this computer are on the same network.\n"
                    "2. The stream URL is correct (test it by opening it directly in a browser tab).\n"
                    "3. The camera/streaming app is running and active."
                )

        if st.session_state.ip_camera_url_active:
            active_url = st.session_state.ip_camera_url_active

            def _make_ip_track():
                return IPCameraTrack(active_url)

            processor = get_or_create_processor(f"ip-camera-{active_url}")
            try:
                webrtc_ctx = webrtc_streamer(
                    key=f"ip-camera-{active_url}",
                    mode=WebRtcMode.RECVONLY,
                    rtc_configuration=RTC_CONFIGURATION,
                    source_video_track=_make_ip_track(),
                    video_frame_callback=processor.recv,
                    media_stream_constraints={"video": True, "audio": False},
                    async_processing=True,
                )
            except Exception as e:
                st.error(f"Could not start the IP camera stream.\n\nDetails: {e}")
        else:
            st.info(
                "Enter a stream URL and click CONNECT. For a phone: install an IP-camera app "
                "(e.g. 'IP Webcam' on Android) that exposes an MJPEG/HTTP video URL, then use "
                "that URL here — this works over plain HTTP, no HTTPS needed."
            )

    # ---------------- Upload Video ----------------
    else:
        uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])

        if uploaded_file is not None:
            source_key = f"upload:{uploaded_file.name}:{uploaded_file.size}"
            if source_key != st.session_state.video_source_key:
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tfile.write(uploaded_file.getvalue())
                tfile.close()
                st.session_state.video_path = tfile.name
                st.session_state.video_source_key = source_key
                shared_state.reset()

            video_path = st.session_state.video_path

            def _make_player():
                from aiortc.contrib.media import MediaPlayer
                return MediaPlayer(video_path)

            processor = get_or_create_processor("video-file-stream")
            try:
                webrtc_ctx = webrtc_streamer(
                    key="video-file-stream",
                    mode=WebRtcMode.RECVONLY,
                    rtc_configuration=RTC_CONFIGURATION,
                    player_factory=_make_player,
                    video_frame_callback=processor.recv,
                    media_stream_constraints={"video": True, "audio": False},
                    async_processing=True,
                )
            except Exception as e:
                st.error(
                    "Could not start video playback. The file may use an unsupported codec.\n\n"
                    f"Details: {e}"
                )
        else:
            st.info("Upload a video to start real-time detection.")

# ---------------------------------------------------------------------------
# Live stats + history panel
# ---------------------------------------------------------------------------
with stats_col:
    # `webrtc_ctx.state.playing` and `st_autorefresh()` both read internal
    # Streamlit session_state entries maintained by the custom-component
    # protocol. If the browser tab's WebSocket connection drops and
    # reconnects (backgrounded mobile tab, laptop sleep, brief network
    # hiccup, or the previous script run taking too long), Streamlit marks
    # the old session state "disconnected" and any raw read of one of its
    # keys raises KeyError — this is the exact `browser-camera:frontend...`
    # crash. Catching it here means the app degrades gracefully for one
    # rerun (shows IDLE) and self-heals on the next rerun instead of
    # crashing with "Uncaught app execution".
    try:
        is_playing = bool(webrtc_ctx and webrtc_ctx.state.playing)
    except KeyError:
        is_playing = False
        st.session_state.reconnect_attempts += 1

    if is_playing:
        st.session_state.reconnect_attempts = 0
        started_at = st.session_state.playing_since.setdefault(source_mode, time.time())
        settled = (time.time() - started_at) > 1.5  # let the WebRTC handshake finish before polling it
        if settled:
            try:
                st_autorefresh(interval=1500, key="stats_refresh")
            except KeyError:
                pass
    else:
        st.session_state.playing_since.pop(source_mode, None)

    snap = shared_state.snapshot()

    st.markdown("🟢 **LIVE**" if is_playing else "⚪ **IDLE**")

    m1, m2 = st.columns(2)
    m1.metric("Display FPS", f"{snap['fps']:.0f}")
    m2.metric("Detection FPS", f"{snap['detect_fps']:.0f}")
    st.metric("Latency", f"{snap['latency_ms']:.0f} ms")
    st.metric("Objects", snap["counts"]["total"])

    n1, n2 = st.columns(2)
    n1.metric("🟢 Persons", snap["counts"]["person"])
    n2.metric("🟠 Animals", snap["counts"]["animal"])
    n3, n4 = st.columns(2)
    n3.metric("🔵 Vehicles", snap["counts"]["vehicle"])
    n4.metric("⚪ Other", snap["counts"]["other"])

    st.caption(f"Model: {model_name.replace('.pt', '')}  |  Device: {device.upper()}  |  {infer_size}px")
    st.caption(
        f"Tracked objects this session: {snap['unique_tracked']} "
        "— tracking-based estimate, not identity recognition."
    )

    if snap["last_error"]:
        st.warning(f"Last processing warning: {snap['last_error']}")

    # Alerts — visual toast only, fired once per new history event
    new_events = snap["history"][: max(0, len(snap["history"]) - st.session_state.last_history_len)]
    for ev in reversed(new_events):
        if ev["category"] in ALERTABLE_CATEGORIES and alert_flags.get(ev["category"]):
            st.toast(f"🔔 {ev['text']} at {ev['time']}")
    st.session_state.last_history_len = len(snap["history"])

    st.markdown("---")
    st.markdown("**Current Objects**")
    if snap["detections"]:
        for d in snap["detections"]:
            tid_str = f"ID:{d['track_id']}" if d["track_id"] is not None else ""
            st.text(f"{d['class_name'].capitalize():<12} {tid_str:<8} {d['confidence']*100:.0f}%")
    else:
        st.caption("No objects currently detected.")

    with st.expander("Recent Activity"):
        if snap["history"]:
            for ev in snap["history"][:20]:
                st.text(f"{ev['time']}  {ev['text']}")
        else:
            st.caption("No detections yet.")

st.markdown("---")
with st.expander("📶 Accessing this app from your phone (local network)"):
    st.markdown(
        "**1. Start the app so it's reachable on your network:**\n"
        "```bash\n"
        "streamlit run app.py --server.address 0.0.0.0\n"
        "```\n"
        "**2. Find your Mac's local IP:**\n"
        "```bash\n"
        "ipconfig getifaddr en0\n"
        "```\n"
        "**3. On your phone (same WiFi), open:** `http://<that-ip>:8501`\n\n"
        "**Important — browser camera over plain HTTP will likely be blocked.** Browsers only allow "
        "camera access (`getUserMedia`) on `localhost` or a secure (HTTPS) origin. A phone opening "
        "`http://192.168.x.x:8501` is neither, so **📱 Mobile Camera may not prompt for permission "
        "at all.** Two ways around this:\n\n"
        "- **Easiest — use 📡 IP Camera instead.** Install an IP-camera app on your phone (e.g. "
        "'IP Webcam' on Android), which serves the stream over plain HTTP — no browser permission or "
        "HTTPS required, and it works with the setup above as-is.\n"
        "- **Or set up HTTPS for real Mobile Camera use:** generate a local cert with "
        "[mkcert](https://github.com/FiloSottile/mkcert), then run:\n"
        "```bash\n"
        "streamlit run app.py --server.address 0.0.0.0 "
        "--server.sslCertFile=cert.pem --server.sslKeyFile=key.pem\n"
        "```\n"
        "and open `https://<mac-ip>:8501` on your phone (accept the self-signed certificate warning). "
        "A tunnel tool like `ngrok http 8501` or `cloudflared tunnel --url http://localhost:8501` "
        "also works and avoids the cert step, at the cost of routing traffic through that tunnel service."
    )