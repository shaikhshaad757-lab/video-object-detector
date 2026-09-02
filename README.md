# 🟢 AI Live Object Detector

Real-time, fully local object detection and tracking — laptop camera, mobile camera, IP camera, or an uploaded video. Built with **Streamlit + streamlit-webrtc + Ultralytics YOLO + ByteTrack**, optimized for **Apple Silicon (M-series MPS)**.

No cloud APIs. No Ollama/LLaVA. No CUDA dependencies. Everything runs on your machine.

---

## What this actually is

A real-time WebRTC video pipeline — **not** a "sample a frame every few seconds" tool. The video you see is a live stream rendered natively by the browser's `<video>` element; detection boxes are drawn onto frames inside a background callback as they arrive. There is no blocking `while` loop and no `st.image()` + `st.rerun()` frame transport anywhere in the pipeline.

```
Laptop/Mobile Browser Camera ──WebRTC(SENDRECV)──┐
Uploaded Video ──aiortc MediaPlayer(RECVONLY)────┼──► DetectionProcessor.recv()
IP Camera URL ──IPCameraTrack(RECVONLY)──────────┘         │
                                    resize → YOLO + ByteTrack → scale boxes → draw
                                                             │
                                    annotated frame ──► browser <video> (live stream)
```

A separate, independent CLI tool (`detect.py`) is also included for offline batch analysis of a folder of videos — see [Terminal Tool](#-terminal-tool-detectpy) below.

---

## Features

- **Four video sources**, switchable from one UI:
  - 💻 **Laptop Camera** / 📱 **Mobile Camera** — same underlying browser-camera WebRTC mechanism; whichever device's browser has the page open, that device's camera is used. (These are labels for your convenience, not two different technologies.)
  - 📡 **IP Camera** — point it at any MJPEG/HTTP/RTSP stream URL (e.g. a phone running an "IP Webcam" app). Works over plain HTTP, no browser permission or HTTPS needed — the most reliable way to use a phone as a camera on a local network.
  - 🎥 **Upload Video** — plays through the exact same real-time pipeline as the live sources.
- **All 80 COCO object classes** detected — not just people. Filter by All Objects / People Only / Animals Only / Vehicles Only / Custom class list.
- **ByteTrack object tracking** — each object gets a stable `ID:n` across frames. (This is tracking within the current session, _not_ identity/face recognition.)
- **Category-consistent colors**: 🟢 person · 🟠 animal · 🔵 vehicle · ⚪ other.
- **Three performance modes** (Fast / Balanced / Accurate) trading off model size and inference resolution; adjustable confidence, IOU, and detection-frame-skip.
- **Automatic device selection**: Apple MPS → CUDA → CPU, with graceful fallback.
- **Live stats panel**: display FPS, detection FPS, latency, live object counts by category, model, device.
- **Detection history** (last 50 events) and optional visual (in-app) alerts per category — no email/SMS/cloud.
- **Latest-frame-only processing** — for both the browser camera and IP camera sources, old frames are dropped automatically so a slow network/model never builds up lag.
- **Responsive layout** — usable on a phone screen, no horizontal scrolling.

---

## Project structure

| File               | Responsibility                                                                                                                                                |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `app.py`           | Streamlit UI — source selector, sidebar controls, live stats/history panel                                                                                    |
| `streaming.py`     | The real-time WebRTC pipeline: `DetectionProcessor` (frame callback), `SharedState` (thread-safe stats), `IPCameraTrack` (latest-frame-only IP camera reader) |
| `detector.py`      | Model loading, device selection, category grouping/colors, tracking + drawing logic — no Streamlit/WebRTC dependency, reusable anywhere                       |
| `config.py`        | Performance-mode presets, ICE server config, history/alert constants                                                                                          |
| `detect.py`        | Independent terminal/CLI tool — batch-processes a folder of videos, benchmarks YOLOv8n/s/m, prints results to stdout. Not part of the live app.               |
| `requirements.txt` | Pinned for macOS Apple Silicon + Python 3.11 (see note below on `av`)                                                                                         |

---

## Setup (macOS, Apple Silicon, Python 3.11)

```bash
cd video-object-detector

python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

> **Why Python 3.11 specifically:** the pinned `av` (PyAV) version needs prebuilt wheels; on other Python versions or an unpinned `av`, pip may fall back to compiling from source (needs FFmpeg + a C compiler). See the comment block at the top of `requirements.txt` for the exact version-compatibility reasoning.

Verify the install:

```bash
python -c "import torch; print('Torch:', torch.__version__, '| MPS:', torch.backends.mps.is_available())"
python -c "from streamlit_webrtc import webrtc_streamer; print('WebRTC OK')"
python -c "import av; print('PyAV:', av.__version__)"
```

`MPS` should print `True` on an M-series Mac.

## Run the live app

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. Select a source, click **Start**, allow camera permission if prompted.

## Run the terminal tool

```bash
python detect.py                      # benchmarks yolov8n/s/m on everything in videos/
python detect.py --model yolov8s.pt   # skip benchmark, use one model
python detect.py --interval 3 --conf 0.6
```

Put video files in a `videos/` folder next to `detect.py` first. Full details in the header comment of `detect.py`.

---

## Using your phone as a camera

Start the app so it's reachable on your network:

```bash
streamlit run app.py --server.address 0.0.0.0
```

Find your Mac's LAN IP:

```bash
ipconfig getifaddr en0
```

Open `http://<that-ip>:8501` on your phone (same WiFi).

**Important — read before relying on Mobile Camera:** browsers only allow camera access (`getUserMedia`) on `localhost` or a secure (HTTPS) origin. A phone opening a plain `http://192.168.x.x:8501` URL will likely **not** get a camera permission prompt at all. Two real options:

1. **Easiest — use 📡 IP Camera instead.** Install an IP-camera app on the phone (e.g. "IP Webcam" on Android), which serves video over plain HTTP. Paste that URL into the app's IP Camera tab. No HTTPS, no browser permission needed.
2. **Or set up HTTPS for real Mobile Camera use** — generate a local cert with [mkcert](https://github.com/FiloSottile/mkcert):
   ```bash
   streamlit run app.py --server.address 0.0.0.0 \
     --server.sslCertFile=cert.pem --server.sslKeyFile=key.pem
   ```
   then open `https://<mac-ip>:8501` on the phone (accept the self-signed cert warning). A tunnel like `ngrok http 8501` also works and skips the cert step.

---

## Performance modes

| Mode           | Model                      | Inference size | Frame skip      |
| -------------- | -------------------------- | -------------- | --------------- |
| Fast (default) | yolo11n → yolov8n fallback | 416px          | every 3rd frame |
| Balanced       | yolov8s                    | 512px          | every 2nd frame |
| Accurate       | yolov8m                    | 640px          | every frame     |

All adjustable further in the sidebar's "Advanced" section (confidence, IOU, exact inference resolution, frame-skip count).

---

## Known limitations (stated honestly, not hidden)

- **Tracking IDs are session-based, not identity recognition.** The same physical person/object leaving and re-entering frame may get a new ID.
- **Mobile Camera (browser) needs HTTPS/localhost** — see above. IP Camera mode is the reliable phone-camera path over plain HTTP.
- **`av` is version-pinned to `15.1.0`** because PyAV requires macOS 14.0+ (Sonoma) for its wheels from v16 onward; 15.1.0 is the newest version still compatible with macOS 13 (Ventura). If you're confirmed on Sonoma or newer, you can relax this pin — see the comment in `requirements.txt`.
- **The `AVFFrameReceiver`/`AVFAudioReceiver` duplicate-class warning** you may see on macOS is a known, generally harmless side effect of both PyAV and `opencv-python` independently bundling FFmpeg's AVFoundation glue. It's cosmetic unless accompanied by an actual crash.
- **Not tested on physical Apple Silicon hardware by the assistant that built this** — the code is verified for syntax correctness and against documented library APIs/behavior, but MPS performance, camera permission flows, and mobile browser quirks should be confirmed on your actual device.

---

## Troubleshooting

**Camera won't start / stays black**

- Click Start and allow the permission prompt.
- Check no other app (Zoom, FaceTime, another tab) is using the camera.
- macOS: System Settings → Privacy & Security → Camera → confirm your browser is allowed.

**`KeyError` / app crashes shortly after starting a stream**

- Fixed as of the current `app.py` — if you still see this, it means the browser tab's connection dropped and reconnected (backgrounded tab, sleep, network blip). The app should now show "IDLE" and recover on its own within a couple of seconds rather than crashing. If it still hard-crashes, please share the exact traceback.

**`av` tries to build from source during `pip install`**

```bash
sw_vers -productVersion
```

`av==15.1.0` needs macOS 13.0+. If you're on macOS 12 or older, that's the actual blocker (not a requirements.txt issue) — PyAV's minimum supported version has moved past it.

**IP Camera won't connect**

- Confirm phone and computer are on the same WiFi.
- Test the stream URL directly by opening it in a browser tab first.
- Confirm the camera/streaming app is actively running on the phone.
