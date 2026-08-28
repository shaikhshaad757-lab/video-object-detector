import streamlit as st
import cv2
import tempfile
import os
import base64
import io
import requests
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Local Person Detector", layout="wide")

st.title("🎥 Local Video Person Detector")
st.caption("100% local — YOLOv8 for person detection + Ollama local LLM for appearance description. No cloud/API calls.")

# ---------------- Sidebar Settings ----------------
st.sidebar.header("⚙️ Settings")
frame_interval = st.sidebar.slider("Extract 1 frame every N seconds", 1, 10, 2)
confidence_threshold = st.sidebar.slider("YOLO confidence threshold", 0.1, 0.9, 0.5)
ollama_model = st.sidebar.text_input("Ollama vision model name", value="llava")
ollama_url = st.sidebar.text_input("Ollama API URL", value="http://localhost:11434/api/generate")
enable_descriptions = st.sidebar.checkbox("Generate descriptions via local LLM", value=True)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Setup needed:**\n"
    "1. Install [Ollama](https://ollama.com)\n"
    "2. Run: `ollama pull llava`\n"
    "3. Keep Ollama running in background\n"
)


@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")  # small & fast, auto-downloads on first run


def describe_person(image: Image.Image, model_name: str, url: str) -> str:
    """Send cropped person image to local Ollama vision model for a short description."""
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG")
    img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

    payload = {
        "model": model_name,
        "prompt": (
            "Describe this person's visible appearance in one short sentence "
            "(clothing color/type, approximate age range, notable features). "
            "Do not guess identity or name. Be concise and factual."
        ),
        "images": [img_b64],
        "stream": False,
    }
    try:
        resp = requests.post(url, json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception as e:
        return f"[LLM unavailable: {e}]"


def format_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])

if uploaded_file:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1])
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    st.video(uploaded_file)

    if st.button("🔍 Run Detection", type="primary"):
        model = load_model()
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        frame_step = max(1, int(fps * frame_interval))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        results_list = []
        progress = st.progress(0, text="Processing video...")

        frame_idx = 0
        with st.spinner("Detecting persons" + (" and generating descriptions..." if enable_descriptions else "...")):
            while True:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if not ret:
                    break

                timestamp_sec = frame_idx / fps
                detections = model(frame, classes=[0], conf=confidence_threshold, verbose=False)  # class 0 = person

                for box in detections[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])

                    crop = frame[max(0, y1):y2, max(0, x1):x2]
                    if crop.size == 0:
                        continue
                    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    pil_crop = Image.fromarray(crop_rgb)

                    description = "(descriptions disabled)"
                    if enable_descriptions:
                        description = describe_person(pil_crop, ollama_model, ollama_url)

                    results_list.append({
                        "timestamp": format_time(timestamp_sec),
                        "confidence": round(conf, 2),
                        "image": pil_crop,
                        "description": description,
                    })

                frame_idx += frame_step
                if total_frames > 0:
                    progress.progress(min(frame_idx / total_frames, 1.0))

        cap.release()
        progress.empty()

        st.success(f"Done! {len(results_list)} person detection(s) found.")

        if results_list:
            for r in results_list:
                with st.container(border=True):
                    cols = st.columns([1, 3])
                    with cols[0]:
                        st.image(r["image"], width=150)
                    with cols[1]:
                        st.markdown(f"**Timestamp:** {r['timestamp']}  |  **Confidence:** {r['confidence']}")
                        st.markdown(f"**Description:** {r['description']}")
        else:
            st.info("Koi person detect nahi hua is video me. Confidence threshold kam karke dobara try karein.")
