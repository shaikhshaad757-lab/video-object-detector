"""
detector.py — Core live detection engine.

Handles:
  - automatic device selection (Apple MPS / CUDA / CPU)
  - model loading & caching (Ultralytics YOLO, graceful fallback)
  - object category grouping (person / animal / vehicle / other) + colors
  - running detection + ByteTrack tracking on a single frame
  - drawing annotated bounding boxes/labels onto a frame
  - computing live statistics

Pure OpenCV + Ultralytics — no Streamlit, no Ollama, no network calls beyond
the one-time model download. Reusable from app.py or any other entry point.
"""

import cv2

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

def get_device() -> str:
    """Pick the best available device: Apple MPS > CUDA > CPU."""
    if torch is not None:
        try:
            if torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        try:
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
    return "cpu"


# ---------------------------------------------------------------------------
# Model presets & loading
# ---------------------------------------------------------------------------

# "Fast" tries the newer, lighter yolo11n first and falls back to yolov8n if
# the installed ultralytics version doesn't support it yet.
MODEL_PRESETS = {
    "Fast":     ["yolo11n.pt", "yolov8n.pt"],
    "Balanced": ["yolov8s.pt"],
    "Accurate": ["yolov8m.pt"],
}


def load_model(preset: str, device: str):
    """Load (and auto-download if needed) a YOLO model for the given preset,
    with graceful fallback if the primary choice fails to load or the chosen
    device isn't supported. Returns (model, model_name_used, device_used)."""
    candidates = MODEL_PRESETS.get(preset, MODEL_PRESETS["Fast"])
    last_error = None
    for model_name in candidates:
        try:
            model = YOLO(model_name)
            used_device = device
            try:
                model.to(device)
            except Exception:
                used_device = "cpu"  # device unsupported by this build, fall back safely
            return model, model_name, used_device
        except Exception as e:
            last_error = e
            continue
    raise RuntimeError(f"Could not load any model for preset '{preset}': {last_error}")


# ---------------------------------------------------------------------------
# Category grouping + colors (BGR, for OpenCV)
# ---------------------------------------------------------------------------

ANIMAL_CLASSES = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"}

CATEGORY_COLORS = {
    "person":  (60, 200, 60),    # green
    "animal":  (0, 165, 255),    # orange
    "vehicle": (255, 144, 30),   # blue
    "other":   (170, 170, 170),  # gray
}


def categorize(class_name: str) -> str:
    if class_name == "person":
        return "person"
    if class_name in ANIMAL_CLASSES:
        return "animal"
    if class_name in VEHICLE_CLASSES:
        return "vehicle"
    return "other"


def classes_for_mode(mode: str, model_names: dict, custom_classes=None):
    """Return the list of class ids to detect for the chosen mode, or None
    (meaning 'all classes') when no restriction applies."""
    name_to_id = {v: k for k, v in model_names.items()}
    if mode == "All Objects":
        return None
    if mode == "People Only":
        return [name_to_id["person"]] if "person" in name_to_id else None
    if mode == "Animals Only":
        ids = [name_to_id[n] for n in ANIMAL_CLASSES if n in name_to_id]
        return ids or None
    if mode == "Vehicles Only":
        ids = [name_to_id[n] for n in VEHICLE_CLASSES if n in name_to_id]
        return ids or None
    if mode == "Custom" and custom_classes:
        ids = [name_to_id[n] for n in custom_classes if n in name_to_id]
        return ids or None
    return None


# ---------------------------------------------------------------------------
# Inference (detection + tracking)
# ---------------------------------------------------------------------------

def run_tracking(model, frame, conf: float, iou: float, classes, device: str):
    """Run YOLO + ByteTrack on a single frame. Falls back to plain detection
    (no tracking) and then to CPU if tracking/device-specific calls fail.
    Returns an Ultralytics Results object, or None if detection failed entirely."""
    try:
        results = model.track(
            frame, conf=conf, iou=iou, classes=classes, device=device,
            persist=True, tracker="bytetrack.yaml", verbose=False,
        )
        return results[0]
    except Exception:
        pass
    try:
        results = model(frame, conf=conf, iou=iou, classes=classes, device=device, verbose=False)
        return results[0]
    except Exception:
        pass
    try:
        results = model(frame, conf=conf, iou=iou, classes=classes, verbose=False)
        return results[0]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def draw_annotations(frame, result, model_names: dict, coord_scale: float = 1.0):
    """Draw bounding boxes + labels for a detection/tracking result onto
    `frame` IN PLACE, and return the list of detections found (for stats/UI).

    `coord_scale`: if inference ran on a downscaled copy of the frame
    (see run_tracking + inference-size setting), pass
    (original_size / inference_size) here so boxes are scaled back up to
    the full-resolution frame instead of only covering a corner of it.
    """
    detections = []
    if result is None or result.boxes is None or len(result.boxes) == 0:
        return detections

    h, w = frame.shape[:2]

    for box in result.boxes:
        try:
            raw = box.xyxy[0]
            if coord_scale != 1.0:
                x1, y1, x2, y2 = (float(v) * coord_scale for v in raw)
            else:
                x1, y1, x2, y2 = (float(v) for v in raw)
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        except Exception:
            continue
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        conf = float(box.conf[0]) if box.conf is not None else 0.0
        cls_id = int(box.cls[0]) if box.cls is not None else -1
        cls_name = model_names.get(cls_id, "object")
        category = categorize(cls_name)
        color = CATEGORY_COLORS[category]

        track_id = None
        if getattr(box, "id", None) is not None:
            try:
                track_id = int(box.id[0])
            except Exception:
                track_id = None

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"{cls_name.upper()} {conf * 100:.0f}%"
        if track_id is not None:
            label += f"  ID:{track_id}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = y1 - 8 if y1 - 8 - th > 0 else y1 + th + 10
        label_x = min(x1, max(0, w - tw - 6))

        cv2.rectangle(frame, (label_x, label_y - th - 6), (label_x + tw + 6, label_y + 4), color, -1)
        cv2.putText(frame, label, (label_x + 3, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        detections.append({
            "class_name": cls_name,
            "category": category,
            "confidence": conf,
            "track_id": track_id,
        })

    return detections