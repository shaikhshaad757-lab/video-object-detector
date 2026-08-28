"""
Terminal-based Video Object Detector — Full Model Comparison
--------------------------------------------------------------
- YOLOv8n, YOLOv8s, YOLOv8m benchmark
- Same video frames used for every model
- One frame every 2 seconds
- Confidence threshold default = 0.80
- Detects ALL COCO classes
- Shows complete results for ALL 3 models
- Shows processing time comparison
- No Streamlit
- No Ollama
- No LLaVA
"""

import argparse
import os
import sys
import time
from collections import defaultdict

import cv2
from ultralytics import YOLO


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

VIDEO_EXTENSIONS = (
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
)

VIDEOS_DIR = "videos"

BENCHMARK_MODELS = [
    "yolov8n.pt",
    "yolov8s.pt",
    "yolov8m.pt",
]


# ------------------------------------------------------------
# TIME FORMAT
# ------------------------------------------------------------

def format_time(seconds: float) -> str:
    """
    Convert seconds into MM:SS format.
    """

    minutes, secs = divmod(int(seconds), 60)

    return f"{minutes:02d}:{secs:02d}"


# ------------------------------------------------------------
# FIND VIDEOS
# ------------------------------------------------------------

def find_videos(folder: str) -> list:
    """
    Find all supported video files inside videos/ folder.
    """

    if not os.path.isdir(folder):
        os.makedirs(folder, exist_ok=True)
        return []

    videos = []

    for filename in sorted(os.listdir(folder)):

        if filename.lower().endswith(VIDEO_EXTENSIONS):
            videos.append(filename)

    return videos


# ------------------------------------------------------------
# EXTRACT FRAMES EVERY N SECONDS
# ------------------------------------------------------------

def extract_sampled_frames(video_path: str, interval_sec: float):
    """
    Extract one frame every interval_sec seconds.

    Returns:
        [
            (timestamp_seconds, frame),
            ...
        ]

    or None if video cannot be opened.
    """

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = 25.0

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    frame_step = max(
        1,
        int(round(fps * interval_sec))
    )

    sampled_frames = []

    frame_idx = 0

    while True:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_idx
        )

        ret, frame = cap.read()

        if not ret:
            break

        timestamp = frame_idx / fps

        sampled_frames.append(
            (
                timestamp,
                frame
            )
        )

        frame_idx += frame_step

        if (
            total_frames > 0
            and frame_idx >= total_frames
        ):
            break

    cap.release()

    return sampled_frames


# ------------------------------------------------------------
# BUILD SAME FRAME CACHE
# ------------------------------------------------------------

def build_frame_cache(
    videos: list,
    interval_sec: float
):
    """
    Extract frames only once.

    Every YOLO model receives exactly
    the same frames.

    This makes the comparison fair.
    """

    frame_cache = {}

    print("=" * 65)
    print("EXTRACTING VIDEO FRAMES")
    print("=" * 65)

    print(
        f"Frame interval: {interval_sec} seconds\n"
    )

    for video_name in videos:

        video_path = os.path.join(
            VIDEOS_DIR,
            video_name
        )

        print(
            f"Reading: {video_name}"
        )

        frames = extract_sampled_frames(
            video_path,
            interval_sec
        )

        if frames is None:

            print(
                f"ERROR: Could not open video: "
                f"{video_name}"
            )

            frame_cache[video_name] = None

            continue

        frame_cache[video_name] = frames

        print(
            f"  Frames sampled: {len(frames)}"
        )

    print()

    return frame_cache


# ------------------------------------------------------------
# RUN ONE MODEL
# ------------------------------------------------------------

def run_model_on_cache(
    model,
    frame_cache: dict,
    conf: float,
    iou: float
):
    """
    Run YOLO model on every cached frame.

    Returns:

        results_by_video
        elapsed_time
    """

    results_by_video = {}

    start_time = time.perf_counter()

    for video_name, frames in frame_cache.items():

        if frames is None:

            results_by_video[
                video_name
            ] = None

            continue

        video_results = []

        for timestamp_sec, frame in frames:

            predictions = model(
                frame,
                conf=conf,
                iou=iou,
                verbose=False
            )

            counts = defaultdict(int)

            result = predictions[0]

            if result.boxes is not None:

                for box in result.boxes:

                    cls_id = int(
                        box.cls[0]
                    )

                    cls_name = model.names.get(
                        cls_id,
                        str(cls_id)
                    )

                    counts[cls_name] += 1

            video_results.append(
                (
                    timestamp_sec,
                    dict(counts)
                )
            )

        results_by_video[
            video_name
        ] = video_results

    elapsed_time = (
        time.perf_counter()
        - start_time
    )

    return (
        results_by_video,
        elapsed_time
    )


# ------------------------------------------------------------
# PRINT RESULTS FOR ONE MODEL
# ------------------------------------------------------------

def print_model_results(
    model_name: str,
    results_by_video: dict
):
    """
    Print complete detection results
    for one YOLO model.
    """

    label = model_name.replace(
        ".pt",
        ""
    ).upper()

    print()
    print("=" * 65)
    print(f"{label} RESULTS")
    print("=" * 65)

    for video_name, video_results in results_by_video.items():

        print()
        print(
            f"VIDEO: {video_name}"
        )

        print("-" * 65)

        if video_results is None:

            print(
                "ERROR: Video could not be opened."
            )

            continue

        for timestamp_sec, counts in video_results:

            print(
                f"[{format_time(timestamp_sec)}]"
            )

            if counts:

                for class_name in sorted(
                    counts.keys()
                ):

                    print(
                        f"  {class_name}: "
                        f"{counts[class_name]}"
                    )

            else:

                print(
                    "  No objects detected"
                )

            print()


# ------------------------------------------------------------
# BENCHMARK
# ------------------------------------------------------------

def run_benchmark(
    frame_cache: dict,
    conf: float,
    iou: float
):
    """
    Run all three YOLO models.

    Returns:

        fastest_model
        all_results
        timings
    """

    print()
    print("=" * 65)
    print("YOLO MODEL BENCHMARK")
    print("=" * 65)

    print()
    print(
        f"Confidence Threshold : {conf}"
    )

    print(
        f"IOU Threshold        : {iou}"
    )

    print(
        f"Frame Interval       : "
        f"2 seconds"
    )

    print(
        f"Videos               : "
        f"{len(frame_cache)}"
    )

    print()

    print("-" * 65)
    print("MODEL PERFORMANCE")
    print("-" * 65)

    print()

    print(
        f"{'Model':<15}"
        f"{'Processing Time':>20}"
    )

    print("-" * 40)

    timings = {}

    all_results = {}

    # --------------------------------------------------------
    # RUN EACH MODEL
    # --------------------------------------------------------

    for model_name in BENCHMARK_MODELS:

        label = model_name.replace(
            ".pt",
            ""
        ).upper()

        print(
            f"\nLoading {label}..."
        )

        # Model loading is NOT included
        # in processing benchmark.
        model = YOLO(model_name)

        results, elapsed = run_model_on_cache(
            model,
            frame_cache,
            conf,
            iou
        )

        timings[
            model_name
        ] = elapsed

        all_results[
            model_name
        ] = results

        print(
            f"{label:<15}"
            f"{elapsed:>15.2f} sec"
        )

    # --------------------------------------------------------
    # FIND FASTEST
    # --------------------------------------------------------

    fastest_model = min(
        timings,
        key=timings.get
    )

    fastest_label = fastest_model.replace(
        ".pt",
        ""
    ).upper()

    print()

    print("=" * 65)
    print("FASTEST MODEL")
    print("=" * 65)

    print(
        f"Model          : {fastest_label}"
    )

    print(
        f"Processing Time : "
        f"{timings[fastest_model]:.2f} sec"
    )

    print("=" * 65)

    return (
        fastest_model,
        all_results,
        timings
    )


# ------------------------------------------------------------
# PRINT COMPARISON
# ------------------------------------------------------------

def print_comparison(timings: dict):

    print()
    print("=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)

    print()

    sorted_models = sorted(
        timings.items(),
        key=lambda item: item[1]
    )

    for rank, (
        model_name,
        elapsed
    ) in enumerate(
        sorted_models,
        start=1
    ):

        label = model_name.replace(
            ".pt",
            ""
        ).upper()

        print(
            f"{rank}. "
            f"{label:<12} "
            f"{elapsed:.2f} sec"
        )

    print()

    fastest_model = sorted_models[0][0]

    fastest_label = fastest_model.replace(
        ".pt",
        ""
    ).upper()

    print(
        f"FASTEST MODEL: "
        f"{fastest_label}"
    )

    print(
        f"FASTEST TIME: "
        f"{timings[fastest_model]:.2f} sec"
    )

    print()

    print("=" * 65)


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Terminal-based video object "
            "detector with YOLO model benchmark"
        )
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help=(
            "Seconds between analyzed frames "
            "(default: 2)"
        )
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Use one specific model instead "
            "of benchmarking all models"
        )
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.80,
        help=(
            "Confidence threshold "
            "(default: 0.80)"
        )
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help=(
            "IOU threshold for NMS "
            "(default: 0.45)"
        )
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # VALIDATE SETTINGS
    # --------------------------------------------------------

    if args.interval <= 0:

        print(
            "ERROR: interval must be greater than 0."
        )

        sys.exit(1)

    if not 0 <= args.conf <= 1:

        print(
            "ERROR: confidence must be between 0 and 1."
        )

        sys.exit(1)

    if not 0 <= args.iou <= 1:

        print(
            "ERROR: IOU must be between 0 and 1."
        )

        sys.exit(1)

    # --------------------------------------------------------
    # FIND VIDEOS
    # --------------------------------------------------------

    videos = find_videos(
        VIDEOS_DIR
    )

    if not videos:

        print(
            f"No video files found in "
            f"{VIDEOS_DIR}/ folder."
        )

        print()

        print(
            "Put your video files inside:"
        )

        print(
            f"  {VIDEOS_DIR}/"
        )

        sys.exit(0)

    print()
    print("=" * 65)

    print(
        f"Found {len(videos)} video(s)."
    )

    print("=" * 65)

    print()

    # --------------------------------------------------------
    # EXTRACT SAME FRAMES
    # --------------------------------------------------------

    frame_cache = build_frame_cache(
        videos,
        args.interval
    )

    # --------------------------------------------------------
    # SINGLE MODEL MODE
    # --------------------------------------------------------

    if args.model:

        print()
        print("=" * 65)
        print(
            f"LOADING MODEL: "
            f"{args.model.upper()}"
        )
        print("=" * 65)

        model = YOLO(
            args.model
        )

        results_by_video, elapsed = (
            run_model_on_cache(
                model,
                frame_cache,
                args.conf,
                args.iou
            )
        )

        print()
        print(
            f"Processing Time: "
            f"{elapsed:.2f} sec"
        )

        print_model_results(
            args.model,
            results_by_video
        )

        print()
        print("=" * 65)
        print("VIDEO PROCESSING COMPLETE")
        print("=" * 65)

        return

    # --------------------------------------------------------
    # BENCHMARK ALL THREE MODELS
    # --------------------------------------------------------

    (
        fastest_model,
        all_results,
        timings
    ) = run_benchmark(
        frame_cache,
        args.conf,
        args.iou
    )

    # --------------------------------------------------------
    # PRINT ALL THREE MODEL RESULTS
    # --------------------------------------------------------

    for model_name in BENCHMARK_MODELS:

        print_model_results(
            model_name,
            all_results[model_name]
        )

    # --------------------------------------------------------
    # PRINT FINAL COMPARISON
    # --------------------------------------------------------

    print_comparison(
        timings
    )

    # --------------------------------------------------------
    # FINAL
    # --------------------------------------------------------

    fastest_label = fastest_model.replace(
        ".pt",
        ""
    ).upper()

    print()
    print("=" * 65)
    print("ALL VIDEOS PROCESSED SUCCESSFULLY")
    print("=" * 65)

    print(
        f"Fastest model: {fastest_label}"
    )

    print(
        f"Time: "
        f"{timings[fastest_model]:.2f} sec"
    )

    print("=" * 65)


# ------------------------------------------------------------
# RUN
# ------------------------------------------------------------

if __name__ == "__main__":
    main()