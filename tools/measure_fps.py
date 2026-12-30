"""
Measure frame rate (FPS) and per-frame timings of the live pipeline.

Runs the webcam loop for a fixed time and records, for EVERY frame, how long
each step took. At the end it prints a summary you can paste into results.md.

Two modes, so we can compare "before vs after":
    m1    perception only: camera -> MediaPipe -> draw the skeleton
    full  the gesture pipeline: m1 + classifier (rules, or ML with --classifier ml)
          + GestureController.update + the status overlay

Run from the project root (with the venv active):
    python tools/measure_fps.py --mode m1
    python tools/measure_fps.py --mode full
    python tools/measure_fps.py --mode full --seconds 60    # longer run
    python tools/measure_fps.py --mode full --classifier ml  # cost of the ML model

Keep your hand in view (moving normally) for most of the run: MediaPipe's
timing differs with and without a hand, and the summary reports how much of
the run had a hand in it.

Press  q  to stop early (the summary is still printed for what was recorded).
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp

# The controller package lives in the project root, not next to this file, so
# tell Python where to find it before importing. (pytest does the same via pytest.ini.)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controller.control import GestureController  # noqa: E402
from controller.perception import CAMERA_INDEX, GREEN, create_landmarker, draw_hand  # noqa: E402

WARMUP_SECONDS = 2.0  # ignore the first frames: camera auto-exposure + model start-up are slow


def ms(seconds: float) -> float:
    """Convert seconds to milliseconds."""
    return seconds * 1000.0


def summarise(name: str, values_ms: list[float]) -> str:
    """One line: mean, median and 95th percentile of a list of timings in ms.

    - mean    = the average.
    - median  = the middle value (not dragged up by a few slow frames).
    - p95     = 95% of frames were at least this fast. It shows the "bad
                frames", which matter for a real-time app: one slow frame is
                a visible stutter.
    """
    if len(values_ms) < 2:
        return f"{name:<22} not enough data"
    p95 = statistics.quantiles(values_ms, n=20)[-1]  # the 19th of 20 cut points = 95%
    return (
        f"{name:<22} mean {statistics.mean(values_ms):6.1f} ms   "
        f"median {statistics.median(values_ms):6.1f} ms   p95 {p95:6.1f} ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure FPS and per-frame timings.")
    parser.add_argument("--mode", choices=["m1", "full"], default="full")
    parser.add_argument("--seconds", type=float, default=30.0, help="measured time, after warm-up")
    parser.add_argument("--classifier", choices=["rules", "ml"], default="rules",
                        help="which classifier to time in full mode (ml = RandomForest)")
    args = parser.parse_args()
    run_name = args.mode if args.mode == "m1" else f"full-{args.classifier}"

    # Same choice as the live app: the classify function and its trigger gestures.
    from controller.main import make_classifier

    classify, triggers = make_classifier(args.classifier)  # loads the ML model before the camera starts

    landmarker = create_landmarker()
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        print(f"Could not open camera {CAMERA_INDEX}.")
        return

    controller = GestureController(trigger_gestures=triggers)  # only used in "full" mode

    # One list per thing we time. Each gets one number per measured frame.
    read_times: list[float] = []  # waiting for the camera to hand over a frame
    detect_times: list[float] = []  # MediaPipe detect_for_video only (the hand-tracking model)
    process_times: list[float] = []  # all OUR work per frame: flip -> model -> draw/classify/update
    classify_times: list[float] = []  # the classifier alone, on frames with a hand ("full" mode)
    frames_with_hand = 0

    start_time = time.monotonic()
    last_timestamp_ms = -1
    measure_start: float | None = None  # set when warm-up ends
    frame_size = ""

    print(f"Run: {run_name}. Warming up for {WARMUP_SECONDS:.0f} s, then measuring for {args.seconds:.0f} s...")
    try:
        while True:
            # perf_counter() is Python's most precise stopwatch: good for timing
            # short things like one frame. (monotonic() is fine for longer spans.)
            t0 = time.perf_counter()
            ok, frame = camera.read()
            t1 = time.perf_counter()
            if not ok:
                print("Couldn't read a frame from the camera.")
                break

            # --- Our processing starts here (same steps as the live app) ---
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            now = time.monotonic()
            timestamp_ms = max(int((now - start_time) * 1000), last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms

            t_detect = time.perf_counter()
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            t_detect_end = time.perf_counter()

            hand_found = bool(result.hand_landmarks)
            if hand_found:
                draw_hand(frame, result.hand_landmarks[0])

            t_classify = t_classify_end = 0.0
            if args.mode == "full":
                if hand_found:
                    t_classify = time.perf_counter()
                    gesture = classify(result.hand_landmarks[0])
                    t_classify_end = time.perf_counter()
                else:
                    gesture = "NO HAND"
                controller.update(gesture, now)
                cv2.putText(frame, controller.status_text(now), (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, GREEN, 2)
            t2 = time.perf_counter()
            # --- Our processing ends here (showing the window is not counted) ---

            # Warm-up: start the stopwatch only after the first couple of seconds.
            if measure_start is None and now - start_time >= WARMUP_SECONDS:
                measure_start = now
                frame_size = f"{frame.shape[1]}x{frame.shape[0]}"

            if measure_start is not None:
                read_times.append(ms(t1 - t0))
                detect_times.append(ms(t_detect_end - t_detect))
                process_times.append(ms(t2 - t1))
                if t_classify_end:
                    classify_times.append(ms(t_classify_end - t_classify))
                frames_with_hand += hand_found
                remaining = args.seconds - (now - measure_start)
                label = f"MEASURING {run_name}: {remaining:.0f}s left"
                if remaining <= 0:
                    break
            else:
                label = "WARMING UP..."

            cv2.putText(frame, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, GREEN, 2)
            cv2.imshow("Measure FPS (press q to stop)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        end = time.monotonic()
        camera_fps_setting = camera.get(cv2.CAP_PROP_FPS)
        camera.release()
        landmarker.close()
        cv2.destroyAllWindows()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    frames = len(process_times)
    if measure_start is None or frames < 2:
        print("Stopped before any frames were measured.")
        return

    duration = end - measure_start
    fps = frames / duration  # average FPS = frames counted / time taken
    hand_pct = 100.0 * frames_with_hand / frames
    max_fps_from_processing = 1000.0 / statistics.mean(process_times)

    print()
    print(f"=== Results: {run_name} ===")
    print(f"Measured {frames} frames in {duration:.1f} s at {frame_size}; hand visible in {hand_pct:.0f}% of frames")
    print(f"Average FPS:           {fps:.1f}   (camera reports a setting of {camera_fps_setting:.0f} FPS)")
    print(summarise("Camera read (waiting)", read_times))
    print(summarise("MediaPipe detection", detect_times))
    if classify_times:
        print(summarise("Classifier (hand frames)", classify_times))
    print(summarise("Our processing total", process_times))
    print(f"If the camera were instant, our processing alone would allow ~{max_fps_from_processing:.0f} FPS.")
    print()
    print("Row for results.md:")
    print(
        f"| {run_name} | {fps:.1f} | {statistics.mean(detect_times):.1f} | "
        f"{statistics.mean(process_times):.1f} | {statistics.quantiles(process_times, n=20)[-1]:.1f} | "
        f"{frames} frames, {duration:.0f} s, {frame_size}, hand {hand_pct:.0f}% |"
    )


if __name__ == "__main__":
    main()
