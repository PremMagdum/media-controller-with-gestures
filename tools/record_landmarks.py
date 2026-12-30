"""
Record hand landmarks from the webcam into a labelled CSV file.

This is how we build the FIXED TEST SET: every offline comparison (classifier
accuracy, raw vs debounced, 3/5/8 frames, ML vs rules) replays these same
files, so the numbers are fair and repeatable. Only numbers are saved, never
images.

One CSV row per frame:
    clip_type, frame, timestamp_ms, hand_present, true_label, intended,
    x0, y0, z0, x1, y1, z1, ... x20, y20, z20

    - frame         0, 1, 2, ... counted from when recording starts
    - timestamp_ms  milliseconds since recording started (replay uses this as its clock)
    - hand_present  1 if MediaPipe found a hand, else 0 (then x/y/z are left empty)
    - true_label    what the person recording says the hand is doing (set with the number keys)
    - intended      1 while you hold SPACE = "I am deliberately triggering now"
    - x, y, z       the 21 landmarks exactly as MediaPipe gives them (x, y are 0-1
                    across the MIRRORED image, same as the live app sees them)

Keys (click the video window first so it receives key presses):
    1 = OPEN_PALM   2 = INDEX_POINT   3 = FIST   4 = THUMBS_UP   0 = NONE
                                                    (label stays until changed)
    hold SPACE      = intended = 1
    q               = stop and save

Run from the project root (with the venv active):
    python tools/record_landmarks.py --clip held
    python tools/record_landmarks.py --clip hard --tag tilted      # -> data/test/hard_tilted.csv
    python tools/record_landmarks.py --clip held --out-dir data/trial   # practice run, not committed
    python tools/record_landmarks.py --clip train --tag s1          # -> data/train/train_s1.csv
    python tools/record_landmarks.py --clip val --tag mirrored      # -> data/val/val_mirrored.csv
    python tools/record_landmarks.py --clip dial --tag s1           # -> data/dial/dial_s1.csv

Clip type "train" is ML training data: it goes to data/train/, needs a
--tag naming the session (s1, s2, ...), and is NEVER part of the test set.

Clip type "val" is VALIDATION data: it goes to data/val/ and needs a --tag.
It is used only to judge fixes to the ML model (e.g. augmentation) - never for
training, and it is not the test set either.

Clip type "dial" is for the VOLUME DIAL: it goes to data/dial/ and needs a
--tag. Here SPACE means "I'm HOLDING STILL now" (the `intended` column), so jitter can be
measured on exactly those frames; the label keys don't matter for dial clips.

Existing files are never overwritten (the test set must not change once recorded),
unless you pass --overwrite.
"""

import argparse
import csv
import ctypes
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controller.gestures import classify_gesture  # noqa: E402
from controller.volume import distance_to_volume, pinch_distance  # noqa: E402
from controller.perception import HandTracker, draw_hand, open_camera, read_mirrored  # noqa: E402

CLIP_TYPES = ["held", "not_trying", "intended", "hard", "train", "val", "dial"]
# Clip types that live outside the test set, and the folder each one goes to.
OWN_FOLDER = {"train": "data/train", "val": "data/val", "dial": "data/dial"}
LABEL_KEYS = {
    ord("1"): "OPEN_PALM",
    ord("2"): "INDEX_POINT",
    ord("3"): "FIST",
    ord("4"): "THUMBS_UP",  # custom gesture: the rules can't detect it
    ord("0"): "NONE",
}
COUNTDOWN_SECONDS = 3  # time to get your hand in position before recording starts
DECIMALS = 5  # landmark precision saved; plenty (1e-5 of the image width is far below a pixel)

VK_SPACE = 0x20  # Windows' code for the space bar

GREEN = (0, 255, 0)  # BGR
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)


def is_space_held() -> bool:
    """Ask Windows whether the space bar is held down RIGHT NOW.

    cv2.waitKey only reports key presses, and a held key "repeats" with a gap
    of about half a second first, which would leave holes in the `intended`
    column. GetAsyncKeyState reads the real key state instead. The top bit
    (0x8000) is set while the key is down.

    Note: it reads the keyboard globally, even if another window is in focus.
    """
    return bool(ctypes.windll.user32.GetAsyncKeyState(VK_SPACE) & 0x8000)


def csv_header() -> list[str]:
    """Column names: the 6 info columns, then x0, y0, z0 ... x20, y20, z20."""
    columns = ["clip_type", "frame", "timestamp_ms", "hand_present", "true_label", "intended"]
    for i in range(21):
        columns += [f"x{i}", f"y{i}", f"z{i}"]
    return columns


def landmark_values(landmarks) -> list:
    """Flatten 21 landmarks into 63 rounded numbers: x0, y0, z0, x1, ..."""
    values = []
    for lm in landmarks:
        values += [round(lm.x, DECIMALS), round(lm.y, DECIMALS), round(lm.z, DECIMALS)]
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Record labelled hand landmarks to CSV.")
    parser.add_argument("--clip", choices=CLIP_TYPES, required=True, help="which kind of clip this is")
    parser.add_argument("--tag", default="", help="optional extra name, e.g. tilted -> hard_tilted.csv")
    parser.add_argument("--out-dir", default=None, help="folder to save into (default: data/test; data/train, data/val or data/dial for those clip types)")
    parser.add_argument("--overwrite", action="store_true", help="allow replacing an existing file")
    args = parser.parse_args()

    if args.clip in OWN_FOLDER and not args.tag:
        parser.error(f"--clip {args.clip} needs --tag naming the session, e.g. --tag s1")
    out_dir = args.out_dir or OWN_FOLDER.get(args.clip, "data/test")

    name = f"{args.clip}_{args.tag}" if args.tag else args.clip
    out_path = Path(out_dir) / f"{name}.csv"
    if out_path.exists() and not args.overwrite:
        print(f"{out_path} already exists. The test set must not change once recorded.")
        print("Pick another --tag, or pass --overwrite if you really mean to replace it.")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)

    camera = open_camera()
    if camera is None:
        return
    tracker = HandTracker()

    label = "NONE"  # current true_label; changed with the number keys
    start_time = time.monotonic()
    record_start: float | None = None  # set when the countdown ends
    frame_number = 0
    frames_with_hand = 0
    intended_frames = 0
    label_frames: Counter[str] = Counter()  # frames recorded per label (hand visible)

    print(f"Recording to {out_path}. Click the video window, then use 1/2/3/4/0, SPACE and q.")
    # newline="" is what Python's csv module needs to avoid blank lines on Windows.
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(csv_header())
        try:
            while True:
                frame = read_mirrored(camera)
                if frame is None:
                    break

                # Same steps as the live app, so the landmarks match exactly.
                landmarks = tracker.detect(frame)
                now = time.monotonic()

                hand_found = landmarks is not None
                if hand_found:
                    draw_hand(frame, landmarks)

                intended = is_space_held()
                elapsed = now - start_time

                if record_start is None and elapsed >= COUNTDOWN_SECONDS:
                    record_start = now
                    print("Recording started.")

                if record_start is not None:
                    # Write this frame's row straight away, so nothing is lost if it crashes.
                    row = [
                        args.clip,
                        frame_number,
                        int((now - record_start) * 1000),
                        int(hand_found),
                        label,
                        int(intended),
                    ]
                    row += landmark_values(landmarks) if hand_found else [""] * 63
                    writer.writerow(row)
                    frame_number += 1
                    frames_with_hand += hand_found
                    intended_frames += intended
                    if hand_found:
                        label_frames[label] += 1  # per-label count, to check the balance

                # ---- On-screen information ----
                if record_start is None:
                    status, colour = f"STARTING IN {COUNTDOWN_SECONDS - elapsed:.0f}...", YELLOW
                else:
                    status, colour = f"REC {now - record_start:5.1f}s  frames {frame_number}", RED
                cv2.putText(frame, status, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)
                cv2.putText(
                    frame,
                    f"LABEL: {label}  ({label_frames[label]} frames)",
                    (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    GREEN,
                    2,
                )
                if intended:
                    flag = "HOLDING STILL" if args.clip == "dial" else "INTENDED"
                    cv2.putText(frame, flag, (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.0, RED, 3)
                if args.clip == "dial":
                    # Dial clips: show the raw dial reading, so you can see which volume you're holding.
                    reading = f"dial volume {distance_to_volume(pinch_distance(landmarks)):.2f}" if hand_found else "NO HAND"
                    cv2.putText(frame, f"({reading})", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
                else:
                    # The classifier's guess, small, as a sanity check while recording.
                    # Label what your hand is REALLY doing, not what this says.
                    guess = classify_gesture(landmarks) if hand_found else "NO HAND"
                    cv2.putText(frame, f"(classifier: {guess})", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
                cv2.putText(
                    frame,
                    f"clip: {name}   1 palm 2 point 3 fist 4 thumb 0 none  SPACE intended  q stop",
                    (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    WHITE,
                    1,
                )

                cv2.imshow("Record landmarks (press q to stop)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key in LABEL_KEYS:
                    label = LABEL_KEYS[key]
        finally:
            camera.release()
            tracker.close()
            cv2.destroyAllWindows()

    # ---- Summary ----
    if frame_number == 0:
        out_path.unlink()  # nothing recorded: don't leave an empty file behind
        print("Stopped before recording started; no file saved.")
        return
    seconds = (time.monotonic() - record_start) if record_start else 0.0
    print(f"Saved {frame_number} frames (~{seconds:.0f} s) to {out_path}")
    print(f"Hand visible in {100 * frames_with_hand / frame_number:.0f}% of frames; "
          f"intended (SPACE) in {100 * intended_frames / frame_number:.0f}%.")
    # Frames per label (hand visible only): useful for training data, which
    # should be roughly balanced (about the same amount of every label).
    print("Frames per label (hand visible):")
    for name_, count in sorted(label_frames.items()):
        print(f"  {name_:12s} {count:5d}")


if __name__ == "__main__":
    main()
