"""
Volume dial, live: pinch distance -> Windows master volume.

Shows, every frame:
    d       the raw pinch distance (thumb tip to index tip, in hand sizes)
    target  distance_to_volume(d): the volume the raw distance asks for (jumpy)
    out     VolumeSmoother's output: the volume actually set (steady)
and a bar for each, so you can SEE what smoothing and the dead zone do.

Use it to:
  1. Calibrate: watch `d` with your fingers touching and spread wide, then set
     PINCH_CLOSED / PINCH_OPEN in controller/volume.py to fit your hand.
  2. Try settings: --alpha and --dead-zone; how each one felt is logged in results.md.

Run from the project root (with the venv active):
    python tools/volume_dial.py --dry-run                     # shows the numbers, volume untouched
    python tools/volume_dial.py                               # really changes the volume (alpha 0.5, dead zone 0.02)
    python tools/volume_dial.py --alpha 0.3 --dead-zone 0.03  # other smoothing settings

The dial is active whenever a hand is visible. When the hand leaves, the volume
stays where it was and the smoother forgets its history. Press  q  to quit.
"""

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controller.perception import (  # noqa: E402
    CYAN,
    GREEN,
    WHITE,
    YELLOW,
    HandTracker,
    create_window,
    draw_hand,
    open_camera,
    read_mirrored,
)
from controller.system_volume import FakeVolume, SystemVolume  # noqa: E402
from controller.volume import (  # noqa: E402
    INDEX_TIP,
    PINCH_CLOSED,
    PINCH_OPEN,
    THUMB_TIP,
    VolumeSmoother,
    distance_to_volume,
    pinch_distance,
)

WINDOW_NAME = "Volume dial (press q to quit)"


def draw_bar(frame, label: str, value: float | None, row: int, colour) -> None:
    """A labelled horizontal bar from 0 to 1 at text row `row`."""
    x, y, width, height = 120, 30 + row * 35, 300, 20
    cv2.putText(frame, label, (10, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
    cv2.rectangle(frame, (x, y), (x + width, y + height), WHITE, 1)
    if value is not None:
        cv2.rectangle(frame, (x, y), (x + int(width * value), y + height), colour, -1)
        cv2.putText(frame, f"{value:.2f}", (x + width + 10, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live volume dial from thumb-index distance.")
    parser.add_argument("--dry-run", action="store_true", help="don't change the real volume")
    parser.add_argument("--alpha", type=float, default=0.5, help="EMA smoothing, 0-1 (1 = none); 0.5 chosen in the live feel test")
    parser.add_argument("--dead-zone", type=float, default=0.02, help="ignore output changes smaller than this (0.02 chosen)")
    args = parser.parse_args()

    volume = FakeVolume() if args.dry_run else SystemVolume()
    start_level = volume.get()
    smoother = VolumeSmoother(alpha=args.alpha, dead_zone=args.dead_zone)

    camera = open_camera()
    if camera is None:
        return
    tracker = HandTracker()
    create_window(WINDOW_NAME, camera)

    mode = "DRY RUN (volume untouched)" if args.dry_run else "LIVE (changing the system volume)"
    print(f"{mode}. alpha={args.alpha}, dead zone={args.dead_zone}, "
          f"closed={PINCH_CLOSED}, open={PINCH_OPEN}. Volume at start: {start_level:.2f}")
    print("Tip: show your hand with the fingers at the gap you want BEFORE it enters the frame:")
    print("the first frame sets the volume straight away.")

    try:
        while True:
            frame = read_mirrored(camera)
            if frame is None:
                break
            landmarks = tracker.detect(frame)

            d = target = out = None
            if landmarks is None:
                smoother.reset()  # next appearance starts fresh: no slow ramp from an old value
            else:
                draw_hand(frame, landmarks)
                h, w = frame.shape[:2]
                thumb = (int(landmarks[THUMB_TIP].x * w), int(landmarks[THUMB_TIP].y * h))
                index = (int(landmarks[INDEX_TIP].x * w), int(landmarks[INDEX_TIP].y * h))
                cv2.line(frame, thumb, index, CYAN, 3)
                d = pinch_distance(landmarks)
                target = distance_to_volume(d)
                out = smoother.update(target)

            if out is not None and abs(out - volume.get()) > 1e-4:
                volume.set(out)  # only call Windows when the value really changes

            cv2.putText(frame, f"d = {d:.2f}" if d is not None else "d = -", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW, 2)
            draw_bar(frame, "target", target, 1, YELLOW)
            draw_bar(frame, "out", out, 2, GREEN)
            draw_bar(frame, "system", volume.get(), 3, CYAN)
            footer = f"alpha {args.alpha}  dead zone {args.dead_zone}  {'DRY RUN' if args.dry_run else 'LIVE'}  q = quit"
            cv2.putText(frame, footer, (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()
    print(f"Volume at end: {volume.get():.2f}")


if __name__ == "__main__":
    main()
