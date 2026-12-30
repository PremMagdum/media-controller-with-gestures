"""
The live app: control Spotify (or any media player) with hand gestures.

    webcam -> landmarks -> classifier -> GestureController -> media key

DEFAULTS: the ML classifier and the volume dial are both ON (the final app, measured live:
results.md "Dial live test: results"). Turn them off with --classifier rules / --no-dial.

Two classifiers (--classifier):
    ml (default)     trained RandomForest. Triggers: THUMBS_UP, INDEX_POINT.
    rules            hand-written rules. Triggers: OPEN_PALM, INDEX_POINT.
                     Thumbs-up replaces the open palm, which is too common in normal
                     movement (results.md: false triggers 16.19 -> 2.94/min in replay).

    Keys come from controller/actions.py (GESTURE_TO_KEY). Fist = neutral pose.

Volume dial (on by default, --no-dial to turn off): make an "OK sign" (thumb and
index pinched, the other three fingers straight) and hold it for 300 ms to enter DIAL mode. In DIAL, gestures are ignored and
the thumb-index gap sets the Windows volume. The volume first HOLDS (soft pickup): open or close
the gap until it reaches the current volume, then it follows. Drop the pose (or the hand) for
300 ms, or keep still for 1.2 s, to leave. Then open the fingers before the next pinch.

    webcam -> landmarks -+-> classifier -> gate -> GestureController -> media key
                         +-> pinch distance + dial pose -> DialMode -> VolumeDial -> volume

Run from the project root (with the venv active):
    python -m controller.main --dry-run          # ML + dial; shows what it WOULD press, pretend volume
    python -m controller.main                    # ML + dial; presses media keys, changes the real volume
    python -m controller.main --no-dial          # gestures only
    python -m controller.main --classifier rules --no-dial   # gestures only, with the rules
The ML model needs models/gesture_rf.joblib (python -m ml.train).

Press  q  in the video window to quit. Move the mouse to a screen corner to
trigger PyAutoGUI's fail-safe.
"""

import argparse
import time
from collections.abc import Callable

import cv2

from controller.actions import perform_action
from controller.control import DEBOUNCE_MS, DETECTING, REQUIRE_RELEASE, TRIGGER_GESTURES, GestureController
from controller.dial_mode import DIAL, ENTER_DIAL, EXIT_DIAL, DialMode, gesture_for_controller, is_dial_pose
from controller.gestures import classify_gesture
from controller.perception import (
    CYAN,
    GREEN,
    RED,
    WHITE,
    YELLOW,
    HandTracker,
    create_window,
    draw_hand,
    open_camera,
    read_mirrored,
)
from controller.system_volume import FakeVolume, SystemVolume
from controller.volume import VolumeDial, pinch_distance

WINDOW_NAME = "Gesture media controller (press q to quit)"

# Which gestures can fire, per classifier. The rules can't see THUMBS_UP, so they
# keep the original pair; the ML model swaps the open palm for a thumbs-up.
ML_TRIGGER_GESTURES = frozenset({"THUMBS_UP", "INDEX_POINT"})


def make_classifier(name: str) -> tuple[Callable[[list], str], frozenset[str]]:
    """Return (classify function, trigger gestures) for "rules" or "ml".

    The classify function takes MediaPipe's 21 landmarks and returns a label,
    so the main loop doesn't care which classifier it is using.
    """
    if name == "rules":
        return classify_gesture, TRIGGER_GESTURES
    if name == "ml":
        # Imported here so the rules mode still works without scikit-learn.
        from ml.predict import MLClassifier

        return MLClassifier().classify, ML_TRIGGER_GESTURES
    raise ValueError(f"Unknown classifier: {name}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line (argv=None) or a given list (used by the tests)."""
    parser = argparse.ArgumentParser(description="Control media playback with hand gestures.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show which key WOULD be pressed, without pressing it",
    )
    parser.add_argument(
        "--classifier",
        choices=["rules", "ml"],
        default="ml",
        help="ml = trained model with thumbs-up (default); rules = hand-written rules",
    )
    parser.add_argument(
        "--dial",
        # BooleanOptionalAction gives both --dial and --no-dial. On by default; --dial still
        # works, so the commands logged in results.md run unchanged.
        action=argparse.BooleanOptionalAction,
        default=True,
        help="volume dial: hold an OK sign to enter (default on; with --dry-run the real volume is untouched)",
    )
    return parser.parse_args(argv)


def draw_overlay(frame, gesture: str, status: str, last_action: str, dry_run: bool, classifier: str) -> None:
    """Line 1: raw gesture (may flicker). Line 2: state machine (stable).
    Line 3: last action sent. Top right: DRY RUN warning. Bottom: which classifier."""
    cv2.putText(frame, gesture, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, YELLOW, 3)
    cv2.putText(frame, status, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, GREEN, 2)
    cv2.putText(frame, f"Last: {last_action}", (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.7, CYAN, 2)
    if dry_run:
        cv2.putText(frame, "DRY RUN", (frame.shape[1] - 160, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, RED, 3)
    cv2.putText(frame, f"q = quit   classifier: {classifier}", (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)


def draw_dial_overlay(frame, dial_mode: DialMode, dial: VolumeDial, now: float) -> None:
    """Line 4: dial mode. In DIAL: a volume bar, plus the gap's target until it's picked up."""
    cv2.putText(frame, dial_mode.status_text(now), (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    if dial_mode.mode != DIAL:
        return
    level = dial.volume.get()
    x, y, width, height = 10, 165, 300, 20
    cv2.rectangle(frame, (x, y), (x + width, y + height), WHITE, 1)
    cv2.rectangle(frame, (x, y), (x + int(width * level), y + height), GREEN, -1)
    cv2.putText(frame, f"volume {level:.2f}", (x + width + 10, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)
    if not dial.pickup.picked_up and dial.target is not None:
        # Show where the fingers are: they must reach the bar's end to "catch" the volume.
        marker_x = x + int(width * dial.target)
        cv2.line(frame, (marker_x, y - 5), (marker_x, y + height + 5), YELLOW, 3)
        cv2.putText(frame, "move the gap to the volume to pick it up", (x, y + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW, 2)


def main() -> None:
    args = parse_args()
    classify, triggers = make_classifier(args.classifier)  # load the model BEFORE opening the camera

    camera = open_camera()
    if camera is None:
        return
    tracker = HandTracker()
    create_window(WINDOW_NAME, camera)
    controller = GestureController(
        require_release=REQUIRE_RELEASE, debounce_ms=DEBOUNCE_MS, trigger_gestures=triggers
    )

    # For the console log: when did the controller start counting the current
    # gesture? The time from then to the key press is the control-logic delay.
    detect_start: float | None = None

    # Volume dial (unless --no-dial). Dry run: a pretend volume, so nothing you hear changes.
    dial_mode = DialMode() if args.dial else None
    dial = VolumeDial(FakeVolume() if args.dry_run else SystemVolume()) if args.dial else None
    dial_entered_at = 0.0  # time (s) of the last ENTER_DIAL, for the console log
    last_action_text = "-"
    action_count = 0

    mode = "DRY RUN (no keys pressed)" if args.dry_run else "LIVE (pressing media keys)"
    print(f"Running in {mode} with the {args.classifier} classifier "
          f"(triggers: {', '.join(sorted(triggers))})... press 'q' in the video window to quit.")
    print("Fail-safe: move the mouse to a screen corner to stop PyAutoGUI.")
    if dial is not None:
        print(f"Volume dial ON ({'pretend volume' if args.dry_run else 'REAL volume'}): "
              f"hold an OK sign for {dial_mode.enter_ms:.0f} ms to enter. Volume now {dial.volume.get():.2f}")
    try:
        while True:
            frame = read_mirrored(camera)
            if frame is None:
                break

            landmarks = tracker.detect(frame)
            if landmarks is not None:
                draw_hand(frame, landmarks)
                gesture = classify(landmarks)
            else:
                gesture = "NO HAND"

            now = time.monotonic()

            if dial_mode is not None:
                # The dial reads the hand's GEOMETRY, not the classifier's label.
                distance = pinch_distance(landmarks) if landmarks is not None else None
                pose_ok = is_dial_pose(landmarks) if landmarks is not None else True
                entering_since = dial_mode.enter_start  # read BEFORE update() can change mode
                event = dial_mode.update(distance, now, pose_ok)

                if event == ENTER_DIAL:
                    dial.start()
                    dial_entered_at = now
                    print(f"DIAL ON   (pose held {(now - entering_since) * 1000:.0f} ms), "
                          f"volume held at {dial.volume.get():.2f}")
                elif event == EXIT_DIAL:
                    # Which exit fired? DialMode keeps the times it compared.
                    lost = now - dial_mode.last_seen > dial_mode.lost_ms / 1000
                    reason = "hand/pose gone" if lost else f"still for {dial_mode.idle_seconds:g} s"
                    picked = "picked up" if dial.pickup.picked_up else "NEVER picked up"
                    print(f"DIAL OFF  after {now - dial_entered_at:.1f} s ({reason}, {picked}), "
                          f"volume {dial.volume.get():.2f}")

                # Only move the volume while the pose is really there: a half-dropped hand
                # gives a meaningless distance during the 300 ms before the exit fires.
                if dial_mode.mode == DIAL and distance is not None and pose_ok:
                    if dial.update(distance):
                        print(f"PICKED UP after {(now - dial_entered_at) * 1000:.0f} ms "
                              f"at {dial.volume.get():.2f}")

                # The gate: in ENTERING and DIAL the gesture controller only sees a non-trigger,
                # so it can't fire and anything it was counting is reset.
                gesture_in = gesture_for_controller(gesture, dial_mode.mode)
            else:
                gesture_in = gesture

            confirmed = controller.update(gesture_in, now)

            # Note the moment counting (re)starts: DETECTING with count 1.
            if controller.state == DETECTING and controller.count == 1:
                detect_start = now

            if confirmed is not None:
                key = perform_action(confirmed, args.dry_run)
                action_count += 1
                delay_ms = (now - detect_start) * 1000 if detect_start is not None else float("nan")
                if key is None:
                    last_action_text = f"{confirmed} -> (no key mapped)"
                else:
                    verb = "would press" if args.dry_run else "pressed"
                    last_action_text = f"{confirmed} -> {verb} {key}"
                print(f"ACTION #{action_count}: {last_action_text}  ({delay_ms:.0f} ms after detection started)")

            draw_overlay(frame, gesture, controller.status_text(now), last_action_text, args.dry_run, args.classifier)
            if dial_mode is not None:
                draw_dial_overlay(frame, dial_mode, dial, now)
            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
