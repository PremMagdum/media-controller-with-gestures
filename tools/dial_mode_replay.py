"""
Replay the fixed test set through DialMode: how often does normal use enter the dial BY ACCIDENT?

Nobody tried to use the dial in any test clip, so every ENTER_DIAL here is accidental.
Three designs are compared (results.md, "Dial mode redesign", pre-registered):
    A  distance only, pinch_enter 0.3   (the first design: the baseline)
    B  distance only, pinch_enter 0.2   (a stricter threshold)
    C  dial pose, pinch_enter 0.3       (pinch + middle/ring/pinky extended; pose lost -> exit)
For each design, enter hold time (default 300 / 500 / 800 / 1000 ms) and clip, it prints:
    starts         how often a pinch began (ENTERING): the safety margin
    entries        how often it was held long enough to enter DIAL (all accidental)
    /min           entries per minute of clip (the primary metric on not_trying.csv)
    share          % of hand frames outside GESTURES mode (gestures are blocked then)
    DIAL s         length of each DIAL period, median / longest (how long a mistake lasts)
and, for clips with intended triggers or the not-trying clip, the GESTURE COST of the gate:
    hits and false triggers with the gate off -> on, using the app's ML setup
    (THUMBS_UP + INDEX_POINT, 220 ms debounce, release rule).
At the end: a rule check per design and hold (0 entries on not_trying, no hit lost).

Tests: pytest -v tests/test_dial_mode_replay.py tests/test_dial_mode.py

Run from the project root (with the venv active):
    python tools/dial_mode_replay.py                                   # data/test, all designs
    python tools/dial_mode_replay.py --designs C --enter-ms 300 500    # just the redesign
"""

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from controller.control import DEBOUNCE_MS, TRIGGER_GESTURES  # noqa: E402
from controller.dial_mode import (  # noqa: E402
    DIAL,
    ENTER_DIAL,
    ENTERING,
    GESTURES,
    PINCH_ENTER,
    DialMode,
    gesture_for_controller,
    is_dial_pose,
)
from controller.volume import pinch_distance  # noqa: E402
from replay import (  # noqa: E402
    Frame,
    clip_minutes,
    csv_paths,
    false_triggers,
    find_attempts,
    load_clip,
    predict_labels,
    run_controller,
    score_attempts,
)

ML_TRIGGER_GESTURES = frozenset({"THUMBS_UP", "INDEX_POINT"})  # same as controller/main.py
DEFAULT_ENTER_MS = [300, 500, 800, 1000]

# name -> (pinch_enter, use the dial pose?). Pre-registered in results.md.
DESIGNS = {
    "A": (PINCH_ENTER, False),
    "B": (0.2, False),
    "C": (PINCH_ENTER, True),
}
DESIGN_NAMES = {"A": "distance 0.3", "B": "distance 0.2", "C": "pose 0.3"}


# ---------------------------------------------------------------------------
# Running DialMode over a clip
# ---------------------------------------------------------------------------
def pinch_distances(frames: list[Frame]) -> list[float | None]:
    """pinch_distance() for every frame, None where there's no hand (what DialMode expects)."""
    return [pinch_distance(f.landmarks) if f.hand_present else None for f in frames]


def dial_poses(frames: list[Frame]) -> list[bool]:
    """is_dial_pose() for every frame (True where there's no hand: DialMode ignores it then)."""
    return [is_dial_pose(f.landmarks) if f.hand_present else True for f in frames]


def run_dial_mode(
    frames: list[Frame],
    distances: list[float | None],
    enter_ms: float,
    pinch_enter: float = PINCH_ENTER,
    poses: list[bool] | None = None,
) -> tuple[list[int], list[str]]:
    """Feed a clip through DialMode with the CSV timestamps as the clock.

    poses: pose_ok per frame (design C), or None for distance only (pose_ok always True).
    Returns (entry frame indexes, mode after each frame's update).
    """
    dial_mode = DialMode(enter_ms=enter_ms, pinch_enter=pinch_enter)
    entries, modes = [], []
    for i, (frame, distance) in enumerate(zip(frames, distances)):
        pose_ok = poses[i] if poses is not None else True
        if dial_mode.update(distance, frame.timestamp_ms / 1000.0, pose_ok) == ENTER_DIAL:
            entries.append(i)
        modes.append(dial_mode.mode)
    return entries, modes


def dial_periods(frames: list[Frame], modes: list[str]) -> list[float]:
    """Length in seconds of each run of DIAL frames (first DIAL frame to the first frame after it,
    or to the last frame if the clip ends in DIAL)."""
    periods, start = [], None
    for frame, mode in zip(frames, modes):
        if mode == DIAL and start is None:
            start = frame.timestamp_ms
        elif mode != DIAL and start is not None:
            periods.append((frame.timestamp_ms - start) / 1000)
            start = None
    if start is not None:
        periods.append((frames[-1].timestamp_ms - start) / 1000)
    return periods


def pinch_starts(modes: list[str]) -> int:
    """How many times ENTERING began (a frame in ENTERING whose previous frame wasn't)."""
    return sum(1 for i, m in enumerate(modes) if m == ENTERING and (i == 0 or modes[i - 1] != ENTERING))


# ---------------------------------------------------------------------------
# Dial share
# ---------------------------------------------------------------------------
def dial_share(frames: list[Frame], modes: list[str]) -> float:
    """Percentage (0-100) of HAND-VISIBLE frames on which the mode is not GESTURES.

    This is the time gestures are blocked by the dial. Frames without a hand don't count
    at all (neither on top nor underneath the fraction). If no frame has a hand, return 0.0.
    """

    pairs = [(frame, mode) for frame, mode in zip(frames, modes) if frame.hand_present]
    if not pairs:
        return 0.0

    blocked = sum(1 for frame, mode in pairs if mode != GESTURES)
    return (blocked / len(pairs)) * 100

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def gesture_cost(
    frames: list[Frame], predictions: list[str], modes: list[str], triggers: frozenset[str]
) -> tuple[tuple[int, int], tuple[int, int], int]:
    """((hits, false) gate off, (hits, false) gate on, number of attempts)."""
    attempts = find_attempts(frames)
    gated = [gesture_for_controller(p, m) for p, m in zip(predictions, modes)]
    results = []
    for labels in (predictions, gated):
        events = run_controller(frames, labels, 0, require_release=True, debounce_ms=DEBOUNCE_MS,
                                trigger_gestures=triggers)
        hits = score_attempts(events, frames, attempts).hits if attempts else 0
        results.append((hits, len(false_triggers(events, frames, attempts))))
    return results[0], results[1], len(attempts)


def periods_text(periods: list[float]) -> str:
    return f"{statistics.median(periods):.1f} / {max(periods):.1f}" if periods else "-"


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay landmark CSVs through DialMode (accidental entries).")
    parser.add_argument("targets", nargs="*", default=["data/test"], help="CSV files or folders")
    parser.add_argument("--enter-ms", type=float, nargs="+", default=DEFAULT_ENTER_MS, help="enter hold times")
    parser.add_argument("--designs", nargs="+", choices=sorted(DESIGNS), default=sorted(DESIGNS),
                        help="A distance 0.3, B distance 0.2, C dial pose 0.3 (default: all)")
    parser.add_argument("--classifier", choices=["rules", "ml"], default="ml",
                        help="classifier for the gesture-cost check (default ml, the app's best setup)")
    args = parser.parse_args()
    triggers = ML_TRIGGER_GESTURES if args.classifier == "ml" else TRIGGER_GESTURES
    settings = [(d, ms) for d in args.designs for ms in args.enter_ms]

    paths = csv_paths(args.targets)
    if not paths:
        print(f"No CSV files found in {args.targets}.")
        return
    print(f"Classifier: {args.classifier}   Triggers: {', '.join(sorted(triggers))}   "
          f"Gesture debounce {DEBOUNCE_MS} ms (release)")

    totals = {key: [0, 0.0] for key in settings}  # entries, minutes
    not_trying_entries: dict[tuple[str, float], int] = {}
    hits_lost: dict[tuple[str, float], int] = {key: 0 for key in settings}
    for path in paths:
        clip_type, frames = load_clip(path)
        if not frames:
            continue
        minutes = clip_minutes(frames)
        distances = pinch_distances(frames)
        poses = dial_poses(frames) if "C" in args.designs else None
        predictions = predict_labels(frames, args.classifier)
        show_cost = bool(find_attempts(frames)) or clip_type == "not_trying"
        print(f"\n=== {path.name}  (clip: {clip_type}, {minutes * 60:.1f} s) ===")
        print(f"  {'design':<14} {'hold':>6} {'starts':>6} {'entries':>7} {'/min':>5} {'share':>6} "
              f"{'DIAL s med/max':>14}" + ("   gestures: gate off -> on" if show_cost else ""))
        for design, ms in settings:
            pinch_enter, use_pose = DESIGNS[design]
            entries, modes = run_dial_mode(frames, distances, ms, pinch_enter, poses if use_pose else None)
            totals[(design, ms)][0] += len(entries)
            totals[(design, ms)][1] += minutes
            if clip_type == "not_trying":
                not_trying_entries[(design, ms)] = not_trying_entries.get((design, ms), 0) + len(entries)
            per_min = len(entries) / minutes if minutes else 0.0
            line = (f"  {design} {DESIGN_NAMES[design]:<12} {ms:4g}ms {pinch_starts(modes):6d} {len(entries):7d} "
                    f"{per_min:5.2f} {dial_share(frames, modes):5.1f}% {periods_text(dial_periods(frames, modes)):>14}")
            if show_cost:
                (hits_off, false_off), (hits_on, false_on), n = gesture_cost(frames, predictions, modes, triggers)
                hits_lost[(design, ms)] += hits_off - hits_on
                hit_text = f"{hits_off}/{n} -> {hits_on}/{n} hit, " if n else ""
                line += f"   {hit_text}{false_off} -> {false_on} false"
            print(line)

    print("\n=== All clips ===")
    for (design, ms), (entries, minutes) in totals.items():
        print(f"  {design} {DESIGN_NAMES[design]:<12} {ms:5g}ms  {entries:3d} accidental entries in {minutes:.1f} min "
              f"({entries / minutes if minutes else 0.0:.2f}/min)")

    print("\n=== Rule check (pre-registered): 0 entries on not_trying AND no intended hit lost to the gate ===")
    for design, ms in settings:
        entries = not_trying_entries.get((design, ms))
        lost = hits_lost[(design, ms)]
        verdict = "PASS" if entries == 0 and lost == 0 else "fail"
        entries_text = "no not_trying clip" if entries is None else f"{entries} not_trying entries"
        print(f"  {design} {DESIGN_NAMES[design]:<12} {ms:5g}ms  {entries_text}, {lost} hits lost  -> {verdict}")


if __name__ == "__main__":
    main()
