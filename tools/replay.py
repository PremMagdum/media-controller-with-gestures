"""
Replay recorded landmark CSVs through the classifier and the controller, and
score them. No webcam: the same files give the same numbers every time, which
is what makes the comparisons fair.

For every CSV it prints:
    1. Classifier accuracy per true label (and the most common mistakes).
    2. Trigger metrics for the NAIVE controller (fires whenever the raw label
       changes to a trigger) vs the STATE MACHINE at 3, 5 and 8 frames, with
       both re-arm rules: (a) re-fire while held, (b) require a release.
       False triggers per minute, hits, wrong gestures, misses, delay.

Which numbers matter depends on the clip:
    held, hard    -> accuracy
    not_trying    -> false triggers per minute
    intended      -> hits / misses / delay

Run from the project root (with the venv active):
    python tools/replay.py                       # every CSV in data/test/
    python tools/replay.py data/trial            # every CSV in another folder
    python tools/replay.py data/trial/held.csv   # one file
    python tools/replay.py --frames 3 5 8 10     # other debounce values
    python tools/replay.py --ms 200 220 250      # time-based debounce values
    python tools/replay.py --classifier ml       # use the trained ML model instead of the rules
    python tools/replay.py --classifier ml --triggers THUMBS_UP INDEX_POINT   # other trigger gestures

Tests:   pytest -v tests/test_replay.py
"""

import argparse
import csv
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controller.control import COOLDOWN_SECONDS, DEBOUNCE_MS, TRIGGER_GESTURES, GestureController  # noqa: E402
from controller.gestures import classify_gesture  # noqa: E402

import numpy as np  # noqa: E402

GRACE_MS = 500  # an action this soon after an attempt ends still belongs to that attempt


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------
class Landmark(NamedTuple):
    """One landmark rebuilt from the CSV. Has .x, .y, .z like MediaPipe's, so
    classify_gesture() can't tell the difference."""

    x: float
    y: float
    z: float


@dataclass
class Frame:
    """One CSV row."""

    frame: int
    timestamp_ms: int
    hand_present: bool
    true_label: str
    intended: bool
    landmarks: list[Landmark] | None  # None when no hand was found


class FireEvent(NamedTuple):
    """One action fired by a controller: on which frame, when, and which gesture."""

    frame_index: int
    timestamp_ms: int
    gesture: str


@dataclass
class AttemptScore:
    """How a controller did on the intended attempts of one clip."""

    hits: int = 0  # fired the right gesture during the attempt (or within the grace period)
    wrong: int = 0  # fired, but the wrong gesture
    missed: int = 0  # didn't fire at all
    delays_ms: list[int] | None = None  # one per hit: action time - attempt start time


# ---------------------------------------------------------------------------
# Loading and running (written for you)
# ---------------------------------------------------------------------------
def load_clip(path: Path) -> tuple[str, list[Frame]]:
    """Read a CSV from record_landmarks.py. Returns (clip_type, frames)."""
    frames = []
    clip_type = ""
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            clip_type = row["clip_type"]
            hand_present = row["hand_present"] == "1"
            landmarks = None
            if hand_present:
                landmarks = [
                    Landmark(float(row[f"x{i}"]), float(row[f"y{i}"]), float(row[f"z{i}"])) for i in range(21)
                ]
            frames.append(
                Frame(
                    frame=int(row["frame"]),
                    timestamp_ms=int(row["timestamp_ms"]),
                    hand_present=hand_present,
                    true_label=row["true_label"],
                    intended=row["intended"] == "1",
                    landmarks=landmarks,
                )
            )
    return clip_type, frames


def predict_labels(frames: list[Frame], classifier: str = "rules") -> list[str]:
    """Label every frame. Frames with no hand get "NO HAND", exactly like the live script.

    classifier: "rules" = classify_gesture(), "ml" = the trained model.
    """
    if classifier == "rules":
        return [classify_gesture(f.landmarks) if f.hand_present else "NO HAND" for f in frames]

    # ML: imported here, so the rules path still works without scikit-learn installed.
    from ml.data import landmarks_to_array
    from ml.predict import MLClassifier

    global _ml_classifier
    if _ml_classifier is None:
        _ml_classifier = MLClassifier()  # load the model file once, reuse it for every clip
    hand_frames = [f for f in frames if f.hand_present]
    hand_labels = iter(_ml_classifier.classify_many(np.array([landmarks_to_array(f.landmarks) for f in hand_frames])))
    return [next(hand_labels) if f.hand_present else "NO HAND" for f in frames]


_ml_classifier = None  # cached MLClassifier (loaded on first use)


def run_controller(
    frames: list[Frame],
    predictions: list[str],
    debounce_frames: int,
    cooldown_seconds: float = COOLDOWN_SECONDS,
    require_release: bool = False,
    debounce_ms: float | None = None,
    trigger_gestures: frozenset[str] = TRIGGER_GESTURES,
) -> list[FireEvent]:
    """Feed the predictions through the GestureController, using the CSV
    timestamps as the clock (this is why update() takes `now` as an argument).
    require_release picks the re-arm rule: False = (a) re-fire, True = (b) release.
    debounce_ms, if given, uses the time-based debounce instead of frames.
    trigger_gestures: which gestures can fire (default: the app's TRIGGER_GESTURES)."""
    controller = GestureController(
        debounce_frames=debounce_frames,
        cooldown_seconds=cooldown_seconds,
        require_release=require_release,
        debounce_ms=debounce_ms,
        trigger_gestures=trigger_gestures,
    )
    events = []
    for i, (frame, gesture) in enumerate(zip(frames, predictions)):
        action = controller.update(gesture, frame.timestamp_ms / 1000.0)
        if action is not None:
            events.append(FireEvent(i, frame.timestamp_ms, action))
    return events


def find_attempts(frames: list[Frame]) -> list[tuple[int, int]]:
    """Find each run of consecutive intended=1 frames.

    Returns a list of (start_index, end_index), both INCLUSIVE.
    Example: intended = 0 1 1 0 0 1 0  ->  [(1, 2), (5, 5)]
    """
    attempts = []
    start = None
    for i, frame in enumerate(frames):
        if frame.intended and start is None:
            start = i  # a run begins
        elif not frame.intended and start is not None:
            attempts.append((start, i - 1))  # a run just ended
            start = None
    if start is not None:
        attempts.append((start, len(frames) - 1))  # run lasted to the end of the clip
    return attempts


def attempt_label(frames: list[Frame], attempt: tuple[int, int]) -> str:
    """The gesture you meant during an attempt: the most common true_label in it.
    (Most common, not the first frame's, because the label key may be pressed a
    moment after the hand changes.)"""
    start, end = attempt
    return Counter(f.true_label for f in frames[start : end + 1]).most_common(1)[0][0]


def clip_minutes(frames: list[Frame]) -> float:
    """Length of the clip in minutes, from the timestamps."""
    if len(frames) < 2:
        return 0.0
    return (frames[-1].timestamp_ms - frames[0].timestamp_ms) / 60_000


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def accuracy_by_label(frames: list[Frame], predictions: list[str]) -> dict[str, tuple[int, int]]:
    """Count how often the classifier agreed with your label, per true label.

    Only frames WITH a hand count: on no-hand frames the classifier never ran,
    so there's nothing to score.

    Returns:
        {true_label: (correct, total)}, e.g.
        {"OPEN_PALM": (290, 300), "FIST": (300, 300), ...}
        Only labels that actually appear (on hand frames) are included.

    Example:
        true labels  OPEN_PALM OPEN_PALM FIST   (third frame: no hand)
        predictions  OPEN_PALM NONE      NO HAND
        -> {"OPEN_PALM": (1, 2)}
    """

    total = {}
    correct = {}
    for frame, prediction in zip(frames, predictions):
        if frame.hand_present:
            # Count total and correct per frame.true_label
            total[frame.true_label] = total.get(frame.true_label, 0) + 1
            if prediction == frame.true_label:
                correct[frame.true_label] = correct.get(frame.true_label, 0) + 1

    return {label: (correct.get(label, 0), total[label]) for label in total}


def naive_fire_events(
    frames: list[Frame], predictions: list[str], trigger_gestures: frozenset[str] = TRIGGER_GESTURES
) -> list[FireEvent]:
    """The BASELINE controller, with no debouncing: fire whenever the prediction
    CHANGES to a trigger gesture.

    Rules:
        - fire on frame i if predictions[i] is in trigger_gestures (default:
          TRIGGER_GESTURES) and it is
          different from predictions[i - 1];
        - for the first frame, treat the "previous" prediction as "NO HAND".

    Example:
        NONE OPEN_PALM OPEN_PALM NONE OPEN_PALM INDEX_POINT FIST
        fires on frames 1, 4 and 5 (3 events).

    This is the "before" in before-vs-after: a one-frame flicker to OPEN_PALM
    fires here, but not in the state machine.
    """

    events = []
    previous = "NO HAND"
    for i, (frame, prediction) in enumerate(zip(frames, predictions)):
        if prediction in trigger_gestures and prediction != previous:
            events.append(FireEvent(i, frame.timestamp_ms, prediction))
        previous = prediction
    return events


def in_window(event: FireEvent, frames: list[Frame], attempt: tuple[int, int], grace_ms: int) -> bool:
    """True if the event falls inside this attempt's window (start .. end + grace)."""
    start, end = attempt
    attempt_start_time = frames[start].timestamp_ms
    attempt_end_time = frames[end].timestamp_ms + grace_ms
    return attempt_start_time <= event.timestamp_ms <= attempt_end_time


def false_triggers(
    events: list[FireEvent], frames: list[Frame], attempts: list[tuple[int, int]], grace_ms: int = GRACE_MS
) -> list[FireEvent]:
    """Return the events that happened when you were NOT trying.

    An event belongs to an attempt (so it is NOT false) if its timestamp is
    between the attempt's first frame time and its last frame time + grace_ms
    (both ends included). Every other event is a false trigger.

    Why the grace period? You might let go of SPACE a moment before the
    controller fires (it needs several frames, e.g. 8 frames ≈ 233 ms). Firing just after you
    let go still counts as answering your attempt.

    With no attempts at all (a "not_trying" clip), every event is false.
    """

    false_events = []
    for event in events:
        if not any(in_window(event, frames, attempt, grace_ms) for attempt in attempts):
            false_events.append(event)

    return false_events


def score_attempts(
    events: list[FireEvent], frames: list[Frame], attempts: list[tuple[int, int]], grace_ms: int = GRACE_MS
) -> AttemptScore:
    """Score each attempt: hit, wrong or missed.

    For each attempt, use the same window as false_triggers(). Look at the
    FIRST event inside the window:
        - no event                                   -> missed += 1
        - event.gesture == attempt_label(frames, attempt) -> hits += 1, and record
          the delay: event.timestamp_ms - frames[start].timestamp_ms
        - any other gesture                          -> wrong += 1

    Returns an AttemptScore with delays_ms as a list (empty if no hits).
    """

    missed = 0
    hits = 0
    wrong = 0
    delays = []
    for attempt in attempts:
        # Find the first event in the window for this attempt
        first_event = next((event for event in events if in_window(event, frames, attempt, grace_ms)), None)
        start, end = attempt

        if first_event is None:
            # No event in the window, count as missed
            missed += 1
        else:
            # Check if the gesture matches the intended label
            intended_label = attempt_label(frames, attempt)
            if first_event.gesture == intended_label:
                # Count as hit and record delay
                hits += 1
                # Calculate delay in milliseconds
                delay = first_event.timestamp_ms - frames[start].timestamp_ms
                delays.append(delay)    
            else:
                # Count as wrong gesture
                wrong += 1
    return AttemptScore(missed=missed, hits=hits, wrong=wrong, delays_ms=delays)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def print_accuracy(frames: list[Frame], predictions: list[str]) -> None:
    results = accuracy_by_label(frames, predictions)
    print("Classifier accuracy (frames with a hand):")
    if not results:
        print("  no frames with a hand")
        return
    total_correct = total = 0
    for label, (correct, count) in sorted(results.items()):
        print(f"  {label:<12} {correct:5d}/{count:<5d} {100 * correct / count:5.1f}%")
        total_correct += correct
        total += count
    print(f"  {'overall':<12} {total_correct:5d}/{total:<5d} {100 * total_correct / total:5.1f}%")

    mistakes = Counter(
        (f.true_label, p) for f, p in zip(frames, predictions) if f.hand_present and p != f.true_label
    )
    if mistakes:
        top = ", ".join(f"{t}->{p} x{n}" for (t, p), n in mistakes.most_common(3))
        print(f"  most common mistakes (true->predicted): {top}")


CONFUSION_ORDER = ["OPEN_PALM", "INDEX_POINT", "FIST", "THUMBS_UP", "NONE"]


def print_confusion(frames: list[Frame], predictions: list[str]) -> None:
    """Confusion matrix over the frames with a hand.
    Rows = true label, columns = predicted label; the diagonal is correct."""
    pairs = Counter((f.true_label, p) for f, p in zip(frames, predictions) if f.hand_present)
    true_labels = [label for label in CONFUSION_ORDER if any(t == label for t, _ in pairs)]
    if not true_labels:
        return
    print("  confusion (rows = true, columns = predicted):")
    print("  " + " " * 12 + "".join(f"{label[:6]:>8s}" for label in CONFUSION_ORDER))
    for t in true_labels:
        print(f"  {t:<12}" + "".join(f"{pairs[(t, p)]:8d}" for p in CONFUSION_ORDER))


def print_triggers(
    frames: list[Frame],
    predictions: list[str],
    debounce_values: list[int],
    ms_values: list[float],
    triggers: frozenset[str] = TRIGGER_GESTURES,
) -> None:
    attempts = find_attempts(frames)
    minutes = clip_minutes(frames)
    print(f"Triggers ({len(attempts)} intended attempts, grace {GRACE_MS} ms, "
          f"trigger gestures: {', '.join(sorted(triggers))}):")
    print(f"  {'controller':<22} {'fired':>5} {'false':>5} {'false/min':>9} {'hits':>4} {'wrong':>5} "
          f"{'missed':>6} {'delay mean/median':>18}")

    controllers = [("naive (no debounce)", naive_fire_events(frames, predictions, triggers))]
    for require_release, rule in [(False, "(a) re-fire"), (True, "(b) release")]:
        for n in debounce_values:
            events = run_controller(frames, predictions, n, require_release=require_release,
                                    trigger_gestures=triggers)
            controllers.append((f"{rule} {n} fr", events))
    # Time-based debounce, with the chosen re-arm rule (b) release.
    for ms in ms_values:
        events = run_controller(frames, predictions, 0, require_release=True, debounce_ms=ms,
                                trigger_gestures=triggers)
        controllers.append((f"(b) release {ms:g} ms", events))

    for name, events in controllers:
        false = false_triggers(events, frames, attempts)
        score = score_attempts(events, frames, attempts)
        per_min = len(false) / minutes if minutes else 0.0
        delays = score.delays_ms or []
        delay_text = f"{statistics.mean(delays):.0f} / {statistics.median(delays):.0f} ms" if delays else "-"
        print(f"  {name:<22} {len(events):5d} {len(false):5d} {per_min:9.2f} {score.hits:4d} {score.wrong:5d} "
              f"{score.missed:6d} {delay_text:>18}")


def csv_paths(targets: list[str]) -> list[Path]:
    """Turn the command-line arguments (files or folders) into a list of CSVs."""
    paths = []
    for target in targets:
        p = Path(target)
        paths += sorted(p.glob("*.csv")) if p.is_dir() else [p]
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay landmark CSVs and print metrics.")
    parser.add_argument("targets", nargs="*", default=["data/test"], help="CSV files or folders")
    parser.add_argument("--frames", type=int, nargs="+", default=[3, 5, 8], help="debounce values to compare")
    parser.add_argument("--ms", type=float, nargs="*", default=[DEBOUNCE_MS],
                        help="time-based debounce values in ms, with (b) release (default: the chosen value)")
    parser.add_argument("--classifier", choices=["rules", "ml"], default="rules",
                        help="rules = classify_gesture(); ml = the trained model")
    parser.add_argument("--triggers", nargs="+", default=sorted(TRIGGER_GESTURES),
                        choices=["OPEN_PALM", "INDEX_POINT", "FIST", "THUMBS_UP"],
                        help="gestures that can fire an action (default: the app's TRIGGER_GESTURES)")
    args = parser.parse_args()
    triggers = frozenset(args.triggers)
    if "THUMBS_UP" in triggers and args.classifier == "rules":
        print("Note: the rules never output THUMBS_UP, so it can never fire with --classifier rules.")
    print(f"Classifier: {args.classifier}   Triggers: {', '.join(sorted(triggers))}")

    paths = csv_paths(args.targets)
    if not paths:
        print(f"No CSV files found in {args.targets}.")
        return

    for path in paths:
        clip_type, frames = load_clip(path)
        if not frames:
            print(f"{path}: empty, skipped.")
            continue
        predictions = predict_labels(frames, args.classifier)
        hand_pct = 100 * sum(f.hand_present for f in frames) / len(frames)
        print(f"\n=== {path.name}  (clip: {clip_type}, {len(frames)} frames, "
              f"{clip_minutes(frames) * 60:.1f} s, hand {hand_pct:.0f}%) ===")
        print_accuracy(frames, predictions)
        print_confusion(frames, predictions)
        print_triggers(frames, predictions, args.frames, args.ms, triggers)


if __name__ == "__main__":
    main()
